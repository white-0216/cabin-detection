import argparse
from collections import Counter
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from age_gender_common import (
    DEFAULT_GRAY_MEAN,
    DEFAULT_GRAY_STD,
    DEFAULT_RGB_MEAN,
    DEFAULT_RGB_STD,
    attach_onnx_metadata,
    sanitize_state_dict,
)


# 0: 女 1: 男
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_args():
    parser = argparse.ArgumentParser(description="Train MobileNetV3-Small for gender classification.")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/home/xdu/智能座舱项目/Train/dataset/age_gender",
    )
    parser.add_argument("--gender_num_classes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--freeze_epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--img_h", type=int, default=128)
    parser.add_argument("--img_w", type=int, default=96)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training state from a checkpoint, including optimizer/scheduler progress.",
    )
    parser.add_argument(
        "--finetune_from",
        type=str,
        default=None,
        help="Load only model weights from a checkpoint and start a new fine-tuning run.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--export_onnx", action="store_true")
    parser.add_argument("--onnx_path", type=str, default="best_mobilenetv3_small_gender.onnx")
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument(
        "--input_mode",
        type=str,
        default="gray3",
        choices=["gray3", "rgb"],
        help="gray3 replicates grayscale to 3 channels and is recommended for IR deployment.",
    )
    args = parser.parse_args()
    if args.resume is not None and args.finetune_from is not None:
        parser.error("--resume and --finetune_from are mutually exclusive.")
    return args


class GenderDataset(Dataset):
    def __init__(self, split_dir, transform=None):
        self.split_dir = Path(split_dir)
        self.img_dir = self.split_dir / "img"
        self.label_dir = self.split_dir / "labels"
        self.transform = transform
        self.samples = []
        self.gender_counter = Counter()

        if not self.img_dir.exists() or not self.label_dir.exists():
            raise FileNotFoundError(f"Missing img/labels directory under {self.split_dir}")

        for image_path in sorted(self.img_dir.rglob("*")):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue

            relative_path = image_path.relative_to(self.img_dir)
            label_path = self.label_dir / relative_path.with_suffix(".txt")
            if not label_path.exists():
                raise FileNotFoundError(f"Missing label for image: {image_path}")

            content = label_path.read_text(encoding="utf-8").strip().split()
            if not content:
                raise ValueError(f"Invalid label format: {label_path}")

            if len(content) == 1:
                gender_label = int(content[0])
            else:
                gender_label = int(content[1])

            self.samples.append((image_path, gender_label))
            self.gender_counter[gender_label] += 1

        if not self.samples:
            raise FileNotFoundError(f"No samples found under {self.split_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, gender_label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        return image, torch.tensor(gender_label, dtype=torch.long)


class MobileNetV3GenderClassifier(nn.Module):
    def __init__(self, gender_num_classes, input_channels=3):
        super().__init__()
        backbone = timm.create_model("mobilenetv3_small_100", pretrained=True)
        # backbone = timm.create_model("mobilenetv3_large_100", pretrained=True)

        if input_channels == 1:
            old_conv = backbone.conv_stem
            backbone.conv_stem = nn.Conv2d(
                1,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            backbone.conv_stem.weight.data = old_conv.weight.data.mean(dim=1, keepdim=True)
        elif input_channels != 3:
            raise ValueError(f"Unsupported input_channels: {input_channels}")

        in_features = backbone.classifier.in_features
        backbone.classifier = nn.Identity()

        self.backbone = backbone
        self.gender_head = nn.Linear(in_features, gender_num_classes)
        self.input_channels = input_channels
        self.preprocess_mode = "gray1" if input_channels == 1 else "rgb"

    def forward(self, x):
        features = self.backbone(x)
        return self.gender_head(features)


def freeze_backbone(model):
    for name, param in model.named_parameters():
        if not name.startswith("gender_head"):
            param.requires_grad = False


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True


def resolve_eval_split(data_dir):
    val_dir = Path(data_dir) / "val"
    test_dir = Path(data_dir) / "test"

    val_img_dir = val_dir / "img"
    val_label_dir = val_dir / "labels"
    if val_img_dir.exists() and val_label_dir.exists() and any(val_img_dir.iterdir()):
        return val_dir, "val"

    test_img_dir = test_dir / "img"
    test_label_dir = test_dir / "labels"
    if test_img_dir.exists() and test_label_dir.exists() and any(test_img_dir.iterdir()):
        return test_dir, "test"

    raise FileNotFoundError("Neither val nor test split is available for evaluation.")


def infer_num_classes(dataset, gender_num_classes):
    if gender_num_classes is None:
        gender_num_classes = max(dataset.gender_counter.keys()) + 1
    return gender_num_classes


def summarize_split(name, dataset):
    print(f"{name} samples: {len(dataset)}")
    print(f"{name} gender labels: {dict(sorted(dataset.gender_counter.items()))}")


def export_onnx(model, onnx_path, img_h, img_w, opset=12):
    model.eval()
    model_cpu = model.to("cpu")
    input_channels = getattr(model_cpu, "input_channels", 3)
    dummy_input = torch.randn(1, input_channels, img_h, img_w, device="cpu")

    torch.onnx.export(
        model_cpu,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["gender_logits"],
        dynamic_axes={
            "input": {0: "batch"},
            "gender_logits": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    attach_onnx_metadata(
        onnx_path,
        {
            "input_channels": input_channels,
            "input_mode": getattr(model_cpu, "preprocess_mode", "rgb"),
        },
    )
    print(f"ONNX exported to: {onnx_path}")


def load_checkpoint_and_state_dict(checkpoint_path, map_location):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    return checkpoint, sanitize_state_dict(state_dict)


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    use_amp,
):
    model.train()
    total_loss = 0.0
    gender_correct = 0
    total = 0

    for images, gender_labels in tqdm(loader):
        images = images.to(device)
        gender_labels = gender_labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=use_amp):
            gender_logits = model(images)
            loss = criterion(gender_logits, gender_labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        gender_pred = gender_logits.argmax(dim=1)
        gender_correct += gender_pred.eq(gender_labels).sum().item()
        total += gender_labels.size(0)

    return {
        "loss": total_loss / len(loader),
        "gender_acc": 100.0 * gender_correct / total,
    }


@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
    use_amp,
):
    model.eval()
    total_loss = 0.0
    gender_correct = 0
    total = 0

    for images, gender_labels in tqdm(loader):
        images = images.to(device)
        gender_labels = gender_labels.to(device)

        with autocast(enabled=use_amp):
            gender_logits = model(images)
            loss = criterion(gender_logits, gender_labels)

        total_loss += loss.item()
        gender_pred = gender_logits.argmax(dim=1)
        gender_correct += gender_pred.eq(gender_labels).sum().item()
        total += gender_labels.size(0)

    return {
        "loss": total_loss / len(loader),
        "gender_acc": 100.0 * gender_correct / total,
    }


def print_metrics(prefix, metrics):
    print(f"{prefix} Loss: {metrics['loss']:.4f}")
    print(f"{prefix} Acc : gender={metrics['gender_acc']:.2f}%")


def build_transforms(args):
    if args.input_mode == "rgb":
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop((args.img_h, args.img_w)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(
                degrees=5,
                translate=(0.02, 0.02),
                scale=(0.95, 1.05),
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(DEFAULT_RGB_MEAN), std=list(DEFAULT_RGB_STD)),
            transforms.RandomErasing(p=0.25),
        ])
        val_transform = transforms.Compose([
            transforms.Resize((args.img_h, args.img_w)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(DEFAULT_RGB_MEAN), std=list(DEFAULT_RGB_STD)),
        ])
    else:
        gray_mean = [DEFAULT_GRAY_MEAN] * 3
        gray_std = [DEFAULT_GRAY_STD] * 3
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop((args.img_h, args.img_w)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(
                degrees=5,
                translate=(0.02, 0.02),
                scale=(0.95, 1.05),
            ),
            transforms.Grayscale(num_output_channels=3),
            transforms.RandomAutocontrast(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=gray_mean, std=gray_std),
            transforms.RandomErasing(p=0.25),
        ])
        val_transform = transforms.Compose([
            transforms.Resize((args.img_h, args.img_w)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=gray_mean, std=gray_std),
        ])

    return train_transform, val_transform


def main():
    args = get_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    input_channels = 3

    init_checkpoint_path = args.resume if args.resume is not None else args.finetune_from
    if init_checkpoint_path is not None and Path(init_checkpoint_path).is_file():
        init_meta, _ = load_checkpoint_and_state_dict(init_checkpoint_path, map_location="cpu")
        resume_input_mode = init_meta.get("input_mode") if isinstance(init_meta, dict) else None
        if resume_input_mode in {"gray3", "rgb"} and resume_input_mode != args.input_mode:
            print(
                f"Override input_mode from initial checkpoint: "
                f"{args.input_mode} -> {resume_input_mode}"
            )
            args.input_mode = resume_input_mode

    train_transform, val_transform = build_transforms(args)

    train_dir = Path(args.data_dir) / "train"
    eval_dir, eval_name = resolve_eval_split(args.data_dir)

    train_dataset = GenderDataset(train_dir, transform=train_transform)
    eval_dataset = GenderDataset(eval_dir, transform=val_transform)

    summarize_split("train", train_dataset)
    summarize_split(eval_name, eval_dataset)

    gender_num_classes = infer_num_classes(train_dataset, args.gender_num_classes)
    print(f"gender_num_classes={gender_num_classes}")
    print(f"input_mode={args.input_mode}, input_channels={input_channels}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        drop_last=True,
    )

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_amp,
    )

    model = MobileNetV3GenderClassifier(
        gender_num_classes,
        input_channels=input_channels,
    ).to(device)
    model.preprocess_mode = args.input_mode

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler(enabled=use_amp)

    best_score = 0.0
    start_epoch = 0
    patience = 8
    no_improve = 0
    best_path = "best_mobilenetv3_small_100_0324_gender_split_dataset_gray_3source_0325_random.pth"
    last_path = "last_mobilenetv3_small_100_0324_gender_split_dataset_gray_3source_0325_random.pth"

    if args.resume is not None and Path(args.resume).is_file():
        print(f"Loading checkpoint: {args.resume}")
        checkpoint, state_dict = load_checkpoint_and_state_dict(args.resume, map_location=device)
        model.load_state_dict(state_dict)
        optimizer_state = checkpoint.get("optimizer_state_dict") if isinstance(checkpoint, dict) else None
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
        scheduler_state = checkpoint.get("scheduler_state_dict") if isinstance(checkpoint, dict) else None
        if scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)
        scaler_state = checkpoint.get("scaler_state_dict") if isinstance(checkpoint, dict) else None
        if scaler_state is not None and use_amp:
            scaler.load_state_dict(scaler_state)
        best_score = checkpoint.get("best_score", 0.0)
        start_epoch = checkpoint.get("epoch", -1) + 1
        model.preprocess_mode = checkpoint.get("input_mode", args.input_mode)
        print(f"Resumed from epoch {start_epoch}, best_score={best_score:.2f}")
    elif args.finetune_from is not None and Path(args.finetune_from).is_file():
        print(f"Loading fine-tune weights: {args.finetune_from}")
        checkpoint, state_dict = load_checkpoint_and_state_dict(args.finetune_from, map_location=device)
        model.load_state_dict(state_dict)
        if isinstance(checkpoint, dict):
            model.preprocess_mode = checkpoint.get("input_mode", args.input_mode)
        print("Initialized model weights for fine-tuning. Optimizer and scheduler start fresh.")

    if start_epoch < args.freeze_epochs:
        print("Stage 1: Freeze backbone")
        freeze_backbone(model)

        for epoch in range(start_epoch, args.freeze_epochs):
            print(f"\nFreeze Epoch {epoch + 1}/{args.freeze_epochs}")
            train_metrics = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                scaler,
                device,
                use_amp,
            )
            eval_metrics = validate(
                model,
                eval_loader,
                criterion,
                device,
                use_amp,
            )
            print_metrics("Train", train_metrics)
            print_metrics(eval_name.capitalize(), eval_metrics)

    print("\nStage 2: Fine-tuning all layers")
    unfreeze_all(model)

    for epoch in range(max(start_epoch, args.freeze_epochs), args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp,
        )
        eval_metrics = validate(
            model,
            eval_loader,
            criterion,
            device,
            use_amp,
        )
        scheduler.step()

        print_metrics("Train", train_metrics)
        print_metrics(eval_name.capitalize(), eval_metrics)

        current_score = eval_metrics["gender_acc"]

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_score": best_score,
                "gender_num_classes": gender_num_classes,
                "input_channels": model.input_channels,
                "input_mode": model.preprocess_mode,
            },
            last_path,
        )

        if current_score >= best_score:
            best_score = current_score
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_score": best_score,
                    "gender_num_classes": gender_num_classes,
                    "input_channels": model.input_channels,
                    "input_mode": model.preprocess_mode,
                },
                best_path,
            )
            print("Saved BEST model.")
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            print("Early stopping triggered.")
            break

    print(f"\nTraining complete. Best score: {best_score:.2f}")

    if args.export_onnx:
        export_ckpt = None
        if Path(best_path).is_file():
            export_ckpt = best_path
        elif Path(last_path).is_file():
            export_ckpt = last_path

        if export_ckpt is None:
            print("No checkpoint found for ONNX export.")
        else:
            print(f"Loading checkpoint for ONNX export: {export_ckpt}")
            ckpt = torch.load(export_ckpt, map_location="cpu")
            model.load_state_dict(ckpt["model_state_dict"])
            export_onnx(model, args.onnx_path, args.img_h, args.img_w, opset=args.opset)


if __name__ == "__main__":
    main()

'''
 /home/xdu/anaconda3/envs/simlingo/bin/python \
  /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/mobilenet-small-gender.py \
  --data_dir /home/xdu/智能座舱项目/Train/dataset/age_gender \
  --epochs 100 \
  --batch_size 256 \
  --device cuda

/home/xdu/anaconda3/envs/simlingo/bin/python \
  /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/mobilenet-small-gender.py \
  --data_dir /home/xdu/智能座舱项目/Train/dataset/age_gender/imdb_wiki_combined \
  --epochs 100 \
  --batch_size 4096 \
  --device cuda

  
/home/xdu/anaconda3/envs/simlingo/bin/python \
  /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/mobilenet-small-gender.py \
  --data_dir /home/xdu/智能座舱项目/Train/dataset/age_gender/imdb_wiki_combined_clean_v2 \
  --epochs 30 \
  --freeze_epochs 3 \
  --batch_size 512 \
  --lr 1e-4 \
  --input_mode rgb \
  --device cuda

  
/home/xdu/anaconda3/envs/simlingo/bin/python \
  /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/mobilenet-small-gender.py \
  --data_dir /home/xdu/智能座舱项目/Train/dataset/age_gender/three_source_age_gender\
  --epochs 60 \
  --freeze_epochs 3 \
  --batch_size 512 \
  --lr 1e-4 \
  --input_mode gray3 \
  --device cuda

/home/xdu/anaconda3/envs/simlingo/bin/python \
  /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/mobilenet-small-gender.py \
  --data_dir /home/xdu/智能座舱项目/Train/dataset/age_gender/gender_split_dataset \
  --finetune_from /home/xdu/智能座舱项目/Train/best_mobilenetv3_small_gender_imdb_wiki_gray3.pth \
  --epochs 20 \
  --freeze_epochs 3 \
  --batch_size 128 \
  --lr 1e-5 \
  --device cuda


'''
