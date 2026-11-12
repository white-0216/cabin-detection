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
)


# 0: 0-6岁 1: 8-16岁 2: 18岁
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_args():
    parser = argparse.ArgumentParser(description="Train MobileNetV3-Small for age classification.")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/home/xdu/智能座舱项目/Train/dataset/age_gender",
    )
    parser.add_argument("--age_num_classes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--freeze_epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--img_h", type=int, default=128)
    parser.add_argument("--img_w", type=int, default=96)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--export_onnx", action="store_true")
    parser.add_argument("--onnx_path", type=str, default="best_mobilenetv3_small_age.onnx")
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument(
        "--input_mode",
        type=str,
        default="gray3",
        choices=["gray3", "rgb"],
        help="gray3 replicates grayscale to 3 channels and is recommended for IR deployment.",
    )
    parser.add_argument(
        "--loss_type",
        type=str,
        default="ce",
        choices=["ce", "ordinal"],
        help="ce uses cross-entropy classification; ordinal uses CORAL-style ordinal regression.",
    )
    return parser.parse_args()


class AgeDataset(Dataset):
    def __init__(self, split_dir, transform=None):
        self.split_dir = Path(split_dir)
        self.img_dir = self.split_dir / "img"
        self.label_dir = self.split_dir / "labels"
        self.transform = transform
        self.samples = []
        self.age_counter = Counter()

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

            # Compatible with both "age" and "age gender" label files.
            age_label = int(content[0])
            self.samples.append((image_path, age_label))
            self.age_counter[age_label] += 1

        if not self.samples:
            raise FileNotFoundError(f"No samples found under {self.split_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, age_label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        return image, torch.tensor(age_label, dtype=torch.long)


class CoralAgeHead(nn.Module):
    def __init__(self, in_features, age_num_classes):
        super().__init__()
        if age_num_classes < 2:
            raise ValueError("Ordinal regression requires at least 2 age classes.")
        self.weight = nn.Parameter(torch.empty(in_features, 1))
        self.bias = nn.Parameter(torch.zeros(age_num_classes - 1))
        nn.init.normal_(self.weight, mean=0.0, std=0.01)

    def forward(self, features):
        base = features @ self.weight
        return base + self.bias


class MobileNetV3AgeClassifier(nn.Module):
    def __init__(self, age_num_classes, input_channels=3, loss_type="ce"):
        super().__init__()
        backbone = timm.create_model("mobilenetv3_small_100", pretrained=True)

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
        if loss_type == "ordinal":
            self.age_head = CoralAgeHead(in_features, age_num_classes)
        else:
            self.age_head = nn.Linear(in_features, age_num_classes)
        self.input_channels = input_channels
        self.age_num_classes = age_num_classes
        self.loss_type = loss_type
        self.preprocess_mode = "gray1" if input_channels == 1 else "rgb"

    def forward(self, x):
        features = self.backbone(x)
        return self.age_head(features)


def freeze_backbone(model):
    for name, param in model.named_parameters():
        if not name.startswith("age_head"):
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


def infer_num_classes(dataset, age_num_classes):
    if age_num_classes is None:
        age_num_classes = max(dataset.age_counter.keys()) + 1
    return age_num_classes


def summarize_split(name, dataset):
    print(f"{name} samples: {len(dataset)}")
    print(f"{name} age labels: {dict(sorted(dataset.age_counter.items()))}")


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
        output_names=["age_logits"],
        dynamic_axes={
            "input": {0: "batch"},
            "age_logits": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    attach_onnx_metadata(
        onnx_path,
        {
            "input_channels": input_channels,
            "input_mode": getattr(model_cpu, "preprocess_mode", "rgb"),
            "age_num_classes": getattr(model_cpu, "age_num_classes", None),
            "age_loss_type": getattr(model_cpu, "loss_type", "ce"),
            "age_output_type": (
                "ordinal_logits" if getattr(model_cpu, "loss_type", "ce") == "ordinal" else "class_logits"
            ),
            "ordinal_num_thresholds": (
                getattr(model_cpu, "age_num_classes", 1) - 1
                if getattr(model_cpu, "loss_type", "ce") == "ordinal"
                else 0
            ),
        },
    )
    print(f"ONNX exported to: {onnx_path}")


def build_age_criterion(loss_type):
    if loss_type == "ordinal":
        return nn.BCEWithLogitsLoss()
    return nn.CrossEntropyLoss(label_smoothing=0.1)


def build_ordinal_targets(age_labels, age_num_classes):
    thresholds = torch.arange(age_num_classes - 1, device=age_labels.device)
    return (age_labels.unsqueeze(1) > thresholds.unsqueeze(0)).to(dtype=torch.float32)


def age_outputs_to_probs(age_outputs, age_num_classes, loss_type):
    if loss_type != "ordinal":
        return torch.softmax(age_outputs, dim=1)

    threshold_probs = torch.sigmoid(age_outputs)
    class_probs = [1.0 - threshold_probs[:, 0]]
    for idx in range(1, age_num_classes - 1):
        class_probs.append(threshold_probs[:, idx - 1] - threshold_probs[:, idx])
    class_probs.append(threshold_probs[:, -1])
    class_probs = torch.stack(class_probs, dim=1)
    class_probs = class_probs.clamp_min(0.0)
    class_probs = class_probs / class_probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return class_probs


def compute_age_loss(age_outputs, age_labels, criterion, age_num_classes, loss_type):
    if loss_type == "ordinal":
        ordinal_targets = build_ordinal_targets(age_labels, age_num_classes)
        return criterion(age_outputs, ordinal_targets)
    return criterion(age_outputs, age_labels)


def decode_age_predictions(age_outputs, age_num_classes, loss_type):
    age_probs = age_outputs_to_probs(age_outputs, age_num_classes, loss_type)
    age_pred = age_probs.argmax(dim=1)
    return age_pred, age_probs


def finalize_per_class_accuracy(per_class_correct, per_class_total):
    per_class_acc = []
    for correct, total in zip(per_class_correct.tolist(), per_class_total.tolist()):
        if total > 0:
            per_class_acc.append(100.0 * correct / total)
        else:
            per_class_acc.append(None)
    return per_class_acc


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
    age_correct = 0
    age_abs_error = 0.0
    total = 0
    per_class_correct = torch.zeros(model.age_num_classes, dtype=torch.long)
    per_class_total = torch.zeros(model.age_num_classes, dtype=torch.long)

    for images, age_labels in tqdm(loader):
        images = images.to(device)
        age_labels = age_labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=use_amp):
            age_outputs = model(images)
            loss = compute_age_loss(
                age_outputs,
                age_labels,
                criterion,
                model.age_num_classes,
                model.loss_type,
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        age_pred, _age_probs = decode_age_predictions(
            age_outputs,
            model.age_num_classes,
            model.loss_type,
        )
        age_correct += age_pred.eq(age_labels).sum().item()
        age_abs_error += (age_pred - age_labels).abs().sum().item()
        total += age_labels.size(0)
        per_class_total += torch.bincount(age_labels, minlength=model.age_num_classes).cpu()
        correct_labels = age_labels[age_pred.eq(age_labels)]
        if correct_labels.numel() > 0:
            per_class_correct += torch.bincount(correct_labels, minlength=model.age_num_classes).cpu()

    return {
        "loss": total_loss / len(loader),
        "age_acc": 100.0 * age_correct / total,
        "age_mae": age_abs_error / total,
        "age_per_class_acc": finalize_per_class_accuracy(per_class_correct, per_class_total),
        "age_per_class_total": per_class_total.tolist(),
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
    age_correct = 0
    age_abs_error = 0.0
    total = 0
    per_class_correct = torch.zeros(model.age_num_classes, dtype=torch.long)
    per_class_total = torch.zeros(model.age_num_classes, dtype=torch.long)

    for images, age_labels in tqdm(loader):
        images = images.to(device)
        age_labels = age_labels.to(device)

        with autocast(enabled=use_amp):
            age_outputs = model(images)
            loss = compute_age_loss(
                age_outputs,
                age_labels,
                criterion,
                model.age_num_classes,
                model.loss_type,
            )

        total_loss += loss.item()
        age_pred, _age_probs = decode_age_predictions(
            age_outputs,
            model.age_num_classes,
            model.loss_type,
        )
        age_correct += age_pred.eq(age_labels).sum().item()
        age_abs_error += (age_pred - age_labels).abs().sum().item()
        total += age_labels.size(0)
        per_class_total += torch.bincount(age_labels, minlength=model.age_num_classes).cpu()
        correct_labels = age_labels[age_pred.eq(age_labels)]
        if correct_labels.numel() > 0:
            per_class_correct += torch.bincount(correct_labels, minlength=model.age_num_classes).cpu()

    return {
        "loss": total_loss / len(loader),
        "age_acc": 100.0 * age_correct / total,
        "age_mae": age_abs_error / total,
        "age_per_class_acc": finalize_per_class_accuracy(per_class_correct, per_class_total),
        "age_per_class_total": per_class_total.tolist(),
    }


def print_metrics(prefix, metrics):
    print(f"{prefix} Loss: {metrics['loss']:.4f}")
    print(f"{prefix} Acc : age={metrics['age_acc']:.2f}%")
    print(f"{prefix} MAE : age={metrics['age_mae']:.4f}")
    per_class_parts = []
    for class_id, (acc, total) in enumerate(zip(metrics["age_per_class_acc"], metrics["age_per_class_total"])):
        if acc is None:
            per_class_parts.append(f"{class_id}=N/A(n={total})")
        else:
            per_class_parts.append(f"{class_id}={acc:.2f}%(n={total})")
    print(f"{prefix} Per-class Acc: " + ", ".join(per_class_parts))


def build_transforms(args):
    if args.input_mode == "rgb":
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop((args.img_h, args.img_w), scale=(0.8, 1.0)),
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
            transforms.RandomResizedCrop((args.img_h, args.img_w), scale=(0.8, 1.0)),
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

    if args.resume is not None and Path(args.resume).is_file():
        resume_meta = torch.load(args.resume, map_location="cpu")
        resume_input_mode = resume_meta.get("input_mode")
        if resume_input_mode in {"gray3", "rgb"} and resume_input_mode != args.input_mode:
            print(
                f"Override input_mode from resume checkpoint: "
                f"{args.input_mode} -> {resume_input_mode}"
            )
            args.input_mode = resume_input_mode
        resume_loss_type = resume_meta.get("age_loss_type")
        if resume_loss_type in {"ce", "ordinal"} and resume_loss_type != args.loss_type:
            print(
                f"Override loss_type from resume checkpoint: "
                f"{args.loss_type} -> {resume_loss_type}"
            )
            args.loss_type = resume_loss_type

    train_transform, val_transform = build_transforms(args)

    train_dir = Path(args.data_dir) / "train"
    eval_dir, eval_name = resolve_eval_split(args.data_dir)

    train_dataset = AgeDataset(train_dir, transform=train_transform)
    eval_dataset = AgeDataset(eval_dir, transform=val_transform)

    summarize_split("train", train_dataset)
    summarize_split(eval_name, eval_dataset)

    age_num_classes = infer_num_classes(train_dataset, args.age_num_classes)
    print(f"age_num_classes={age_num_classes}")
    print(f"input_mode={args.input_mode}, input_channels={input_channels}")
    print(f"loss_type={args.loss_type}")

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

    model = MobileNetV3AgeClassifier(
        age_num_classes,
        input_channels=input_channels,
        loss_type=args.loss_type,
    ).to(device)
    model.preprocess_mode = args.input_mode

    criterion = build_age_criterion(args.loss_type)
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
    ckpt_suffix = f"{args.input_mode}_{args.loss_type}"
    best_path = f"best_mobilenetv3_small_age_only_raw_4source_8_2_c2_40000_ordinal_{ckpt_suffix}.pth"
    last_path = f"last_mobilenetv3_small_age_only_raw_4source_8_2_c2_40000_ordinal_{ckpt_suffix}.pth"

    if args.resume is not None and Path(args.resume).is_file():
        print(f"Loading checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_score = checkpoint.get("best_score", 0.0)
        start_epoch = checkpoint.get("epoch", -1) + 1
        model.preprocess_mode = checkpoint.get("input_mode", args.input_mode)
        model.loss_type = checkpoint.get("age_loss_type", args.loss_type)
        print(f"Resumed from epoch {start_epoch}, best_score={best_score:.2f}")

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

        current_score = eval_metrics["age_acc"]

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_score": best_score,
                "age_num_classes": age_num_classes,
                "input_channels": model.input_channels,
                "input_mode": model.preprocess_mode,
                "age_loss_type": model.loss_type,
                "ordinal_num_thresholds": age_num_classes - 1 if model.loss_type == "ordinal" else 0,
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
                    "best_score": best_score,
                    "age_num_classes": age_num_classes,
                    "input_channels": model.input_channels,
                    "input_mode": model.preprocess_mode,
                    "age_loss_type": model.loss_type,
                    "ordinal_num_thresholds": age_num_classes - 1 if model.loss_type == "ordinal" else 0,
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
  /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/mobilenet-small-age.py \
  --data_dir /home/xdu/智能座舱项目/Train/dataset/age_gender/age_only_three_source_imdb_wiki_8_2 \
  --epochs 100 \
  --batch_size 256 \
  --loss_type ordinal \
  --device cuda

#序数逻辑回归
/home/xdu/anaconda3/envs/simlingo/bin/python \
  /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/mobilenet-small-age.py \
  --data_dir /home/xdu/智能座舱项目/Train/dataset/age_gender/age_only_raw_4source_8_2_c2_40000 \
  --epochs 100 \
  --batch_size 256 \
  --input_mode gray3 \
  --device cuda \
  --loss_type ordinal


'''
