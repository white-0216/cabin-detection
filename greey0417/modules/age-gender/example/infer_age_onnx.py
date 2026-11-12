import argparse
from pathlib import Path

import onnxruntime as ort
import numpy as np

from age_gender_common import (
    annotate_and_save,
    collect_image_paths,
    parse_label_names,
    preprocess_numpy_for_onnx,
    resolve_preprocess_mode,
    softmax_numpy,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Infer age with an ONNX model.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Single image path")
    group.add_argument("--image-dir", type=str, help="Directory of images")
    parser.add_argument("--onnx-path", type=str, required=True, help="ONNX model path")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save visualization results")
    parser.add_argument("--img_h", type=int, default=128)
    parser.add_argument("--img_w", type=int, default=96)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--age-num-classes", type=int, default=None)
    parser.add_argument("--age-names", type=str, default=None)
    parser.add_argument(
        "--loss-type",
        type=str,
        default="auto",
        choices=["auto", "ce", "ordinal"],
        help="Override age head type. auto uses ONNX metadata when available.",
    )
    parser.add_argument(
        "--input-mode",
        type=str,
        default="auto",
        choices=["auto", "gray1", "gray3", "rgb"],
        help="Override preprocessing mode. auto uses ONNX metadata when available.",
    )
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--max-images", type=int, default=0)
    return parser.parse_args()


def resolve_providers(device):
    providers = ["CPUExecutionProvider"]
    if device == "cuda":
        cuda_provider = "CUDAExecutionProvider"
        if cuda_provider in ort.get_available_providers():
            providers = [cuda_provider, "CPUExecutionProvider"]
    return providers


def infer_age_loss_type(metadata, requested_loss_type):
    if requested_loss_type in {"ce", "ordinal"}:
        return requested_loss_type
    metadata_loss_type = metadata.get("age_loss_type")
    if metadata_loss_type in {"ce", "ordinal"}:
        return metadata_loss_type
    return "ce"


def infer_age_num_classes_from_output(output_meta, metadata, requested_age_num_classes, age_loss_type):
    if requested_age_num_classes is not None:
        return requested_age_num_classes

    metadata_age_num_classes = metadata.get("age_num_classes")
    if metadata_age_num_classes is not None:
        return int(metadata_age_num_classes)

    output_shape = output_meta.shape
    if len(output_shape) < 2 or not isinstance(output_shape[1], int):
        raise ValueError("Please provide --age-num-classes when ONNX output shape is dynamic.")

    output_width = int(output_shape[1])
    if age_loss_type == "ordinal":
        return output_width + 1
    return output_width


def decode_age_outputs(age_output, age_num_classes, age_loss_type):
    age_output = np.asarray(age_output, dtype=np.float32).reshape(-1)
    if age_loss_type != "ordinal":
        age_probs = softmax_numpy(age_output)
    else:
        threshold_probs = 1.0 / (1.0 + np.exp(-age_output))
        class_probs = [1.0 - threshold_probs[0]]
        for idx in range(1, age_num_classes - 1):
            class_probs.append(threshold_probs[idx - 1] - threshold_probs[idx])
        class_probs.append(threshold_probs[-1])
        age_probs = np.asarray(class_probs, dtype=np.float32)
        age_probs = np.clip(age_probs, a_min=0.0, a_max=None)
        age_probs = age_probs / max(float(age_probs.sum()), 1e-8)

    age_id = int(age_probs.argmax())
    age_conf = float(age_probs[age_id])
    return age_id, age_conf


def format_prediction(age_name, age_conf):
    return f"age={age_name} {age_conf:.2f}"


def make_class_dir_name(age_id, age_name):
    safe_name = age_name.replace("/", "_").replace("\\", "_")
    return f"{age_id}_{safe_name}"


def build_save_path(output_dir, class_dir_name, image_path, image_dir=None):
    if image_dir is not None:
        relative_path = image_path.relative_to(image_dir)
        return output_dir / class_dir_name / relative_path.parent / f"pred_{image_path.name}"
    return output_dir / class_dir_name / f"pred_{image_path.name}"


def main():
    args = parse_args()
    providers = resolve_providers(args.device)
    session = ort.InferenceSession(args.onnx_path, providers=providers)

    image_paths = collect_image_paths(
        image=args.image,
        image_dir=args.image_dir,
        recursive=args.recursive,
        max_images=args.max_images,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir_root = Path(args.image_dir) if args.image_dir is not None else None

    print(f"loaded onnx: {args.onnx_path}")
    print(f"providers: {providers}")
    print(f"images to infer: {len(image_paths)}")

    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    input_channels = int(input_meta.shape[1])
    metadata = session.get_modelmeta().custom_metadata_map
    preprocess_mode = resolve_preprocess_mode(
        args.input_mode,
        input_channels,
        metadata.get("input_mode"),
    )
    age_loss_type = infer_age_loss_type(metadata, args.loss_type)
    print(f"preprocess mode: {preprocess_mode}")
    print(f"age loss type: {age_loss_type}")

    outputs = session.get_outputs()
    if len(outputs) != 1:
        raise ValueError(f"Expected single output age_logits, got {len(outputs)} outputs")
    output_meta = outputs[0]
    output_name = output_meta.name
    age_num_classes = infer_age_num_classes_from_output(
        output_meta,
        metadata,
        args.age_num_classes,
        age_loss_type,
    )
    age_names = parse_label_names(args.age_names, age_num_classes, "age")

    for idx, image_path in enumerate(image_paths, start=1):
        input_tensor = preprocess_numpy_for_onnx(
            image_path,
            args.img_h,
            args.img_w,
            input_mode=preprocess_mode,
        )
        age_output = session.run([output_name], {input_name: input_tensor})[0]
        age_id, age_conf = decode_age_outputs(age_output[0], age_num_classes, age_loss_type)

        text = format_prediction(age_names[age_id], age_conf)
        class_dir_name = make_class_dir_name(age_id, age_names[age_id])
        save_path = build_save_path(output_dir, class_dir_name, image_path, image_dir_root)
        annotate_and_save(image_path, [text], save_path)
        print(f"[{idx}/{len(image_paths)}] {image_path.name} -> {save_path} | {text}")


if __name__ == "__main__":
    main()
'''
/home/xdu/anaconda3/envs/simlingo/bin/python \
  /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/infer_age_onnx.py \
  --onnx-path /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/model/best_mobilenetv3_small_age_only_raw_4source_8_2_c2_40000_ordinal_gray3_ordinal.onnx \
  --image-dir /home/xdu/智能座舱项目/DMS_OMS/dms-v1/debug_out-03262/age_gender \
  --output-dir /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/output/age_onnx_vis \
  --device cuda \
  --loss-type auto \
  --recursive


'''