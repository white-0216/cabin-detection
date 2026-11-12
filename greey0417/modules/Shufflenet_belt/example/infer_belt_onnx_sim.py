"""
PC 模拟（无板卡）执行腰带分类：
    python modules/Shufflenet_belt/example/infer_belt_onnx_sim.py \
        --onnx models/Shufflenet_belt/belt_cls.onnx \
        --image modules/Shufflenet_belt/example/test.jpg \
        --labels modules/Shufflenet_belt/label.name \
        --int8 

红外图示例：
    python modules/Shufflenet_belt/example/infer_belt_onnx_sim.py \
        --onnx models/Shufflenet_belt/belt_cls.onnx \
        --ir_image modules/Shufflenet_belt/example/test_ir.png \
        --labels modules/Shufflenet_belt/label.name

可选参数:
    --int8   使用 uint8 输入路径（若模型是 INT8 量化）
    --save   结果保存路径（默认 result_belt.jpg）
    --ir_image 输入为红外图像（自动转为 RGB 后推理）
"""
import argparse
import os
import time
import cv2
import numpy as np
from rknn.api import RKNN

# 与训练一致的归一化
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMG_SIZE = (320, 240)  # W, H


def preprocess_float(img):
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = img.transpose(2, 0, 1)  # CHW
    return img[np.newaxis, ...]  # NCHW float32


def preprocess_int8(img):
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.transpose(2, 0, 1)  # CHW
    return img[np.newaxis, ...].astype(np.uint8)  # NCHW uint8


def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="belt_cls.onnx", help="ONNX model path")

    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="input RGB/BGR image path")
    group.add_argument("--ir_image", help="input infrared image path (converted to RGB before inference)")

    ap.add_argument("--labels", default="label.name", help="label file (one name per line)")
    ap.add_argument("--int8", action="store_true", help="use uint8 input for INT8 quantized model")
    ap.add_argument("--save", default="result_belt.jpg", help="save path (image copy with prediction text)")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.ir_image:
        # 红外图默认是单通道；转成 3 通道 BGR 以兼容后续的 BGR->RGB 预处理
        img = cv2.imread(args.ir_image, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"failed to read infrared image: {args.ir_image}")

        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(f"failed to read image: {args.image}")

    rknn = RKNN()
    # PC 模拟：load ONNX -> build -> init_runtime(target=None)
    rknn.config(
        mean_values=[[m * 255 for m in MEAN]],
        std_values=[[s * 255 for s in STD]],
        target_platform="rk3576",  # 任意支持的 target，用于量化信息；PC 模拟 target=None
    )
    assert rknn.load_onnx(args.onnx) == 0
    assert rknn.build(do_quantization=False) == 0
    assert rknn.init_runtime() == 0  # target=None => PC 模拟

    inp = preprocess_int8(img) if args.int8 else preprocess_float(img)
    # rknn-toolkit2 模拟器不接受 float64，这里做一次保险性转换
    if args.int8:
        inp = inp.astype(np.uint8, copy=False)
    else:
        inp = inp.astype(np.float32, copy=False)

    t0 = time.time()
    outputs = rknn.inference(inputs=[inp], data_format="nchw")
    if outputs is None:
        raise RuntimeError("rknn inference failed, outputs is None")
    infer_ms = (time.time() - t0) * 1000

    logits = outputs[0]
    probs = softmax(logits)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])

    if os.path.isfile(args.labels):
        labels = [l.strip() for l in open(args.labels, encoding="utf-8")]
        name = labels[idx] if idx < len(labels) else str(idx)
    else:
        name = str(idx)

    print(f"pred: {idx} ({name}), prob={conf:.4f}, time={infer_ms:.2f} ms")

    # 可视化：在左上角写预测
    vis = img.copy()
    cv2.putText(vis, f"{name}:{conf:.3f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.imwrite(args.save, vis)
    print(f"saved {args.save}")

    rknn.release()


if __name__ == "__main__":
    main()
