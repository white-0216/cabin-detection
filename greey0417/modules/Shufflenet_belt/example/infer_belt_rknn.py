"""
RKNN inference for belt classifier (2 classes).

Usage (device/NPU):
    python modules/Shufflenet_belt/example/infer_belt_rknn.py --model models/Shufflenet_belt/belt_cls.rknn --image modules/Shufflenet_belt/example/test.jpg  --target rk3576 --int8

PC 模拟（无板卡）:
    python modules/Shufflenet_belt/example/infer_belt_rknn.py --pc-sim --onnx models/Shufflenet_belt/belt_cls.onnx --image modules/Shufflenet_belt/example/test.jpg --target rk3576 --int8

Notes:
- 预处理与训练一致：Resize(320x240) -> RGB -> /255 -> Normalize(mean/std) -> NCHW
- INT8 模型：脚本默认仍走 float32 输入，RKNN 内部会用模型 mean/std 处理；
  若要自己量化为 int8，可按需要修改。
"""
import argparse
import cv2
import numpy as np
import os
from rknn.api import RKNN

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def preprocess(img, size=(320, 240)):
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = img.transpose(2, 0, 1)  # CHW
    return img[np.newaxis, ...].astype(np.float32)   # NCHW

def preprocess_int8(img, size=(320, 240)):
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.transpose(2, 0, 1)  # CHW
    return img[np.newaxis, ...].astype(np.uint8)


def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='belt_cls.rknn', help='RKNN model path')
    ap.add_argument('--onnx', default='belt_cls.onnx', help='ONNX path for pc-sim')
    ap.add_argument('--image', required=True)
    ap.add_argument('--labels', default=None, help='label file, one per line')
    ap.add_argument('--target', default='rk3576')
    ap.add_argument('--pc-sim', action='store_true', help='Use simulator (build from ONNX)')
    ap.add_argument('--int8', action='store_true', help='Use uint8 input path for INT8 model')
    return ap.parse_args()


def main():
    args = parse_args()
    rknn = RKNN()

    if args.pc_sim:
        rknn.config(
            target_platform=args.target,
            mean_values=[[m * 255 for m in MEAN]],
            std_values=[[s * 255 for s in STD]],
        )
        assert rknn.load_onnx(args.onnx) == 0
        assert rknn.build(do_quantization=False) == 0
        assert rknn.init_runtime() == 0
    else:
        assert rknn.load_rknn(args.model) == 0
        # 若板子未连接，会失败；可改为 target=None 走 PC 模拟
        init_ret = rknn.init_runtime(target=args.target)
        if init_ret != 0:
            rknn.release()
            raise RuntimeError("init_runtime failed; ensure board is connected or use --pc-sim")

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f'fail to read {args.image}')
    inp = preprocess_int8(img) if args.int8 else preprocess(img)
    outputs = rknn.inference(inputs=[inp], data_format='nchw')
    logits = outputs[0]
    probs = softmax(logits)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])

    if args.labels and os.path.isfile(args.labels):
        labels = [l.strip() for l in open(args.labels)]
        name = labels[idx] if idx < len(labels) else str(idx)
    else:
        name = str(idx)
    # 修改第94行，将集合改为元组或列表
    result = ("belt", "no_belt")  # 或者 ["belt", "no_belt"]
    print(f'pred: {result[idx]}, prob={conf:.4f}')

    rknn.release()


if __name__ == '__main__':
    main()
