import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import timm

# NORM_MEAN = 0.42
# NORM_STD = 0.26
# mean=[0.3556], std=[0.2785])
NORM_MEAN = 0.3556
NORM_STD = 0.2785

def build_mobilenetv3_model(num_classes):
    # model = timm.create_model('mobilenetv3_small_100', pretrained=False)
    model = timm.create_model('mobilenetv3_large_100', pretrained=False)

    old_conv = model.conv_stem
    model.conv_stem = nn.Conv2d(
        1,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False
    )
    model.conv_stem.weight.data = old_conv.weight.data.mean(dim=1, keepdim=True)

    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)

    return model


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--num_classes', type=int, required=True)
    parser.add_argument('--img_h', type=int, default=128)
    parser.add_argument('--img_w', type=int, default=96)
    parser.add_argument('--onnx_path', type=str, default='mobilenetv3_small.onnx')
    parser.add_argument('--onnx_dynamic', action='store_true',
                        help='Export ONNX with dynamic batch axis (not supported by RKNN)')
    parser.add_argument('--opset', type=int, default=12)
    parser.add_argument('--image', type=str, default=None)
    parser.add_argument('--backend', type=str, choices=['onnxruntime', 'torch', 'rknn'], default='onnxruntime')
    parser.add_argument('--rknn_path', type=str, default='mobilenetv3_small.rknn')
    parser.add_argument('--target', type=str, default='rk3576',
                        help='RKNN target, e.g. rk3566/rk3568/rk3588/rk3576/rv1126')
    parser.add_argument('--export_rknn', action='store_true',
                        help='Export RKNN from ONNX (requires rknn-toolkit2)')
    parser.add_argument('--quant', action='store_true', help='Enable INT8 quantization for RKNN')
    parser.add_argument('--dataset', type=str, default=None,
                        help='Calibration list for RKNN quantization (one image path per line)')
    parser.add_argument('--rknn_pc_sim', action='store_true',
                        help='Use RKNN PC simulator (load onnx+build, no board required)')
    parser.add_argument('--rknn_int8_input', action='store_true',
                        help='Use uint8 input for RKNN INT8 model (no /255, no normalize)')
    return parser.parse_args()


def export_onnx(model, onnx_path, img_h, img_w, opset=12, dynamic=False):
    model.eval()
    model_cpu = model.to('cpu')
    dummy_input = torch.randn(1, 1, img_h, img_w, device='cpu')

    dynamic_axes = {'input': {0: 'batch'}, 'logits': {0: 'batch'}} if dynamic else None
    torch.onnx.export(
        model_cpu,
        dummy_input,
        onnx_path,
        input_names=['input'],
        output_names=['logits'],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True
    )
    print(f"ONNX exported to: {onnx_path}")


def preprocess_image(image_path, img_h, img_w):
    tfm = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_h, img_w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[NORM_MEAN], std=[NORM_STD])
    ])
    img = Image.open(image_path).convert('RGB')
    tensor = tfm(img).unsqueeze(0)  # [1,1,H,W]
    return tensor


def preprocess_image_rknn(image_path, img_h, img_w, int8_input=False):
    img = Image.open(image_path).convert('L')
    img = img.resize((img_w, img_h), resample=Image.BILINEAR)
    arr = np.array(img)
    if int8_input:
        data = arr[np.newaxis, np.newaxis, ...].astype(np.uint8)
    else:
        data = arr.astype(np.float32)[np.newaxis, np.newaxis, ...]
    return data  # NCHW


def infer_onnx(onnx_path, input_tensor):
    try:
        import onnxruntime as ort
    except Exception as e:
        raise RuntimeError(
            "onnxruntime not available. Install it with: pip install onnxruntime"
        ) from e

    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    input_name = sess.get_inputs()[0].name
    logits = sess.run(None, {input_name: input_tensor.numpy().astype(np.float32)})[0]
    return logits


def infer_torch(model, input_tensor):
    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
    return logits.cpu().numpy()


def export_rknn(onnx_path, rknn_path, img_h, img_w, target, quant=False, dataset=None):
    try:
        from rknn.api import RKNN
    except Exception as e:
        raise RuntimeError(
            "rknn-toolkit2 not available. Install it before exporting RKNN."
        ) from e

    if quant and not dataset:
        raise ValueError("Quantization enabled but --dataset not provided.")

    rknn = RKNN()
    cfg = dict(
        target_platform=target,
        mean_values=[[NORM_MEAN * 255.0]],
        std_values=[[NORM_STD * 255.0]],
        output_optimize=False,
        optimization_level=0,
    )
    if quant:
        cfg['quantized_dtype'] = 'w8a8'
    rknn.config(**cfg)

    ret = rknn.load_onnx(model=onnx_path, input_size_list=[[1, img_h, img_w]])
    if ret != 0:
        raise RuntimeError(f'load_onnx failed: {ret}')

    ret = rknn.build(do_quantization=quant, dataset=dataset if quant else None)
    if ret != 0:
        raise RuntimeError(f'build failed: {ret}')

    ret = rknn.export_rknn(rknn_path)
    if ret != 0:
        raise RuntimeError(f'export_rknn failed: {ret}')

    print(f'RKNN saved to: {rknn_path}')
    rknn.release()


def infer_rknn(rknn_path, onnx_path, input_data, img_h, img_w, target, pc_sim=False):
    try:
        from rknn.api import RKNN
    except Exception as e:
        raise RuntimeError(
            "rknn-toolkit2 not available. Install it before RKNN inference."
        ) from e

    rknn = RKNN()
    try:
        if pc_sim:
            rknn.config(
                target_platform=target,
                mean_values=[[NORM_MEAN * 255.0]],
                std_values=[[NORM_STD * 255.0]],
                output_optimize=False,
                optimization_level=0,
            )
            assert rknn.load_onnx(model=onnx_path, input_size_list=[[1, img_h, img_w]]) == 0
            assert rknn.build(do_quantization=False) == 0
            assert rknn.init_runtime() == 0
        else:
            assert rknn.load_rknn(rknn_path) == 0
            init_ret = rknn.init_runtime(target=target)
            if init_ret != 0:
                raise RuntimeError("init_runtime failed; ensure board connected or use --rknn_pc_sim")

        outputs = rknn.inference(inputs=[input_data], data_format='nchw')
        logits = np.array(outputs[0], dtype=np.float32)
        return logits
    finally:
        rknn.release()


def main():
    args = get_args()

    if not os.path.isfile(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    model = build_mobilenetv3_model(args.num_classes)
    ckpt = torch.load(args.ckpt, map_location='cpu')
    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        model.load_state_dict(ckpt)

    if args.export_rknn and args.onnx_dynamic:
        print("[Warn] --onnx_dynamic not supported by RKNN; exporting static ONNX.")
        use_dynamic = False
    else:
        use_dynamic = args.onnx_dynamic

    export_onnx(model, args.onnx_path, args.img_h, args.img_w, opset=args.opset, dynamic=use_dynamic)

    if args.export_rknn:
        export_rknn(
            args.onnx_path,
            args.rknn_path,
            args.img_h,
            args.img_w,
            target=args.target,
            quant=args.quant,
            dataset=args.dataset
        )

    if args.image is None:
        print("No --image provided, inference skipped.")
        return

    if args.backend == 'rknn':
        if not args.rknn_pc_sim and not os.path.isfile(args.rknn_path):
            raise FileNotFoundError(f"RKNN model not found: {args.rknn_path}")
        input_data = preprocess_image_rknn(
            args.image, args.img_h, args.img_w, int8_input=args.rknn_int8_input
        )
        logits = infer_rknn(
            args.rknn_path,
            args.onnx_path,
            input_data,
            args.img_h,
            args.img_w,
            target=args.target,
            pc_sim=args.rknn_pc_sim
        )
    else:
        input_tensor = preprocess_image(args.image, args.img_h, args.img_w)
        if args.backend == 'onnxruntime':
            logits = infer_onnx(args.onnx_path, input_tensor)
        else:
            logits = infer_torch(model, input_tensor)

    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    pred = int(np.argmax(probs, axis=1)[0])
    score = float(np.max(probs, axis=1)[0])

    print(f"Pred: {pred}, Score: {score:.6f}")


if __name__ == '__main__':
    main()
"""
conda activate mmdeploy310
ONNX + ONNXRuntime:
  python /home/xdu/智能座舱项目/DMS_OMS/dms-v1/modules/mobilenetv3/example/mobilenetv3_onnx_export_infer.py\
    --ckpt /home/xdu/智能座舱项目/DMS_OMS/dms-v1/models/mobilenetv3/best_mobilenetv3_small_model_0311_mix_RandomErasing-acc99.7.pth \
    --num_classes 3 \
    --img_h 128 --img_w 96 \
    --onnx_path mobilenetv3_small_model_0311_mix_RandomErasing-acc99.7.onnx \
    --image /home/xdu/智能座舱项目/Train/MobileNetV3/results/mobilenetv3_large_modelv4/pred_000000_upper_body_1.png \
    --backend onnxruntime

Export RKNN + infer on board:
  python /home/xdu/智能座舱项目/DMS_OMS/dms-v1/modules/mobilenetv3/example/mobilenetv3_onnx_export_infer.py \
    --ckpt /home/xdu/智能座舱项目/DMS_OMS/dms-v1/models/mobilenetv3/belt/best_mobilenetv3_large_model_exclude_belt2_leftheyellow.pth \
    --num_classes 3 \
    --img_h 128 --img_w 96 \
    --onnx_path mobilenetv3_large_model_exclude_belt2_leftheyellow.onnx \
    --export_rknn --rknn_path mobilenetv3_large_model_exclude_belt2_leftheyellow.rknn \
    --target rk3576 \
    --image /home/xdu/智能座舱项目/Train/MobileNetV3/data/mini_data/train/belt/000168_upper_body_3.png \
    --backend rknn

Export RKNN INT8 (needs calib list) + infer with uint8 input:
  python mobilenetv3_onnx_export_infer.py \
    --ckpt models/mobilenetv3/best_mobilenetv3_small_model.pth \
    --num_classes 3 \
    --img_h 128 --img_w 96 \
    --onnx_path mobilenetv3_small.onnx \
    --export_rknn --quant --dataset calib.txt --rknn_path mobilenetv3_small_int8.rknn \
    --target rk3576 --rknn_int8_input \
    --image /home/xdu/智能座舱项目/Train/MobileNetV3/data/mini_data/train/belt/000168_upper_body_3.png \
    --backend rknn

RKNN PC simulator (no board):
  python mobilenetv3_onnx_export_infer.py \
    --ckpt models/mobilenetv3/best_mobilenetv3_small_model.pth \
    --num_classes 3 \
    --img_h 128 --img_w 96 \
    --onnx_path mobilenetv3_small.onnx \
    --export_rknn --rknn_pc_sim --target rk3576 \
    --image /home/xdu/智能座舱项目/Train/MobileNetV3/data/mini_data/train/belt/000168_upper_body_3.png \
    --backend rknn
"""
