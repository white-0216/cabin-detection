"""
Export ShuffleNetV2 belt classifier to ONNX and RKNN.

Usage (FP32):
    python export_belt_rknn.py \
        --ckpt shufflenet_best.pth \
        --onnx belt_cls.onnx \
        --rknn belt_cls.rknn \
        --input-size 320 240 \
        --target rk3576

INT8 量化（需要校准集列表，一行一张图片绝对路径）:
    python export_belt_rknn.py \
        --ckpt shufflenet_best.pth \
        --onnx belt_cls.onnx \
        --rknn belt_cls_int8.rknn \
        --dataset calib.txt \
        --quant \
        --target rk3576

python export_belt_rknn.py \
  --ckpt shufflenet_8_99.88.pth \
  --onnx belt_cls.onnx \
  --rknn belt_cls.rknn \
  --input-size 320 240 \
  --target rk3576 \
  --dataset calib.txt \
  --quant 
# 如需 INT8：加 --quant --dataset calib.txt

"""
import argparse
from rknn.api import RKNN
import torch
import torch.nn as nn
from torchvision.models import shufflenet_v2_x0_5

def build_model(num_classes=2, ckpt=None, device='cpu'):

    backbone = shufflenet_v2_x0_5(pretrained=False)
    backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
    if ckpt:
        state = torch.load(ckpt, map_location=device)
        backbone.load_state_dict(state)

    class BeltNet(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            x = self.m.conv1(x)
            x = self.m.maxpool(x)
            x = self.m.stage2(x)
            x = self.m.stage3(x)
            x = self.m.stage4(x)
            x = self.m.conv5(x)
            # explicit GAP to 1x1 then flatten to match fc in_features
            x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
            x = torch.flatten(x, 1)
            x = self.m.fc(x)
            return x

    model = BeltNet(backbone).to(device).eval()
    return model


def export_onnx(model, onnx_path, w, h, device='cpu'):
    dummy = torch.randn(1, 3, h, w, device=device)
    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model, dummy, onnx_path,
            input_names=['input'],
            output_names=['logits'],
            opset_version=11,
            do_constant_folding=False,
            dynamic_axes=None)
    print(f'ONNX saved to {onnx_path}')


def convert_rknn(onnx_path, rknn_path, w, h, target, quant, dataset):
    rknn = RKNN()
    # torchvision ToTensor + Normalize
    cfg = dict(
        target_platform=target,
        mean_values=[[0.485 * 255, 0.456 * 255, 0.406 * 255]],
        std_values=[[0.229 * 255, 0.224 * 255, 0.225 * 255]],
        # reorder_channel not supported in 2.3.x
        output_optimize=False,     # reduce aggressive folding
        optimization_level=0,
    )
    if quant:
        cfg['quantized_dtype'] = 'w8a8'
    rknn.config(**cfg)
    ret = rknn.load_onnx(model=onnx_path, input_size_list=[[3, h, w]])
    if ret != 0:
        raise RuntimeError(f'load_onnx failed: {ret}')
    ret = rknn.build(do_quantization=quant, dataset=dataset if quant else None)
    if ret != 0:
        raise RuntimeError(f'build failed: {ret}')
    ret = rknn.export_rknn(rknn_path)
    if ret != 0:
        raise RuntimeError(f'export failed: {ret}')
    print(f'RKNN saved to {rknn_path}')
    rknn.release()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None,
                    help='PyTorch checkpoint (.pth); if omitted, use existing ONNX')
    ap.add_argument('--onnx', default='belt_cls.onnx')
    ap.add_argument('--rknn', default='belt_cls.rknn')
    ap.add_argument('--input-size', type=int, nargs=2, default=[320, 240],
                    metavar=('W', 'H'))
    ap.add_argument('--num-classes', type=int, default=2)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--target', default='rk3576',
                    help='rk3566/rk3568/rk3588/rk3576/rv1126...')
    ap.add_argument('--quant', action='store_true', help='enable INT8 quantization')
    ap.add_argument('--dataset', default=None, help='calibration list file for quant')
    return ap.parse_args()


def main():
    args = parse_args()
    w, h = args.input_size
    if args.ckpt:
        model = build_model(args.num_classes, args.ckpt, args.device)
        export_onnx(model, args.onnx, w, h, args.device)
    else:
        print(f'No ckpt provided, skip ONNX export; using existing {args.onnx}')
    convert_rknn(args.onnx, args.rknn, w, h, args.target, args.quant, args.dataset)


if __name__ == '__main__':
    main()
