"""
Convert FastestDet ONNX model to RKNN.

Requirements:
- rknn-toolkit2 installed in current Python environment.
- A quantization image list (dataset.txt) with absolute paths, one image per line.

Usage:
    python convert_fastestdet.py \
        --onnx cocoFastestDet_plus.onnx \
        --rknn cocoFastestDet_plus.rknn \
        --dataset ../rknn-toolkit2/examples/onnx/yolov5/dataset.txt \
        --img-size 480 480 \
        --target rk3576
"""
import argparse
from rknn.api import RKNN


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', default='cocoFastestDet_plus.onnx',
                    help='Path to FastestDet ONNX model')
    ap.add_argument('--rknn', default='cocoFastestDet_plus.rknn',
                    help='Output RKNN file')
    ap.add_argument('--dataset', default='./dataset.txt',
                    help='Dataset list for quantization (one image path per line)')
    ap.add_argument('--img-size', type=int, nargs=2, default=[480, 480],
                    help='Model input size: width height')
    ap.add_argument('--quant', action='store_true', help='Enable INT8 quantization')
    ap.add_argument('--target', nargs='+', default=['rk3576'],
                    help='Target platforms, e.g., rk3576 rk3588 rv1126')
    return ap.parse_args()


def main():
    args = parse_args()
    w, h = args.img_size

    rknn = RKNN()
    print('Config...')
    # FastestDet预处理：resize + /255 + CHW；这里用均值0，标准差255实现/255
    target_pf = args.target[0] if len(args.target) == 1 else args.target
    rknn.config(
        target_platform=target_pf,
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        output_optimize=True,
        quantized_dtype='asymmetric_quantized-8' if args.quant else None,
    )

    print('Load ONNX...')
    ret = rknn.load_onnx(
        model=args.onnx)
    if ret != 0:
        raise RuntimeError(f'load_onnx failed: {ret}')

    print('Build RKNN...')
    ret = rknn.build(do_quantization=args.quant, dataset=args.dataset if args.quant else None)
    if ret != 0:
        raise RuntimeError(f'build failed: {ret}')

    print('Export...')
    ret = rknn.export_rknn(args.rknn)
    if ret != 0:
        raise RuntimeError(f'export failed: {ret}')

    print(f'Done. RKNN saved to {args.rknn}')

    rknn.release()


if __name__ == '__main__':
    main()
