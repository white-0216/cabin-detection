#!/usr/bin/env python3
import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image
from rknn.api import RKNN


def parse_args():
    ap = argparse.ArgumentParser(description="Long-run stress test for generic RKNN/ONNX models on IR input.")
    ap.add_argument("--model", help="RKNN model path.")
    ap.add_argument("--onnx", help="ONNX model path for PC sim build.")
    ap.add_argument("--pc-sim", action="store_true", help="Build and run from ONNX on host.")
    ap.add_argument("--target", default="rk3588", help="RKNN target platform.")
    ap.add_argument("--ir", help="Single IR image path.")
    ap.add_argument("--ir-dir", help="IR image directory.")
    ap.add_argument("--input-size", type=int, nargs=2, default=[384, 384], metavar=("H", "W"))
    ap.add_argument("--repeat", type=int, default=1,
                    help="Repeat count. For --ir it is inference iterations, for --ir-dir it is pass count.")
    ap.add_argument("--warmup", type=int, default=10, help="Warmup iterations before timing.")
    ap.add_argument("--max-frames", type=int, default=-1, help="Max frames to process per pass.")
    ap.add_argument("--int8-input", action="store_true", help="Feed uint8 instead of float32.")
    ap.add_argument("--stop-on-fail", action="store_true", help="Stop at first inference failure.")
    ap.add_argument("--sleep-ms", type=int, default=0, help="Sleep between timed iterations.")
    return ap.parse_args()


def collect_ir_files(ir_dir: Path):
    files = []
    for path in sorted(ir_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            files.append(path)
    return files


def preprocess_ir(ir_path: Path, size_hw, int8_input: bool):
    ir_np = np.array(Image.open(ir_path)).astype(np.float32)
    lo, hi = np.percentile(ir_np, [2, 98])
    if hi > lo:
        ir_np = (ir_np - lo) / (hi - lo)
    else:
        ir_np = ir_np - lo
    ir_np = np.clip(ir_np, 0.0, 1.0)

    ir_resized_u8 = np.array(
        Image.fromarray((ir_np * 255).astype(np.uint8)).resize(
            (size_hw[1], size_hw[0]), resample=Image.BILINEAR
        )
    ).astype(np.uint8)

    if int8_input:
        return np.repeat(ir_resized_u8[None, :, :], 3, axis=0).astype(np.uint8)

    ir_resized = ir_resized_u8.astype(np.float32) / 255.0
    return np.repeat(ir_resized[None, :, :], 3, axis=0).astype(np.float32)


def build_rknn(args):
    rknn = RKNN()
    if args.pc_sim:
        if not args.onnx:
            raise ValueError("--onnx is required with --pc-sim")
        rknn.config(target_platform=args.target, output_optimize=False)
        assert rknn.load_onnx(args.onnx) == 0
        assert rknn.build(do_quantization=False) == 0
        assert rknn.init_runtime() == 0
    else:
        if not args.model:
            raise ValueError("--model is required without --pc-sim")
        assert rknn.load_rknn(args.model) == 0
        init_ret = rknn.init_runtime(target=args.target)
        if init_ret != 0:
            rknn.release()
            raise RuntimeError("init_runtime failed")
    return rknn


def run_inference(rknn, inp):
    return rknn.inference(inputs=[inp[np.newaxis, ...]], data_format="nchw")


def main():
    args = parse_args()
    if bool(args.ir) == bool(args.ir_dir):
        raise ValueError("exactly one of --ir or --ir-dir is required")

    h, w = args.input_size
    rknn = build_rknn(args)

    try:
        first_shapes_printed = False
        total_ok = 0
        total_fail = 0

        if args.ir:
            ir_path = Path(args.ir)
            inp = preprocess_ir(ir_path, (h, w), args.int8_input)

            for i in range(args.warmup):
                run_inference(rknn, inp)
            print(f"[warmup] done={args.warmup}")

            for i in range(args.repeat):
                t0 = time.perf_counter()
                try:
                    outputs = run_inference(rknn, inp)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if not first_shapes_printed:
                        print("[outputs] count=", len(outputs))
                        for idx, out in enumerate(outputs):
                            print(f"[outputs] {idx}: shape={np.array(out).shape} dtype={np.array(out).dtype}")
                        first_shapes_printed = True
                    print(f"[iter {i:06d}] run = {dt_ms:.3f} ms")
                    total_ok += 1
                except Exception as exc:
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    print(f"[iter {i:06d}] FAIL after {dt_ms:.3f} ms: {exc}")
                    total_fail += 1
                    if args.stop_on_fail:
                        break
                if args.sleep_ms > 0:
                    time.sleep(args.sleep_ms / 1000.0)
        else:
            ir_files = collect_ir_files(Path(args.ir_dir))
            if not ir_files:
                raise FileNotFoundError(f"no images found under {args.ir_dir}")
            print(f"[ir-dir] frames={len(ir_files)}")

            warmup_file = ir_files[0]
            warmup_inp = preprocess_ir(warmup_file, (h, w), args.int8_input)
            for i in range(args.warmup):
                run_inference(rknn, warmup_inp)
            print(f"[warmup] done={args.warmup} file={warmup_file.name}")

            for rep in range(args.repeat):
                processed = 0
                for ir_path in ir_files:
                    if args.max_frames > 0 and processed >= args.max_frames:
                        break
                    inp = preprocess_ir(ir_path, (h, w), args.int8_input)
                    tag = f"pass{rep:03d}:{ir_path.stem}"
                    t0 = time.perf_counter()
                    try:
                        outputs = run_inference(rknn, inp)
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        if not first_shapes_printed:
                            print("[outputs] count=", len(outputs))
                            for idx, out in enumerate(outputs):
                                print(f"[outputs] {idx}: shape={np.array(out).shape} dtype={np.array(out).dtype}")
                            first_shapes_printed = True
                        print(f"[{tag}] run = {dt_ms:.3f} ms")
                        total_ok += 1
                    except Exception as exc:
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        print(f"[{tag}] FAIL after {dt_ms:.3f} ms: {exc}")
                        total_fail += 1
                        if args.stop_on_fail:
                            print(f"[summary] ok={total_ok} fail={total_fail}")
                            return
                    processed += 1
                    if args.sleep_ms > 0:
                        time.sleep(args.sleep_ms / 1000.0)

        print(f"[summary] ok={total_ok} fail={total_fail}")
    finally:
        rknn.release()


if __name__ == "__main__":
    main()
