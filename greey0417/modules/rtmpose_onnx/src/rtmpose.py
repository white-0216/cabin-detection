# infer_rtmpose_rknn.py
import argparse
import cv2
import numpy as np
from rknn.api import RKNN

INPUT_W, INPUT_H = 192, 256       # (w, h)
SIMCC_SPLIT = 2.0                 # 与 pipeline.json 保持一致
PADDING = 1.25                    # TopDownGetBboxCenterScale 的 padding

def get_affine_transform(center, scale, output_size):
    src_w, src_h = scale
    dst_w, dst_h = output_size
    src_dir = np.array([0, -0.5 * src_h], dtype=np.float32)
    dst_dir = np.array([0, -0.5 * dst_h], dtype=np.float32)

    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0] = center
    src[1] = center + src_dir
    src[2] = center + np.array([-src_dir[1], src_dir[0]])
    dst[0] = [dst_w * 0.5, dst_h * 0.5]
    dst[1] = dst[0] + dst_dir
    dst[2] = dst[0] + np.array([-dst_dir[1], dst_dir[0]])
    return cv2.getAffineTransform(src, dst)

def affine_transform(pt, trans):
    inv_trans = cv2.invertAffineTransform(trans)
    new_pt = np.dot(inv_trans, np.array([pt[0], pt[1], 1.0]))
    return new_pt[0], new_pt[1]

def simcc_decode(simcc):
    # 处理两种常见输出：[(B,K,Wx), (B,K,Wy)] 或单输出 (B,K,Wx+Wy)
    if isinstance(simcc, (list, tuple)) and len(simcc) == 2:
        simcc_x, simcc_y = simcc
    else:
        simcc_x = simcc[..., :int(INPUT_W * SIMCC_SPLIT)]
        simcc_y = simcc[..., int(INPUT_W * SIMCC_SPLIT):]

    # 取 argmax 得到坐标与置信度
    idx_x = simcc_x.argmax(-1)
    idx_y = simcc_y.argmax(-1)
    score_x = simcc_x.max(-1)
    score_y = simcc_y.max(-1)
    coords = np.stack([idx_x / SIMCC_SPLIT, idx_y / SIMCC_SPLIT], axis=-1)
    scores = np.minimum(score_x, score_y)
    return coords, scores

def preprocess(img_bgr):
    h, w = img_bgr.shape[:2]
    center = np.array([w * 0.5, h * 0.5], dtype=np.float32)
    scale = np.array([w, h], dtype=np.float32) * PADDING
    trans = get_affine_transform(center, scale, (INPUT_W, INPUT_H))
    crop = cv2.warpAffine(img_bgr, trans, (INPUT_W, INPUT_H), flags=cv2.INTER_LINEAR)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)          # to_rgb=True
    crop = crop.astype(np.uint8)                          # mean=0, std=1, to_float=False
    return crop[np.newaxis, ...], trans                   # NHWC

def run(model_path, image_path, target):
    img = cv2.imread(image_path)
    assert img is not None, f"无法读取图片 {image_path}"
    inp, trans = preprocess(img)

    rknn = RKNN()
    assert rknn.load_rknn(model_path) == 0, "加载 rknn 失败"
    assert rknn.init_runtime(target=target) == 0, f"init_runtime 失败，检查 adb 与板卡 ({target})"
    outputs = rknn.inference(inputs=[inp])
    rknn.release()

    coords, scores = simcc_decode(outputs if len(outputs) != 1 else outputs[0])
    coords = coords[0]      # batch=1
    scores = scores[0]

    # 反变换回原图坐标
    keypoints = []
    for (x, y), s in zip(coords, scores):
        ox, oy = affine_transform((x, y), trans)
        keypoints.append((float(ox), float(oy), float(s)))
    return keypoints

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rtmpose-ort/rtmpose-rknn/end2end.rknn")
    ap.add_argument("--image", default="demo/resources/human-pose.jpg")
    ap.add_argument("--target", default="rk3576", help="板卡型号，如 rk3576/rk3588/rk3566；PC 模拟可尝试留空")
    args = ap.parse_args()

    kpts = run(args.model, args.image, args.target)
    for i, (x, y, s) in enumerate(kpts):
        print(f"joint {i:02d}: ({x:.1f}, {y:.1f}) score={s:.3f}")
