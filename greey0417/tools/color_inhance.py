import cv2
import numpy as np

def shading_correction(ir_img, blur_ksize=41):
    """
    非均匀性校正（Shading Correction）
    ir_img: uint8 / uint16 单通道红外图
    """
    img = ir_img.astype(np.float32)

    # 估计低频照明（背景亮度）
    background = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)

    # 防止除零
    background[background < 1.0] = 1.0

    # 校正
    corrected = img / background

    # 拉回到原始动态范围
    corrected = corrected / np.mean(corrected) * np.mean(img)

    return corrected.astype(np.float32)

def percentile_normalization(img, low=2, high=98):
    """
    百分位灰度归一化
    """
    lo = np.percentile(img, low)
    hi = np.percentile(img, high)

    img_clipped = np.clip(img, lo, hi)
    img_norm = (img_clipped - lo) / (hi - lo + 1e-6)

    img_norm = (img_norm * 255).astype(np.uint8)
    return img_norm

def clahe_enhance(img, clip_limit=2.0, tile_grid_size=(4, 4)):
    """
    CLAHE 对比度增强
    """
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )
    return clahe.apply(img)
def denoise_median(img, ksize=3):
    return cv2.medianBlur(img, ksize)

def ir_preprocess_pipeline(ir_raw):
    """
    红外座舱图像预处理 Pipeline（1-4）
    """

    # 1. 非均匀性校正
    # img = shading_correction(ir_raw)

    # 2. 灰度归一化
    img = percentile_normalization(ir_raw)

    # 3. CLAHE 对比度增强
    img = clahe_enhance(img)

    # 4. 轻度去噪（任选）
    img = denoise_median(img, ksize=3)
    # img = denoise_bilateral(img)

    return img
if __name__ == "__main__":
    import os
    import matplotlib.pyplot as plt

    ir_image_path = "MobileNetV3/ir/5分位/ir/000194.png"
    ir_img = cv2.imread(str(ir_image_path), cv2.IMREAD_UNCHANGED) #cv2.imread(ir_image_path, cv2.IMREAD_GRAYSCALE)

    enhanced_img = ir_preprocess_pipeline(ir_img)

    # 显示结果
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original IR Image")
    plt.imshow(ir_img, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("Enhanced IR Image")
    plt.imshow(enhanced_img, cmap='gray')
    plt.axis('off')

    plt.show()