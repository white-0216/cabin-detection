import os
import cv2
import numpy as np
from pathlib import Path

def images_to_video(image_dir, output_video, fps=30, img_size=None):
    """
    将目录下的图片按文件名排序后转换为视频
    
    参数:
        image_dir: 图片目录路径
        output_video: 输出视频文件路径
        fps: 视频帧率，默认 30
        img_size: 输出视频分辨率 (宽，高)，默认使用第一张图片的尺寸
    """
    # 获取图片文件列表
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = [
        f for f in os.listdir(image_dir) 
        if Path(f).suffix.lower() in image_extensions
    ]
    
    # 按文件名排序
    image_files.sort()
    
    if not image_files:
        print("未找到图片文件")
        return
    
    # 读取第一张图片获取尺寸
    first_img_path = os.path.join(image_dir, image_files[0])
    first_img = cv2.imread(first_img_path)
    
    if first_img is None:
        print(f"无法读取图片：{first_img_path}")
        return
    
    # 设置视频尺寸
    if img_size is None:
        height, width = first_img.shape[:2]
    else:
        width, height = img_size
    
    # 创建视频写入对象
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    # 逐帧写入图片
    for i, img_name in enumerate(image_files):
        img_path = os.path.join(image_dir, img_name)
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"跳过无法读取的图片：{img_name}")
            continue
        
        # 调整图片尺寸
        if img_size is not None:
            img = cv2.resize(img, (width, height))
        
        video_writer.write(img)
        print(f"处理进度：{i + 1}/{len(image_files)}")
    
    video_writer.release()
    print(f"视频已保存至：{output_video}")


if __name__ == "__main__":
    # 使用示例
    images_to_video(
        image_dir="/home/xdu/演示资料/单目深度估计/Lite-Mono/extracted_batch/0205夜晚/depth",           # 图片目录
        output_video="./0205夜晚_depth.mp4",    # 输出视频
        fps=5,                         # 帧率
        img_size=None                   # 分辨率 (None 表示使用原图尺寸)
    )