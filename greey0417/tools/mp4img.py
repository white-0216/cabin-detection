import cv2
import os
from pathlib import Path

def extract_frames_from_video(video_path: str, output_dir: str, 
                               frame_interval: int = 1, 
                               start_frame: int = 0,
                               end_frame: int = -1) -> int:
    """
    从视频中提取帧并保存到指定目录
    
    参数:
        video_path: 输入视频文件路径
        output_dir: 输出目录路径
        frame_interval: 帧间隔（1=每帧都保存，2=每隔 1 帧保存）
        start_frame: 起始帧索引
        end_frame: 结束帧索引（-1=到视频末尾）
    
    返回:
        成功保存的帧数
    """
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"✗ 无法打开视频：{video_path}")
        return 0
    
    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"✓ 视频信息：{width}x{height}, {fps}fps, 总帧数={total_frames}")
    
    # 设置结束帧
    if end_frame < 0 or end_frame > total_frames:
        end_frame = total_frames
    
    # 提取帧
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count < start_frame:
            frame_count += 1
            continue
        
        if frame_count >= end_frame:
            break
        
        # 按间隔保存
        if (frame_count - start_frame) % frame_interval == 0:
            output_path = os.path.join(output_dir, f"frame_{frame_count:06d}.jpg")
            cv2.imwrite(output_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved_count += 1
        
        frame_count += 1
        
        # 进度显示
        if frame_count % 100 == 0:
            print(f"  处理中：{frame_count}/{end_frame} 帧...")
    
    cap.release()
    print(f"✓ 完成：保存 {saved_count} 帧到 {output_dir}")
    return saved_count


if __name__ == "__main__":
    # 使用示例
    video_path = "/home/kickpi/dms-final-camera-0330v2/0407v3.mp4"
    output_dir = "/home/kickpi/dms-final-camera-0330v2/rgb_frames2"
    
    extract_frames_from_video(
        video_path=video_path,
        output_dir=output_dir,
        frame_interval=6,      # 每帧都保存
        start_frame=0,         # 从第 0 帧开始
        end_frame=-1           # 到视频末尾
    )