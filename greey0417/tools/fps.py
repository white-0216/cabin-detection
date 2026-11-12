import ffmpeg
import os

def change_video_framerate_accelerate(input_file: str, output_file: str, 
                                       target_framerate: int = 30) -> None:
    """
    加速视频播放（不插帧、不复制，仅使用原始帧）
    
    参数:
        input_file: 输入视频文件路径
        output_file: 输出视频文件路径
        target_framerate: 目标帧率
    """
    try:
        if not os.path.exists(input_file):
            raise FileNotFoundError(f"输入文件不存在：{input_file}")
        
        # 先获取原视频帧率
        probe = ffmpeg.probe(input_file)
        video_stream = next(s for s in probe['streams'] if s['codec_type'] == 'video')
        original_framerate = eval(video_stream['r_frame_rate'])
        
        # 计算加速倍数
        speed_factor = target_framerate / original_framerate
        
        print(f"原帧率：{original_framerate}fps")
        print(f"目标帧率：{target_framerate}fps")
        print(f"加速倍数：{speed_factor}x")
        
        # 使用 setpts 滤镜加速（不插帧）
        (
            ffmpeg
            .input(input_file)
            .filter('setpts', f'PTS/{speed_factor}')  # 加速播放
            .output(
                output_file,
                r=target_framerate,      # 设置输出帧率
                **{'video_bitrate': '5000k'},
                **{'audio_bitrate': '192k'}
            )
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
        
        print(f"✓ 视频已加速 {speed_factor}倍")
        print(f"✓ 输出帧率：{target_framerate}fps")
        print(f"✓ 输出文件：{output_file}")
        
    except ffmpeg.Error as e:
        print(f"✗ FFmpeg 错误：{e.stderr.decode('utf8')}")
    except Exception as e:
        print(f"✗ 错误：{str(e)}")


if __name__ == "__main__":
    input_path = "/home/xdu/演示资料/单目深度估计/output/RecordFile/new/POSE_0307.mp4"
    output_path = "/home/xdu/演示资料/单目深度估计/output/RecordFile/new/POSE_0307_15fps_accel.mp4"
    fps = 45
    
    change_video_framerate_accelerate(input_path, output_path, fps)