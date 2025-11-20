import cv2
import os
import subprocess
from pathlib import Path
from tqdm import tqdm

# 文件夹路径
input_dir = "test_video"
output_dir = "final_video"
temp_dir = "temp_crop"

# 创建输出文件夹
os.makedirs(output_dir, exist_ok=True)
os.makedirs(temp_dir, exist_ok=True)

# 获取所有视频文件
video_files = [f for f in os.listdir(input_dir) if f.endswith(('.mp4', '.avi', '.mov'))]

print(f"找到 {len(video_files)} 个视频文件")

for video_file in tqdm(video_files, desc="处理视频"):
    input_path = os.path.join(input_dir, video_file)
    temp_video_path = os.path.join(temp_dir, f"temp_{video_file}")
    output_path = os.path.join(output_dir, video_file)
    
    # 读取视频
    cap = cv2.VideoCapture(input_path)
    
    # 获取视频信息
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 裁剪后的宽度（右半部分）
    new_width = width // 2
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_video_path, fourcc, fps, (new_width, height))
    
    # 逐帧处理
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 裁剪右半部分
        cropped_frame = frame[:, width//2:]
        out.write(cropped_frame)
    
    cap.release()
    out.release()
    
    # 使用 ffmpeg 合并音频
    command = f'ffmpeg -y -i {temp_video_path} -i {input_path} -c:v libx264 -c:a aac -map 0:v:0 -map 1:a:0? -shortest {output_path}'
    subprocess.call(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    
    print(f"完成: {video_file}")

print(f"\n所有视频处理完成！输出目录: {output_dir}")