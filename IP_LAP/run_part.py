import os
import glob
import subprocess
import shutil
import argparse
import sys

# ================= 配置区域 =================
INPUT_VIDEO_DIR = './input_video'  
INPUT_AUDIO_DIR = './input_audio'  
OUTPUT_DIR = './output_video'      
SCRIPT_NAME = 'inference_single.py' 
# ===========================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=int, required=True, help='处理第几个视频 (从0开始)')
    parser.add_argument('--gpu', type=str, required=True, help='指定使用的 GPU ID (例如 0, 1, 2...)')
    args = parser.parse_args()

    # 1. 设置 CUDA 环境变量 (这会让 pytorch 只看得到这一张卡)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"=== 正在启动任务: 视频索引 [{args.index}] | 使用 GPU [{args.gpu}] ===")

    # 2. 准备目录和文件列表
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    video_files = sorted(glob.glob(os.path.join(INPUT_VIDEO_DIR, '*.mp4')))
    audio_files = sorted(glob.glob(os.path.join(INPUT_AUDIO_DIR, '*.wav')))

    if args.index >= len(video_files):
        print(f"[错误] 索引 {args.index} 超出范围，只有 {len(video_files)} 个视频。")
        return

    # 3. 锁定当前任务要处理的那一个视频
    target_video_path = video_files[args.index]
    video_name = os.path.splitext(os.path.basename(target_video_path))[0]
    
    print(f"当前任务目标视频: {video_name} ({target_video_path})")
    print(f"待处理音频数量: {len(audio_files)} (将跳过同名音频)")

    # 4. 遍历所有音频进行推理
    for audio_path in audio_files:
        audio_name = os.path.splitext(os.path.basename(audio_path))[0]

        # 排除同源组合
        if video_name != audio_name:
            print(f"  [跳过] 同源组合: {video_name} + {audio_name}")
            continue

        final_filename = f"{video_name}_{audio_name}.mp4"
        final_output_path = os.path.join(OUTPUT_DIR, final_filename)

        if os.path.exists(final_output_path):
            print(f"  [跳过] 已存在: {final_filename}")
            continue

        print(f"  >> 正在处理: {video_name} + {audio_name} ...")

        # 临时目录 (关键：确保多进程运行时不冲突)
        temp_output_dir = os.path.join(OUTPUT_DIR, f"temp_worker_{args.index}_{audio_name}")
        if not os.path.exists(temp_output_dir):
            os.makedirs(temp_output_dir)

        cmd = [
            'python', SCRIPT_NAME,
            '--input', target_video_path,
            '--audio', audio_path,
            '--output_dir', temp_output_dir
        ]

        try:
            # 调用推理脚本
            subprocess.run(cmd, check=True)

            # 移动结果
            generated_files = glob.glob(os.path.join(temp_output_dir, '*.mp4'))
            if generated_files:
                shutil.move(generated_files[0], final_output_path)
                print(f"  [成功] 生成: {final_filename}")
            else:
                print(f"  [失败] 未生成视频: {video_name} + {audio_name}")

        except subprocess.CalledProcessError:
            print(f"  [报错] 推理脚本运行失败")
        except Exception as e:
            print(f"  [异常] {e}")
        finally:
            # 清理临时文件
            if os.path.exists(temp_output_dir):
                shutil.rmtree(temp_output_dir)
            temp_garbage = f"tempfile_of_temp_worker_{args.index}_{audio_name}"
            if os.path.exists(temp_garbage):
                shutil.rmtree(temp_garbage)

    print(f"=== 任务完成: 视频 {video_name} ===")

if __name__ == "__main__":
    main()

"""
cd code/AI6132/Project/IP_LAP/
conda activate ip
"""    