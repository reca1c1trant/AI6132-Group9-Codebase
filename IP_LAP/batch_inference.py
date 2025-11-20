import os
import glob
import subprocess
import shutil

# ================= 配置区域 =================
INPUT_VIDEO_DIR = './input_video'  # 视频文件夹
INPUT_AUDIO_DIR = './input_audio'  # 音频文件夹 (确保这里面已经是 wav 格式)
OUTPUT_DIR = './output_video'      # 最终结果保存路径
SCRIPT_NAME = 'inference_single.py' # 原推理脚本文件名
# ===========================================

def main():
    # 1. 创建最终输出目录
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # 2. 获取文件列表
    video_files = glob.glob(os.path.join(INPUT_VIDEO_DIR, '*.mp4'))
    audio_files = glob.glob(os.path.join(INPUT_AUDIO_DIR, '*.wav'))

    # 排序一下，保证运行顺序固定
    video_files.sort()
    audio_files.sort()

    print(f"检测到 {len(video_files)} 个视频文件")
    print(f"检测到 {len(audio_files)} 个音频文件")
    print(f"预计生成数量: {len(video_files)} * {len(audio_files) - 1} = {len(video_files) * (len(audio_files) - 1)} 个视频 (排除了同源组合)")
    print("-" * 50)

    # 3. 双重循环
    for video_path in video_files:
        for audio_path in audio_files:
            
            # 获取文件名（不带路径和后缀）
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            audio_name = os.path.splitext(os.path.basename(audio_path))[0]

            # === 核心逻辑修改：排除同源组合 ===
            if video_name == audio_name:
                print(f"[跳过] 排除同源组合: 视频[{video_name}] + 音频[{audio_name}]")
                continue
            # =================================

            # 定义最终输出文件名: Video_Audio.mp4
            final_filename = f"{video_name}_{audio_name}.mp4"
            final_output_path = os.path.join(OUTPUT_DIR, final_filename)

            # 防止重复运行
            if os.path.exists(final_output_path):
                print(f"[已存在] 跳过生成: {final_filename}")
                continue

            print(f"正在处理: 视频[{video_name}] + 音频[{audio_name}] ...")

            # 创建临时输出目录 (防止 inference_single.py 文件名冲突)
            temp_output_dir = os.path.join(OUTPUT_DIR, f"temp_{video_name}_{audio_name}")
            if not os.path.exists(temp_output_dir):
                os.makedirs(temp_output_dir)

            # 构造命令
            cmd = [
                'python', SCRIPT_NAME,
                '--input', video_path,
                '--audio', audio_path,
                '--output_dir', temp_output_dir
            ]

            try:
                # 运行推理
                subprocess.run(cmd, check=True)

                # 移动并重命名结果
                generated_files = glob.glob(os.path.join(temp_output_dir, '*.mp4'))
                
                if generated_files:
                    src_file = generated_files[0]
                    shutil.move(src_file, final_output_path)
                    print(f"[成功] 生成: {final_output_path}")
                else:
                    print(f"[错误] 未找到生成结果: {video_name} + {audio_name}")

            except subprocess.CalledProcessError as e:
                print(f"[失败] 脚本报错: {e}")
            except Exception as e:
                print(f"[异常] 未知错误: {e}")

            finally:
                # 清理临时文件
                if os.path.exists(temp_output_dir):
                    shutil.rmtree(temp_output_dir)
                # 清理 inference_single.py 产生的垃圾目录
                temp_garbage = f"tempfile_of_temp_{video_name}_{audio_name}"
                if os.path.exists(temp_garbage):
                    shutil.rmtree(temp_garbage)

    print("-" * 50)
    print("所有交叉生成任务完成。")

if __name__ == "__main__":
    main()