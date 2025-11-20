import os
import csv
import json
import cv2
import librosa
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from datetime import datetime

from Syncnet import SyncNet


config = {
    "video_folder": "../test_video/",              # 视频文件夹路径
    "syncnet_ckpt": "./syncnet_256mouth.pth",
    "output_json": "./May_results.json",            # JSON 输出路径
    "output_csv": "./May_results.csv",              # CSV 输出路径

    "image_size": 256,
    "clip_frames": 5,
    "audio_sr": 16000,
    "n_mels": 29,
    "mel_win": 16,
    "frame_stride": 3,
    "max_total_clips": 400,
    "device": "cuda",           # 或 "cpu"
    "max_steps_for_sync_e": 80,
    "search_window": 25,
}


def load_video_frames(video_path, image_size=96):
    cap = cv2.VideoCapture(video_path)
    frames = []
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (image_size, image_size))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    if len(frames) == 0:
        raise RuntimeError(f"No frames found in video: {video_path}")

    return frames  # list of [H, W, 3]


def load_audio_mel_from_video(video_path, sr=16000, n_mels=29):
    audio, _ = librosa.load(video_path, sr=sr)
    if len(audio) == 0:
        raise RuntimeError(f"No audio found in video: {video_path}")

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=1024,
        hop_length=160,   # 10ms
        win_length=400,
        n_mels=n_mels
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db


def make_av_clips(
    frames,
    mel,
    clip_frames=5,
    mel_win=16,
    frame_stride=3,
    max_total_clips=400,
):
    num_frames = len(frames)
    H, W, _ = frames[0].shape
    mel_bins, mel_T = mel.shape

    img_clips = []
    mel_clips = []

    for start_f in range(0, num_frames - clip_frames + 1, frame_stride):
        end_f = start_f + clip_frames
        clip = np.stack(frames[start_f:end_f], axis=0)  # [5, H, W, 3]
        clip = clip.transpose(0, 3, 1, 2)              # [5, 3, H, W]
        clip = clip.reshape(clip_frames * 3, H, W)     # [15, H, W]

        center_f = start_f + clip_frames // 2
        mel_center = int(center_f * mel_T / num_frames)

        mel_start = mel_center - mel_win // 2
        mel_end = mel_start + mel_win

        if mel_start < 0 or mel_end > mel_T:
            continue

        mel_clip = mel[:, mel_start:mel_end]  # [n_mels, mel_win]

        img_clips.append(clip)
        mel_clips.append(mel_clip)

    if not img_clips:
        raise RuntimeError("No valid AV clips generated. Try adjusting frame_stride or mel_win.")

    # 如果 clip 太多，均匀下采样到 max_total_clips
    total = len(img_clips)
    if total > max_total_clips:
        idx = np.linspace(0, total - 1, max_total_clips).astype(int)
        img_clips = [img_clips[i] for i in idx]
        mel_clips = [mel_clips[i] for i in idx]

    img_clips = np.stack(img_clips).astype("float32") / 255.0  # [N, 15, H, W]
    mel_clips = np.stack(mel_clips).astype("float32")          # [N, 29, mel_win]

    img_clips = torch.from_numpy(img_clips)
    mel_clips = torch.from_numpy(mel_clips)

    return img_clips, mel_clips  # [N, 15, H, W], [N, 29, mel_win]


def load_syncnet(pretrain_path, device="cuda"):
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = SyncNet(in_channel_image=15, in_channel_audio=29, out_dim=128)
    ckpt = torch.load(pretrain_path, map_location=dev)

    # 尽量兼容几种常见 ckpt 结构
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
        if "net" in sd:
            sd = sd["net"]
    else:
        sd = ckpt

    model.load_state_dict(sd)
    model.to(dev)
    model.eval()
    print(f"[SyncNet] Loaded from {pretrain_path}")
    return model


@torch.no_grad()
def compute_clip_scores(sync_model, img_clips, aud_clips, device="cuda"):
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    sync_model = sync_model.to(dev)
    img_clips = img_clips.to(dev)
    aud_clips = aud_clips.to(dev)

    out = sync_model(img_clips, aud_clips)  # [N, 1, h, w]
    scores = out.mean(dim=[1, 2, 3])        # [N]
    return scores


@torch.no_grad()
def compute_sync_c(sync_model, img_clips, aud_clips, device="cuda"):
    scores = compute_clip_scores(sync_model, img_clips, aud_clips, device=device)
    return float(scores.mean().item())


@torch.no_grad()
def compute_sync_e(
    sync_model,
    img_clips,
    aud_clips,
    device="cuda",
    max_steps=None,
    search_window=25,
):
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    sync_model = sync_model.to(dev)
    img_clips = img_clips.to(dev)
    aud_clips = aud_clips.to(dev)

    N = img_clips.size(0)
    if max_steps is not None:
        N_eff = min(N, max_steps)
    else:
        N_eff = N

    errors = []

    for j in range(N_eff):
        audio_j = aud_clips[j].unsqueeze(0)  # [1, 29, T]

        # 只在局部窗口里搜索
        i_start = max(0, j - search_window)
        i_end = min(N, j + search_window + 1)

        video_window = img_clips[i_start:i_end]                      # [M, 15, H, W]
        audio_window = audio_j.repeat(video_window.size(0), 1, 1)    # [M, 29, T]

        out = sync_model(video_window, audio_window)                 # [M, 1, h, w]
        scores = out.mean(dim=[1, 2, 3])                             # [M]

        best_local = int(torch.argmax(scores).item())
        pred_idx = i_start + best_local
        true_idx = j

        errors.append(abs(pred_idx - true_idx))

    if len(errors) == 0:
        return 0.0

    return float(sum(errors) / len(errors))


@torch.no_grad()
def compute_sync_c_e(
    sync_model,
    img_clips,
    aud_clips,
    device="cuda",
    max_steps=None,
    search_window=25,
):
    sync_c = compute_sync_c(sync_model, img_clips, aud_clips, device=device)
    sync_e = compute_sync_e(
        sync_model,
        img_clips,
        aud_clips,
        device=device,
        max_steps=max_steps,
        search_window=search_window,
    )
    return sync_c, sync_e


def evaluate_single_video(video_path, sync_model, cfg):
    """评估单个视频"""
    try:
        print(f"\n[INFO] Processing: {video_path}")
        
        # 加载视频帧
        frames = load_video_frames(video_path, image_size=cfg["image_size"])
        print(f"[INFO] Total frames: {len(frames)}")

        # 加载音频
        mel = load_audio_mel_from_video(
            video_path,
            sr=cfg["audio_sr"],
            n_mels=cfg["n_mels"],
        )
        print(f"[INFO] Mel shape: {mel.shape}")

        # 构建 AV clips
        img_clips, mel_clips = make_av_clips(
            frames,
            mel,
            clip_frames=cfg["clip_frames"],
            mel_win=cfg["mel_win"],
            frame_stride=cfg["frame_stride"],
            max_total_clips=cfg["max_total_clips"],
        )
        print(f"[INFO] AV clips: img_clips={img_clips.shape}, mel_clips={mel_clips.shape}")

        # 计算同步指标
        sync_c, sync_e = compute_sync_c_e(
            sync_model,
            img_clips,
            mel_clips,
            device=cfg["device"],
            max_steps=cfg["max_steps_for_sync_e"],
            search_window=cfg["search_window"],
        )

        print(f"[RESULT] Sync-C: {sync_c:.6f}, Sync-E: {sync_e:.6f}")
        
        return {
            "filename": os.path.basename(video_path),
            "video_path": video_path,
            "sync_c": sync_c,
            "sync_e": sync_e,
            "status": "success",
            "num_frames": len(frames),
            "num_clips": img_clips.shape[0]
        }
        
    except Exception as e:
        print(f"[ERROR] Failed to process {video_path}: {str(e)}")
        return {
            "filename": os.path.basename(video_path),
            "video_path": video_path,
            "sync_c": None,
            "sync_e": None,
            "status": "failed",
            "error": str(e)
        }


def get_video_files(folder_path):
    """获取文件夹中所有视频文件"""
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}
    video_files = []
    
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    
    for file_path in folder.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in video_extensions:
            video_files.append(str(file_path))
    
    return sorted(video_files)


def save_results_json(results, output_path):
    """保存结果到 JSON 文件"""
    output_data = {
        "timestamp": datetime.now().isoformat(),
        "total_videos": len(results),
        "successful": sum(1 for r in results if r["status"] == "success"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
        "results": results
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n[INFO] Results saved to JSON: {output_path}")


def save_results_csv(results, output_path):
    """保存结果到 CSV 文件"""
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['filename', 'sync_c', 'sync_e', 'status', 'num_frames', 'num_clips', 'video_path', 'error']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        writer.writeheader()
        for result in results:
            # 确保所有字段都存在
            row = {k: result.get(k, '') for k in fieldnames}
            writer.writerow(row)
    
    print(f"[INFO] Results saved to CSV: {output_path}")


def batch_evaluate_videos(cfg):
    """批量评估视频同步性"""
    video_folder = cfg["video_folder"]
    ckpt_path = cfg["syncnet_ckpt"]
    
    # 检查文件夹和模型
    if not os.path.isdir(video_folder):
        raise FileNotFoundError(f"Video folder not found: {video_folder}")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"SyncNet ckpt not found: {ckpt_path}")
    
    # 获取所有视频文件
    video_files = get_video_files(video_folder)
    print(f"\n{'='*50}")
    print(f"Found {len(video_files)} video files in {video_folder}")
    print(f"{'='*50}\n")
    
    if len(video_files) == 0:
        print("[WARNING] No video files found!")
        return
    
    # 加载 SyncNet 模型
    print("[INFO] Loading SyncNet model...")
    sync_model = load_syncnet(ckpt_path, device=cfg["device"])
    
    # 批量处理
    results = []
    for i, video_path in enumerate(video_files, 1):
        print(f"\n{'='*50}")
        print(f"Processing [{i}/{len(video_files)}]: {os.path.basename(video_path)}")
        print(f"{'='*50}")
        
        result = evaluate_single_video(video_path, sync_model, cfg)
        results.append(result)
    
    # 保存结果
    print(f"\n{'='*50}")
    print("Saving results...")
    print(f"{'='*50}")
    
    save_results_json(results, cfg["output_json"])
    save_results_csv(results, cfg["output_csv"])
    
    # 打印汇总统计
    print(f"\n{'='*50}")
    print("SUMMARY")
    print(f"{'='*50}")
    print(f"Total videos: {len(results)}")
    print(f"Successful: {sum(1 for r in results if r['status'] == 'success')}")
    print(f"Failed: {sum(1 for r in results if r['status'] == 'failed')}")
    
    successful_results = [r for r in results if r['status'] == 'success']
    if successful_results:
        avg_sync_c = sum(r['sync_c'] for r in successful_results) / len(successful_results)
        avg_sync_e = sum(r['sync_e'] for r in successful_results) / len(successful_results)
        print(f"\nAverage Sync-C: {avg_sync_c:.6f}")
        print(f"Average Sync-E: {avg_sync_e:.6f}")
    
    print(f"{'='*50}\n")
    
    return results


if __name__ == "__main__":
    batch_evaluate_videos(config)