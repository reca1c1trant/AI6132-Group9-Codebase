import os
import cv2
import librosa
import numpy as np
import torch
import torch.nn.functional as F

from Syncnet import SyncNet



config = {
    "video_path": "./data/InsTaG/May_ave/May_aud.mp4",   # 要评估的视频
    "syncnet_ckpt": "./syncnet_256mouth.pth",

    "image_size": 256,           #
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



def evaluate_video_sync(cfg):
    video_path = cfg["video_path"]
    ckpt_path = cfg["syncnet_ckpt"]

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"SyncNet ckpt not found: {ckpt_path}")

    print(f"[INFO] Loading video frames from: {video_path}")
    frames = load_video_frames(video_path, image_size=cfg["image_size"])
    print(f"[INFO] Total frames: {len(frames)}")

    print(f"[INFO] Loading audio mel from video: {video_path}")
    mel = load_audio_mel_from_video(
        video_path,
        sr=cfg["audio_sr"],
        n_mels=cfg["n_mels"],
    )
    print(f"[INFO] Mel shape: {mel.shape}  # [n_mels, T]")

    print("[INFO] Building AV clips...")
    img_clips, mel_clips = make_av_clips(
        frames,
        mel,
        clip_frames=cfg["clip_frames"],
        mel_win=cfg["mel_win"],
        frame_stride=cfg["frame_stride"],
        max_total_clips=cfg["max_total_clips"],
    )
    print(f"[INFO] AV clips: img_clips={img_clips.shape}, mel_clips={mel_clips.shape}")

    print("[INFO] Loading SyncNet model...")
    sync_model = load_syncnet(ckpt_path, device=cfg["device"])

    print("[INFO] Computing Sync-C & Sync-E...")
    sync_c, sync_e = compute_sync_c_e(
        sync_model,
        img_clips,
        mel_clips,
        device=cfg["device"],
        max_steps=cfg["max_steps_for_sync_e"],
        search_window=cfg["search_window"],
    )

    print("\n========== Sync Results ==========")
    print(f"Sync-C: {sync_c:.6f}")
    print(f"Sync-E: {sync_e:.6f}")
    print("=================================\n")

    return sync_c, sync_e


if __name__ == "__main__":
    evaluate_video_sync(config)
