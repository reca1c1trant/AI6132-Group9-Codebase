import os
import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import lpips
import face_alignment
import csv
import json
from pathlib import Path

"""
cd /home/msai/song0304/code/AI6132/Project/IP_LAP/Matric
conda activate ip
"""
config = {
    "gt_video": "../input_video/May.mp4",          # 手动指定GT视频路径
    "pred_video": "../final_video/May_Shaheen.mp4",  # 手动指定Pred视频路径
    "output_csv": "./May_Shaheen_results.csv",
    "output_json": "./May_Shaheen_results.json",
    "resize": None,
    "max_frames": 0,
}


def read_video_frames(path, resize=None, max_frames=0):
    """读取视频，返回 [frame0, frame1, ...]，每帧为 RGB uint8"""
    assert os.path.exists(path), f"Video not found: {path}"
    cap = cv2.VideoCapture(path)
    frames = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if resize is not None:
            frame = cv2.resize(frame, resize, interpolation=cv2.INTER_AREA)
        frames.append(frame)
        idx += 1
        if max_frames > 0 and idx >= max_frames:
            break
    cap.release()
    return frames


def compute_psnr_ssim(frames_gt, frames_pred):
    """逐帧计算 PSNR / SSIM，并返回平均值"""
    n = min(len(frames_gt), len(frames_pred))
    psnr_list = []
    ssim_list = []

    for i in range(n):
        gt = frames_gt[i]
        pr = frames_pred[i]

        gt_f = gt.astype(np.float32) / 255.0
        pr_f = pr.astype(np.float32) / 255.0

        psnr_val = peak_signal_noise_ratio(gt_f, pr_f, data_range=1.0)
        psnr_list.append(psnr_val)

        ssim_val = structural_similarity(gt_f, pr_f, channel_axis=-1, data_range=1.0)
        ssim_list.append(ssim_val)

    return float(np.mean(psnr_list)), float(np.mean(ssim_list))


def compute_lpips(frames_gt, frames_pred, lpips_model, device):
    """逐帧 LPIPS，返回平均值"""
    n = min(len(frames_gt), len(frames_pred))
    scores = []

    for i in range(n):
        gt = frames_gt[i]
        pr = frames_pred[i]

        gt_t = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        pr_t = torch.from_numpy(pr).permute(2, 0, 1).unsqueeze(0).float() / 255.0

        gt_t = gt_t * 2 - 1
        pr_t = pr_t * 2 - 1

        gt_t = gt_t.to(device)
        pr_t = pr_t.to(device)

        with torch.no_grad():
            dist = lpips_model(gt_t, pr_t).item()
        scores.append(dist)

    return float(np.mean(scores))


def compute_lmd(frames_gt, frames_pred, fa, mouth_only=True, normalize=True):
    """计算 LMD"""
    n = min(len(frames_gt), len(frames_pred))
    dists = []

    mouth_idx = list(range(48, 68))
    left_eye_outer = 36
    right_eye_outer = 45

    for i in range(n):
        gt = frames_gt[i]
        pr = frames_pred[i]

        lm_gt_list = fa.get_landmarks(gt)
        lm_pr_list = fa.get_landmarks(pr)

        if lm_gt_list is None or lm_pr_list is None:
            continue

        lm_gt = lm_gt_list[0]
        lm_pr = lm_pr_list[0]

        if mouth_only:
            pts_gt = lm_gt[mouth_idx, :]
            pts_pr = lm_pr[mouth_idx, :]
        else:
            pts_gt = lm_gt
            pts_pr = lm_pr

        if normalize:
            eye_dist = np.linalg.norm(lm_gt[right_eye_outer] - lm_gt[left_eye_outer]) + 1e-6
        else:
            eye_dist = 1.0

        diff = pts_gt - pts_pr
        per_point_dist = np.linalg.norm(diff, axis=1) / eye_dist
        frame_lmd = np.mean(per_point_dist)
        dists.append(frame_lmd)

    if len(dists) == 0:
        return float("nan")
    return float(np.mean(dists))


def evaluate():
    """评估单对视频"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")
    
    # 检查视频是否存在
    gt_path = Path(config["gt_video"])
    pred_path = Path(config["pred_video"])
    
    if not gt_path.exists():
        raise FileNotFoundError(f"GT video not found: {config['gt_video']}")
    if not pred_path.exists():
        raise FileNotFoundError(f"Pred video not found: {config['pred_video']}")
    
    print(f"\n{'='*60}")
    print(f"GT Video: {gt_path.name}")
    print(f"Pred Video: {pred_path.name}")
    print(f"{'='*60}\n")
    
    # 初始化模型
    print("[INFO] Loading LPIPS model...")
    lpips_model = lpips.LPIPS(net='alex').to(device)
    lpips_model.eval()
    
    print("[INFO] Loading face_alignment...")
    fa = face_alignment.FaceAlignment(
        face_alignment.LandmarksType.TWO_D,
        device=device,
        flip_input=False
    )
    
    # 读取视频
    print("[INFO] Loading GT video frames...")
    frames_gt = read_video_frames(str(gt_path), resize=config["resize"], max_frames=config["max_frames"])
    print(f"[INFO] GT frames: {len(frames_gt)}")
    
    print("[INFO] Loading Pred video frames...")
    frames_pred = read_video_frames(str(pred_path), resize=config["resize"], max_frames=config["max_frames"])
    print(f"[INFO] Pred frames: {len(frames_pred)}")
    
    n = min(len(frames_gt), len(frames_pred))
    if n == 0:
        raise RuntimeError("No overlapping frames")
    
    if len(frames_gt) != len(frames_pred):
        print(f"[WARN] Frame count mismatch: GT={len(frames_gt)}, Pred={len(frames_pred)}. Using first {n} frames.")
    
    frames_gt = frames_gt[:n]
    frames_pred = frames_pred[:n]
    
    # 计算指标
    print(f"\n[INFO] Computing metrics on {n} frames...")
    
    print("[INFO] Computing PSNR & SSIM...")
    psnr, ssim = compute_psnr_ssim(frames_gt, frames_pred)
    
    print("[INFO] Computing LPIPS...")
    lpips_score = compute_lpips(frames_gt, frames_pred, lpips_model, device)
    
    print("[INFO] Computing LMD...")
    lmd = compute_lmd(frames_gt, frames_pred, fa, mouth_only=True, normalize=True)
    
    # 打印结果
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"PSNR:  {psnr:.4f}")
    print(f"SSIM:  {ssim:.4f}")
    print(f"LPIPS: {lpips_score:.4f}")
    print(f"LMD:   {lmd:.6f}")
    print(f"{'='*60}\n")
    
    # 保存结果
    result = {
        "gt_video": gt_path.name,
        "pred_video": pred_path.name,
        "psnr": psnr,
        "ssim": ssim,
        "lpips": lpips_score,
        "lmd": lmd,
        "num_frames": n,
        "status": "success"
    }
    
    # 保存 CSV
    with open(config["output_csv"], 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['gt_video', 'pred_video', 'psnr', 'ssim', 'lpips', 'lmd', 'num_frames', 'status']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(result)
    print(f"[INFO] CSV saved to: {config['output_csv']}")
    
    # 保存 JSON
    with open(config["output_json"], 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[INFO] JSON saved to: {config['output_json']}")


if __name__ == "__main__":
    evaluate()