import os
import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import lpips
import face_alignment


config = {
    "gt_video": "./data/MoDA/May.mp4",          # ground truth 视频路径
    "pred_video": "./data/MuseTalk/May/May.mp4",      # 生成视频路径
    "resize": None,                       # 例如 (256, 256)，None 表示使用原分辨率
    "max_frames": 0,                      # 0 表示全量；>0 表示最多只用前 max_frames 帧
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
        # BGR -> RGB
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
    n = min(len(frames_gt), len(frames_pred))
    psnr_list = []
    ssim_list = []

    for i in range(n):
        gt = frames_gt[i]
        pr = frames_pred[i]

        # skimage 期望 float
        gt_f = gt.astype(np.float32) / 255.0
        pr_f = pr.astype(np.float32) / 255.0

        # PSNR
        psnr_val = peak_signal_noise_ratio(gt_f, pr_f, data_range=1.0)
        psnr_list.append(psnr_val)

        # SSIM (multichannel=True)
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

        # [H, W, C] uint8 -> [1, C, H, W] float32 in [-1, 1]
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
    """
    计算 LMD:
      - 使用 face_alignment 提取 68 点关键点
      - 默认只用嘴部 (indices 48-67)
      - normalize=True 时，用双眼距离归一化（head size 相关）

    返回平均 LMD（越小越好）
    """
    n = min(len(frames_gt), len(frames_pred))
    dists = []

    # 68 点模型中，嘴部 index [48, 68)
    mouth_idx = list(range(48, 68))
    # 68 点模型中，眼睛外角 index
    left_eye_outer = 36
    right_eye_outer = 45

    for i in range(n):
        gt = frames_gt[i]
        pr = frames_pred[i]

        # face_alignment 需要 RGB, [H, W, C]
        lm_gt_list = fa.get_landmarks(gt)
        lm_pr_list = fa.get_landmarks(pr)

        if lm_gt_list is None or lm_pr_list is None:
            # 检测不到人脸，跳过
            continue

        # 取第一张脸
        lm_gt = lm_gt_list[0]  # shape [68, 2]
        lm_pr = lm_pr_list[0]

        if mouth_only:
            pts_gt = lm_gt[mouth_idx, :]   # [20, 2]
            pts_pr = lm_pr[mouth_idx, :]
        else:
            pts_gt = lm_gt
            pts_pr = lm_pr

        # 归一化因子：双眼外角距离
        if normalize:
            eye_dist = np.linalg.norm(lm_gt[right_eye_outer] - lm_gt[left_eye_outer]) + 1e-6
        else:
            eye_dist = 1.0

        # L2 距离
        diff = pts_gt - pts_pr
        per_point_dist = np.linalg.norm(diff, axis=1) / eye_dist  # [num_points]
        frame_lmd = np.mean(per_point_dist)
        dists.append(frame_lmd)

    if len(dists) == 0:
        return float("nan")
    return float(np.mean(dists))


def main(frames_gt=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    print(f"[INFO] Loading GT video: {config['gt_video']}")
    frames_gt = read_video_frames(config["gt_video"], resize=config["resize"], max_frames=config["max_frames"])
    print(f"[INFO] GT frames: {len(frames_gt)}")

    print(f"[INFO] Loading Pred video: {config['pred_video']}")
    frames_pred = read_video_frames(config["pred_video"], resize=config["resize"], max_frames=config["max_frames"])
    print(f"[INFO] Pred frames: {len(frames_pred)}")

    n = min(len(frames_gt), len(frames_pred))
    if n == 0:
        raise RuntimeError("No overlapping frames between GT and Pred videos.")
    if len(frames_gt) != len(frames_pred):
        print(f"[WARN] Frame count mismatch: GT={len(frames_gt)}, Pred={len(frames_pred)}. Using first {n} frames.")

    frames_gt = frames_gt[:n]
    frames_pred = frames_pred[:n]

    # ---- PSNR / SSIM ----
    print("[INFO] Computing PSNR / SSIM ...")
    psnr, ssim = compute_psnr_ssim(frames_gt, frames_pred)
    print(f"[RESULT] PSNR: {psnr:.4f}")
    print(f"[RESULT] SSIM: {ssim:.4f}")

    # ---- LPIPS ----
    print("[INFO] Initializing LPIPS model ...")
    lpips_model = lpips.LPIPS(net='alex').to(device)
    lpips_model.eval()
    print("[INFO] Computing LPIPS ...")
    lpips_score = compute_lpips(frames_gt, frames_pred, lpips_model, device)
    print(f"[RESULT] LPIPS (alex): {lpips_score:.4f}")

    # ---- LMD ----
    print("[INFO] Initializing face_alignment for LMD ...")
    fa = face_alignment.FaceAlignment(
        face_alignment.LandmarksType.TWO_D,
        device=device,
        flip_input=False
    )
    print("[INFO] Computing LMD ...")
    lmd = compute_lmd(frames_gt, frames_pred, fa, mouth_only=True, normalize=True)
    print(f"[RESULT] LMD (mouth, normalized by eye distance): {lmd:.6f}")
    print(f"[RESULT] PSNR: {psnr:.4f}")
    print(f"[RESULT] SSIM: {ssim:.4f}")
    print(f"[RESULT] LPIPS (alex): {lpips_score:.4f}")

if __name__ == "__main__":
    main()
