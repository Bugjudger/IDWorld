"""AVI sequence loading for CCGR-MINI, as the BiggerGait CCGR-MINI loader: per frame, gray = mean(RGB) > 10 mask -> crop to the
non-black box -> aspect-preserving bilinear resize into 256 x 128 -> centred zero padding. Returns float32 (T, 3, 256, 128) in 0..255 (RGB).
Decoding uses cv2."""

import os
import numpy as np, cv2, torch
import torch.nn.functional as F

TARGET_H, TARGET_W, THRESHOLD = 256, 128, 10


def resize_with_padding(img, target_h=TARGET_H, target_w=TARGET_W):
    C, H, W = img.shape
    scale = min(target_h / H, target_w / W)
    new_h, new_w = int(H * scale), int(W * scale)
    r = F.interpolate(img[None], size=(new_h, new_w), mode='bilinear', align_corners=False)
    pad_h, pad_w = target_h - new_h, target_w - new_w
    return F.pad(r, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))[0]


def remove_black_border_batch(video, threshold=THRESHOLD):
    """video: uint8/float tensor (T,3,H,W) RGB -> float32 (T,3,256,128)."""
    video = video.float()
    gray = video.mean(1)
    mask = gray > threshold
    out = torch.zeros(video.shape[0], video.shape[1], TARGET_H, TARGET_W, dtype=video.dtype)
    for i in range(video.shape[0]):
        ys = torch.where(mask[i].any(1))[0]
        xs = torch.where(mask[i].any(0))[0]
        if len(ys) == 0 or len(xs) == 0:
            out[i] = resize_with_padding(video[i])
            continue
        out[i] = resize_with_padding(video[i][:, ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1])
    return out


def read_avi(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr[:, :, ::-1])
    cap.release()
    if not frames:
        raise ValueError(f'- Loader - no video frames found: {path}')
    return torch.from_numpy(np.ascontiguousarray(np.stack(frames))).permute(0, 3, 1, 2)  # (T,3,H,W) RGB uint8
