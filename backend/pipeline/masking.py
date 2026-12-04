from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable
import cv2
import numpy as np
from PIL import Image

_REMBG_SESSION = None


def _get_rembg_session():
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        from rembg import new_session

        _REMBG_SESSION = new_session("u2net")
    return _REMBG_SESSION


def mask_frames(
    raw_paths: list[Path],
    job_dir: Path,
    remove_background: bool = True,
    ultra: bool = False,
    progress_cb: Callable[[int, str], None] | None = None,
) -> list[Path]:
    """
    Produces crisp RGBA PNGs in dataset/images/ so Brush can train with alpha-mask
    supervision and completely suppress background floaters.
    """
    images_dir = job_dir / "dataset" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    out_paths: list[Path] = []

    if remove_background:
        from rembg import remove

        session = _get_rembg_session()
    else:
        remove = None
        session = None

    total = len(raw_paths)
    for idx, src_path in enumerate(raw_paths):
        out_name = f"{src_path.stem}.png"
        out_path = images_dir / out_name

        if remove_background and remove is not None:
            pil_in = Image.open(src_path).convert("RGB")
            rgba_pil = remove(
                pil_in,
                session=session,
                alpha_matting=False,
                post_process_mask=True,
            ).convert("RGBA")

            arr = np.array(rgba_pil)
            alpha = arr[:, :, 3]

            # Clean residual semi-transparent halo & fill tiny interior pinholes
            kernel = np.ones((3, 3), np.uint8)
            if ultra:
                alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, kernel, iterations=1)
                alpha = cv2.erode(alpha, kernel, iterations=1)
                alpha = cv2.GaussianBlur(alpha, (3, 3), 0.6)
            else:
                alpha = np.where(alpha < 28, 0, alpha).astype(np.uint8)

            arr[:, :, 3] = alpha
            Image.fromarray(arr, mode="RGBA").save(out_path, optimize=False)
        else:
            pil_in = Image.open(src_path).convert("RGBA")
            pil_in.save(out_path, optimize=False)

        out_paths.append(out_path)
        if progress_cb is not None:
            pct = int(((idx + 1) / max(1, total)) * 100)
            progress_cb(pct, f"前景主体分割 {idx + 1}/{total}")

    return out_paths


def harmonize_batch_exposure(
    rgba_paths: list[Path],
    frame_batches: list[int],
    out_dir: Path,
) -> list[Path]:
    """
    Rebuilds dataset/images/ cleanly from masked_pool/ while harmonizing foreground
    median RGB exposure & white balance across multi-session supplement batches
    toward the dominant batch so lighting shifts do not wash out 3DGS texture.
    """
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(set(frame_batches)) <= 1 or len(rgba_paths) == 0:
        copied: list[Path] = []
        for p in rgba_paths:
            dest = out_dir / p.name
            shutil.copyfile(p, dest)
            copied.append(dest)
        return copied

    batch_counts: dict[int, int] = {}
    for b in frame_batches:
        batch_counts[b] = batch_counts.get(b, 0) + 1
    ref_batch = max(sorted(batch_counts), key=lambda b: batch_counts[b])

    # Compute per-batch foreground median RGB on pixels with alpha > 160
    batch_pixels: dict[int, list[np.ndarray]] = {}
    for p, b in zip(rgba_paths, frame_batches):
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGBA"))
        fg = arr[:, :, 3] > 160
        if int(np.sum(fg)) >= 64:
            pts_rgb = arr[fg, :3]
            if len(pts_rgb) > 8000:
                step = max(1, len(pts_rgb) // 8000)
                pts_rgb = pts_rgb[::step]
            batch_pixels.setdefault(b, []).append(pts_rgb)

    if ref_batch not in batch_pixels or not batch_pixels[ref_batch]:
        copied = []
        for p in rgba_paths:
            dest = out_dir / p.name
            shutil.copyfile(p, dest)
            copied.append(dest)
        return copied

    ref_med = np.median(np.concatenate(batch_pixels[ref_batch], axis=0), axis=0).astype(np.float32)
    batch_gains: dict[int, np.ndarray] = {}
    for b, chunks in batch_pixels.items():
        if b == ref_batch or not chunks:
            continue
        med = np.median(np.concatenate(chunks, axis=0), axis=0).astype(np.float32)
        gain = np.clip(ref_med / np.maximum(med, 10.0), 0.78, 1.28)
        batch_gains[b] = 0.15 + 0.85 * gain

    out_paths: list[Path] = []
    for p, b in zip(rgba_paths, frame_batches):
        dest = out_dir / p.name
        eff_gain = batch_gains.get(b)
        if eff_gain is None:
            shutil.copyfile(p, dest)
        else:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGBA")).copy()
            rgb_f = arr[:, :, :3].astype(np.float32) * eff_gain.reshape(1, 1, 3)
            arr[:, :, :3] = np.clip(np.round(rgb_f), 0, 255).astype(np.uint8)
            Image.fromarray(arr, mode="RGBA").save(dest, optimize=False)
        out_paths.append(dest)
    return out_paths
