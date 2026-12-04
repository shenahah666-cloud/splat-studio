from __future__ import annotations

from pathlib import Path
from typing import Literal
import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def _read_image_bgr(src: Path) -> np.ndarray | None:
    """Reads an image robustly on Windows (handles non-ASCII paths and EXIF rotation)."""
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            rgb = np.asarray(im, dtype=np.uint8)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        pass

    try:
        buf = np.fromfile(str(src), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _write_jpeg(out_path: Path, bgr: np.ndarray, quality: int = 95) -> None:
    """Writes a BGR image to JPEG via memory buffer so non-ASCII Windows paths never fail."""
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"无法编码图像文件: {out_path.name}")
    out_path.write_bytes(buf.tobytes())


def _laplacian_sharpness(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(1.0, 512.0 / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _resize_preserve(bgr: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_edge:
        return bgr
    scale = max_edge / float(longest)
    nw = max(64, int(round(w * scale)))
    nh = max(64, int(round(h * scale)))
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def _deduplicate_candidates(
    candidates: list[dict], diff_thresh: float = 3.2
) -> tuple[list[dict], int]:
    """
    Drops near-identical static video frames or burst shots while keeping the sharpest
    representative in each duplicate cluster. Never reduces below min(4, len(candidates)).
    """
    min_keep = min(4, len(candidates))
    if len(candidates) <= min_keep:
        return candidates, 0

    thumbs = [
        cv2.resize(cv2.cvtColor(c["bgr"], cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        for c in candidates
    ]

    kept_idxs: list[int] = []
    kept_thumbs: list[np.ndarray] = []
    dup_count = 0

    for i, thumb in enumerate(thumbs):
        matched_pos: int | None = None
        for k_pos, k_thumb in enumerate(kept_thumbs):
            if float(np.mean(np.abs(thumb - k_thumb))) < diff_thresh:
                matched_pos = k_pos
                break

        if matched_pos is None:
            kept_idxs.append(i)
            kept_thumbs.append(thumb)
        else:
            prev_i = kept_idxs[matched_pos]
            if candidates[i]["sharpness"] > candidates[prev_i]["sharpness"]:
                kept_idxs[matched_pos] = i
                kept_thumbs[matched_pos] = thumb
            dup_count += 1

    if len(kept_idxs) < min_keep:
        order = sorted(range(len(candidates)), key=lambda idx: candidates[idx]["sharpness"], reverse=True)
        kept_set = set(kept_idxs)
        for idx in order:
            if idx not in kept_set:
                kept_idxs.append(idx)
                kept_set.add(idx)
                if len(kept_idxs) >= min_keep:
                    break
        kept_idxs.sort()
        dup_count = len(candidates) - len(kept_idxs)

    return [candidates[i] for i in kept_idxs], dup_count


def ingest_inputs(
    input_paths: list[Path],
    job_dir: Path,
    mode: Literal["fast", "ultra"] = "fast",
    batch_num: int = 1,
    max_new_frames: int | None = None,
) -> dict:
    """
    Collects frames from uploaded images and/or videos, scores Laplacian sharpness,
    rejects blurry outliers, and selects evenly spaced sharp views.
    Supports appending multiple batches into the same project's raw_frames/ pool.
    """
    raw_dir = job_dir / "raw_frames"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if max_new_frames is not None:
        target_max = max_new_frames
    else:
        target_max = 18 if mode == "fast" else 28
    max_edge = 1024 if mode == "fast" else 1440

    candidates: list[dict] = []

    for src in input_paths:
        ext = src.suffix.lower()
        if ext in VIDEO_EXTS:
            cap = cv2.VideoCapture(str(src))
            if not cap.isOpened():
                continue
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            stride = max(1, total // 60) if total > 60 else 1
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % stride == 0:
                    candidates.append(
                        {
                            "name": f"{src.stem}_f{idx:04d}.jpg",
                            "bgr": frame,
                            "sharpness": _laplacian_sharpness(frame),
                        }
                    )
                idx += 1
            cap.release()
        else:
            # Handle IMAGE_EXTS as well as dragged/pasted temp files without a standard extension
            bgr = _read_image_bgr(src)
            if bgr is None:
                continue
            candidates.append(
                {
                    "name": src.name,
                    "bgr": bgr,
                    "sharpness": _laplacian_sharpness(bgr),
                }
            )

    if len(candidates) == 0:
        raise ValueError("未读取到有效图像，请上传 jpg/png 图片或 mp4/mov 视频")
    if batch_num == 1 and len(candidates) < 2:
        raise ValueError("有效图像不足 2 张，请上传至少 2 张（推荐 8~28 张）多角度清晰照片或一段环拍视频")

    dedup_candidates, dup_rejected = _deduplicate_candidates(candidates)
    scores = np.array([c["sharpness"] for c in dedup_candidates], dtype=np.float64)
    median_s = float(np.median(scores))
    blur_threshold = median_s * 0.35 if len(dedup_candidates) >= 6 else 0.0

    sharp_indices = [i for i, c in enumerate(dedup_candidates) if c["sharpness"] >= blur_threshold]
    if len(sharp_indices) < min(4, len(dedup_candidates)):
        sharp_indices = list(np.argsort(-scores)[: min(len(dedup_candidates), target_max)])
        sharp_indices.sort()

    if len(sharp_indices) > target_max:
        bins = np.array_split(sharp_indices, target_max)
        chosen_indices = [
            max(b.tolist(), key=lambda i: dedup_candidates[i]["sharpness"])
            for b in bins
            if len(b) > 0
        ]
    else:
        chosen_indices = sharp_indices

    chosen_set = set(chosen_indices)
    kept_paths: list[Path] = []
    qa_frames: list[dict] = []

    for out_idx, cand_idx in enumerate(chosen_indices):
        c = dedup_candidates[cand_idx]
        resized = _resize_preserve(c["bgr"], max_edge)
        frame_id = f"b{batch_num}_{out_idx:03d}"
        out_name = f"frame_{frame_id}.jpg"
        out_path = raw_dir / out_name
        _write_jpeg(out_path, resized, quality=95)
        kept_paths.append(out_path)
        qa_frames.append(
            {
                "frame_id": frame_id,
                "batch": batch_num,
                "index": out_idx,
                "filename": out_name,
                "source_name": c["name"],
                "sharpness": round(c["sharpness"], 1),
                "kept": True,
                "enabled": True,
                "raw_url": f"/jobs/{job_dir.name}/raw_frames/{out_name}",
            }
        )

    rejected_count = (len(dedup_candidates) - len(chosen_set)) + dup_rejected
    return {
        "total_input": len(candidates),
        "kept_count": len(kept_paths),
        "rejected_count": rejected_count,
        "blur_threshold": round(blur_threshold, 1),
        "raw_paths": kept_paths,
        "frames": qa_frames,
    }
