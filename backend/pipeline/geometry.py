from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Literal

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
VGGT_REPO = ROOT_DIR / "vendor" / "vggt"
if str(VGGT_REPO) not in sys.path:
    sys.path.insert(0, str(VGGT_REPO))

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

SECTOR_NAMES = ["前", "右前", "右", "右后", "后", "左后", "左", "左前"]


def _rotmat_to_colmap_qvec(R: np.ndarray) -> tuple[float, float, float, float]:
    """Converts 3x3 world-to-cam rotation matrix to COLMAP quaternion (qw, qx, qy, qz)."""
    quat_xyzw = Rotation.from_matrix(R).as_quat()
    qx, qy, qz, qw = quat_xyzw
    return float(qw), float(qx), float(qy), float(qz)


def compute_coverage_radar(viz_cameras: list[dict], camera_up: list[float]) -> dict:
    """
    Analyzes 360-degree camera coverage around the object across 8 azimuth sectors + top view,
    identifying blind spots so users know exactly which angles to capture next.
    """
    if not viz_cameras:
        return {
            "sectors": [{"name": n, "count": 0, "status": "missing"} for n in SECTOR_NAMES],
            "top_count": 0,
            "top_status": "missing",
            "coverage_pct": 0,
            "suggestion": "请先上传多角度图片以分析视角覆盖度",
        }

    up_vec = np.array(camera_up, dtype=np.float64)
    up_norm = np.linalg.norm(up_vec)
    up_vec = up_vec / max(up_norm, 1e-6)

    pos0 = np.array(viz_cameras[0]["position"], dtype=np.float64)
    ref_fwd = pos0 - np.dot(pos0, up_vec) * up_vec
    if np.linalg.norm(ref_fwd) < 1e-4:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(up_vec[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
        ref_fwd = np.cross(up_vec, fallback)
    ref_fwd /= max(float(np.linalg.norm(ref_fwd)), 1e-6)
    ref_right = np.cross(up_vec, ref_fwd)
    ref_right /= max(float(np.linalg.norm(ref_right)), 1e-6)

    sector_counts = [0] * 8
    top_count = 0

    for cam in viz_cameras:
        pos = np.array(cam["position"], dtype=np.float64)
        horiz = pos - np.dot(pos, up_vec) * up_vec
        horiz_len = float(np.linalg.norm(horiz))
        elev_deg = float(np.degrees(np.arctan2(float(np.dot(pos, up_vec)), max(horiz_len, 1e-6))))
        if elev_deg > 32.0:
            top_count += 1

        if horiz_len > 1e-4:
            x = float(np.dot(horiz, ref_fwd))
            y = float(np.dot(horiz, ref_right))
            angle = np.degrees(np.arctan2(y, x))  # -180..180, 0 = Frame 0 ("前")
            if angle < 0:
                angle += 360.0
            idx = int((angle + 22.5) // 45.0) % 8
            sector_counts[idx] += 1
            sector_name = SECTOR_NAMES[idx]
        else:
            sector_name = "顶视"

        if horiz_len <= 1e-4 or elev_deg > 68.0:
            cam["part_label"] = "顶视"
        elif elev_deg > 32.0:
            cam["part_label"] = f"{sector_name}·俯"
        elif elev_deg < -20.0:
            cam["part_label"] = f"{sector_name}·低"
        else:
            cam["part_label"] = sector_name

    def _status(cnt: int) -> str:
        if cnt >= 2:
            return "good"
        if cnt == 1:
            return "sparse"
        return "missing"

    sectors = [
        {"name": SECTOR_NAMES[i], "count": sector_counts[i], "status": _status(sector_counts[i])}
        for i in range(8)
    ]
    covered = sum(1 for c in sector_counts if c >= 1)
    coverage_pct = int(round((covered / 8.0) * 85 + (15 if top_count >= 2 else 7 if top_count == 1 else 0)))

    missing = [s["name"] for s in sectors if s["status"] == "missing"]
    sparse = [s["name"] for s in sectors if s["status"] == "sparse"]
    if missing:
        suggestion = f"视角盲区：缺少「{'、'.join(missing[:4])}」方向，建议补充拍摄"
    elif top_count == 0:
        suggestion = "水平 360° 已完整覆盖，建议俯拍 3~5 张顶部视角以消除顶面孔洞"
    elif sparse:
        suggestion = f"建议在「{'、'.join(sparse[:3])}」方向各追加 1~2 张提升细节锐度"
    else:
        suggestion = "360° 与顶部视角覆盖均匀饱满，可直接运行极致精雕"

    return {
        "sectors": sectors,
        "top_count": top_count,
        "top_status": _status(top_count),
        "coverage_pct": min(100, coverage_pct),
        "suggestion": suggestion,
    }


def _write_normalized_dataset(
    extrinsics_list: list[np.ndarray],
    intrinsics_list: list[tuple[float, float, float, float]],
    img_sizes: list[tuple[int, int]],
    pts_clean: np.ndarray,
    rgb_clean: np.ndarray,
    raw_paths: list[Path],
    rgba_paths: list[Path],
    job_dir: Path,
    pose_engine_used: str,
    reproj_error_px: float | None,
) -> dict:
    dataset_dir = job_dir / "dataset"
    sparse_dir = dataset_dir / "sparse" / "0"
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # Remove extreme spatial outliers via percentile distance before centering
    med = np.median(pts_clean, axis=0)
    dists = np.linalg.norm(pts_clean - med, axis=1)
    keep_rad = np.percentile(dists, 94)
    inliers = dists <= max(float(keep_rad), 1e-4)
    pts_clean = pts_clean[inliers]
    rgb_clean = rgb_clean[inliers]

    centroid = np.median(pts_clean, axis=0)
    radii = np.linalg.norm(pts_clean - centroid, axis=1)
    p85_radius = float(np.percentile(radii, 85))
    scene_scale = 1.0 / max(p85_radius, 1e-4)

    pts_norm = (pts_clean - centroid) * scene_scale

    # Canonicalize world orientation so the object sits strictly +Y upright (Three.js OrbitControls native up)
    # and Frame 0 sits on the +Z front axis, eliminating tilted/inverted camera_up axes.
    ups = np.array([-ext[:3, :3][1, :] for ext in extrinsics_list], dtype=np.float64)
    mean_up = ups.mean(axis=0)
    up_norm_val = float(np.linalg.norm(mean_up))
    y_axis = mean_up / up_norm_val if up_norm_val > 1e-5 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

    R0 = extrinsics_list[0][:3, :3]
    t0_norm = scene_scale * (R0 @ centroid + extrinsics_list[0][:3, 3])
    cam0_pos = -R0.T @ t0_norm
    z_proj = cam0_pos - np.dot(cam0_pos, y_axis) * y_axis
    if float(np.linalg.norm(z_proj)) < 1e-4:
        fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(y_axis[2]) < 0.8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        z_proj = fallback - np.dot(fallback, y_axis) * y_axis
    z_axis = z_proj / max(float(np.linalg.norm(z_proj)), 1e-6)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-6)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= max(float(np.linalg.norm(z_axis)), 1e-6)
    R_upright = np.vstack([x_axis, y_axis, z_axis])  # 3x3 orthogonal, det=+1

    pts_norm = pts_norm @ R_upright.T

    max_init_pts = 55000
    if len(pts_norm) > max_init_pts:
        sel = np.random.default_rng(42).choice(len(pts_norm), size=max_init_pts, replace=False)
        pts_norm = pts_norm[sel]
        rgb_clean = rgb_clean[sel]

    num_views = len(rgba_paths)

    cam_lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
    ]
    for idx in range(num_views):
        w, h = img_sizes[idx]
        fx, fy, cx, cy = intrinsics_list[idx]
        cam_lines.append(f"{idx + 1} PINHOLE {w} {h} {fx:.4f} {fy:.4f} {cx:.4f} {cy:.4f}")
    (sparse_dir / "cameras.txt").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")

    img_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
    ]
    viz_cameras: list[dict] = []

    for idx in range(num_views):
        ext = extrinsics_list[idx]
        R = ext[:3, :3]
        t_orig = ext[:3, 3]
        t_norm = scene_scale * (R @ centroid + t_orig)
        R_aligned = R @ R_upright.T
        qw, qx, qy, qz = _rotmat_to_colmap_qvec(R_aligned)
        img_name = rgba_paths[idx].name
        img_lines.append(
            f"{idx + 1} {qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f} "
            f"{t_norm[0]:.8f} {t_norm[1]:.8f} {t_norm[2]:.8f} {idx + 1} {img_name}"
        )
        img_lines.append("")

        cam_pos = (-R_aligned.T @ t_norm).tolist()
        cam_forward = R_aligned[2, :].tolist()
        cam_up = (-R_aligned[1, :]).tolist()
        w, h = img_sizes[idx]
        _, fy, _, _ = intrinsics_list[idx]
        fov_deg = float(np.degrees(2.0 * np.arctan((h / 2.0) / max(fy, 1.0))))
        viz_cameras.append(
            {
                "id": idx,
                "name": img_name,
                "position": [round(v, 5) for v in cam_pos],
                "forward": [round(v, 5) for v in cam_forward],
                "up": [round(v, 5) for v in cam_up],
                "fov": round(fov_deg, 2),
                "aspect": round(w / max(1, h), 4),
                "raw_url": f"/jobs/{job_dir.name}/raw_frames/{raw_paths[idx].name}",
                "masked_url": f"/jobs/{job_dir.name}/dataset/images/{img_name}",
            }
        )

    (sparse_dir / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")

    pts_lines = [
        "# 3D point list with one line of data per point:",
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
    ]
    for p_idx in range(len(pts_norm)):
        px, py, pz = pts_norm[p_idx]
        rr, gg, bb = int(rgb_clean[p_idx, 0]), int(rgb_clean[p_idx, 1]), int(rgb_clean[p_idx, 2])
        pts_lines.append(f"{p_idx + 1} {px:.6f} {py:.6f} {pz:.6f} {rr} {gg} {bb} 0.5")
    (sparse_dir / "points3D.txt").write_text("\n".join(pts_lines) + "\n", encoding="utf-8")

    camera_up_list = [0.0, 1.0, 0.0]
    coverage = compute_coverage_radar(viz_cameras, camera_up_list)

    viz_payload = {
        "centroid": [0.0, 0.0, 0.0],
        "camera_up": camera_up_list,
        "pose_engine_used": pose_engine_used,
        "reproj_error_px": reproj_error_px,
        "coverage": coverage,
        "cameras": viz_cameras,
    }
    (job_dir / "cameras_viz.json").write_text(
        json.dumps(viz_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "initial_points": len(pts_norm),
        "view_count": num_views,
        "camera_up": camera_up_list,
        "pose_engine_used": pose_engine_used,
        "reproj_error_px": reproj_error_px,
        "coverage": coverage,
        "view_part_labels": [c.get("part_label", "") for c in viz_cameras],
    }


def _run_pycolmap_geometry(
    raw_paths: list[Path],
    rgba_paths: list[Path],
    job_dir: Path,
    remove_background: bool,
    progress_cb: Callable[[int, str], None] | None = None,
    frame_batches: list[int] | None = None,
) -> dict:
    """
    Runs sub-pixel precision SfM + Bundle Adjustment via pycolmap inside an isolated child
    process so C++/OpenMP threads never collide with onnxruntime/torch inside FastAPI.
    Raises RuntimeError if registration ratio or foreground points fall below quality gate.
    """
    sfm_work = job_dir / "sfm_work"
    if sfm_work.exists():
        shutil.rmtree(sfm_work)
    sfm_images = sfm_work / "images"
    sfm_sparse = sfm_work / "sparse"
    sfm_images.mkdir(parents=True, exist_ok=True)
    sfm_sparse.mkdir(parents=True, exist_ok=True)
    db_path = sfm_work / "database.db"

    sfm_names: list[str] = []
    for idx, rp in enumerate(raw_paths):
        sfm_name = f"view_{idx:03d}{rp.suffix.lower()}"
        shutil.copyfile(rp, sfm_images / sfm_name)
        sfm_names.append(sfm_name)

    min_required = max(4, int(np.ceil(len(raw_paths) * 0.85)))
    cfg_path = sfm_work / "colmap_cfg.json"
    out_npz = sfm_work / "colmap_result.npz"
    out_json = sfm_work / "colmap_result.json"

    cfg_path.write_text(
        json.dumps(
            {
                "mode": "sfm",
                "sfm_images": str(sfm_images),
                "sfm_masks": str(sfm_work / "masks"),
                "sfm_sparse": str(sfm_sparse),
                "db_path": str(db_path),
                "sfm_names": sfm_names,
                "rgba_paths": [str(p) for p in rgba_paths],
                "remove_background": remove_background,
                "min_required": min_required,
                "frame_batches": frame_batches or [1] * len(raw_paths),
                "out_npz": str(out_npz),
                "out_json": str(out_json),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if progress_cb:
        progress_cb(25, f"pycolmap 正在提取并对齐 {len(raw_paths)} 视角亚像素特征...")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"

    subproc_script = Path(__file__).resolve().parent / "_colmap_subproc.py"
    proc = subprocess.run(
        [sys.executable, str(subproc_script), str(cfg_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=240,
    )

    if proc.returncode != 0 or not out_json.exists() or not out_npz.exists():
        err_msg = None
        if out_json.exists():
            try:
                err_msg = json.loads(out_json.read_text(encoding="utf-8")).get("error")
            except Exception:
                pass
        if not err_msg:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            err_msg = f"pycolmap 子进程退出({proc.returncode}): {' '.join(tail)[:120]}"
        raise RuntimeError(err_msg)

    meta = json.loads(out_json.read_text(encoding="utf-8"))
    if not meta.get("ok"):
        raise RuntimeError(meta.get("error") or "pycolmap 未通过质量门限")

    reproj_err = float(meta["reproj_error_px"])
    reg_indices: list[int] = [int(i) for i in meta["reg_indices"]]
    used_sizes: list[tuple[int, int]] = [(int(w), int(h)) for w, h in meta["used_sizes"]]

    data = np.load(out_npz)
    extrinsics_arr = data["extrinsics"]
    intrinsics_arr = data["intrinsics"]
    pts_arr = data["pts"]
    rgb_arr = data["rgb"]

    extrinsics_list = [extrinsics_arr[i] for i in range(len(extrinsics_arr))]
    intrinsics_list = [tuple(float(v) for v in intrinsics_arr[i]) for i in range(len(intrinsics_arr))]
    used_raw_paths = [raw_paths[i] for i in reg_indices]
    used_rgba_paths = [rgba_paths[i] for i in reg_indices]

    if progress_cb:
        progress_cb(90, f"写入亚像素 COLMAP 数据集 (误差 {reproj_err}px, {len(pts_arr):,} 前景点)...")

    res = _write_normalized_dataset(
        extrinsics_list=extrinsics_list,
        intrinsics_list=intrinsics_list,
        img_sizes=used_sizes,
        pts_clean=pts_arr,
        rgb_clean=rgb_arr,
        raw_paths=used_raw_paths,
        rgba_paths=used_rgba_paths,
        job_dir=job_dir,
        pose_engine_used="pycolmap",
        reproj_error_px=reproj_err,
    )
    res["registered_indices"] = reg_indices
    return res


def _compute_fg_mask_inliers(
    extrinsic: np.ndarray,
    intrinsic: tuple[float, float, float, float],
    img_size: tuple[int, int],
    pts_sample: np.ndarray,
    alpha_mask: np.ndarray,
) -> float:
    """Projects 3D foreground points into camera view and measures fraction landing inside RGBA > 128."""
    if len(pts_sample) == 0:
        return 0.0
    R = extrinsic[:3, :3]
    t = extrinsic[:3, 3]
    pc = (R @ pts_sample.T).T + t
    valid = pc[:, 2] > 0.05
    if not np.any(valid):
        return 0.0
    fx, fy, cx, cy = intrinsic
    w, h = img_size
    u = fx * pc[valid, 0] / pc[valid, 2] + cx
    v = fy * pc[valid, 1] / pc[valid, 2] + cy
    in_img = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if int(np.sum(in_img)) < 20:
        return 0.0
    ui = u[in_img].astype(np.int32)
    vi = v[in_img].astype(np.int32)
    return float(np.mean(alpha_mask[vi, ui] > 128))


def _prune_vggt_outliers(
    extrinsics_list: list[np.ndarray],
    intrinsics_list: list[tuple[float, float, float, float]],
    img_sizes: list[tuple[int, int]],
    rgba_paths: list[Path],
    pts_cat: np.ndarray,
    min_inlier: float = 0.84,
) -> list[int]:
    """Filters out severely misaligned views whose projected 3D points miss the foreground silhouette."""
    n = len(rgba_paths)
    if n <= 4:
        return list(range(n))
    step = max(1, len(pts_cat) // 4000)
    pts_sample = pts_cat[::step]

    scores: list[tuple[int, float]] = []
    for i in range(n):
        with Image.open(rgba_paths[i]) as im:
            alpha = np.asarray(im.convert("RGBA"))[:, :, 3]
        score = _compute_fg_mask_inliers(
            extrinsics_list[i], intrinsics_list[i], img_sizes[i], pts_sample, alpha
        )
        scores.append((i, score))

    kept = [i for i, s in scores if s >= min_inlier]
    min_keep = min(4, n)
    if len(kept) < min_keep:
        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        kept = sorted(i for i, _ in ranked[:min_keep])
    return kept


def _refine_vggt_with_ba(
    extrinsics_list: list[np.ndarray],
    intrinsics_list: list[tuple[float, float, float, float]],
    rgba_paths: list[Path],
    pts_cat: np.ndarray,
    rgb_cat: np.ndarray,
    job_dir: Path,
) -> dict | None:
    """
    Refines VGGT neural poses via foreground-masked pycolmap triangulation + fixed-focal
    global Bundle Adjustment inside an isolated subprocess, returning refined poses and
    merged 3D points or None on failure.
    """
    ba_work = job_dir / "ba_work"
    if ba_work.exists():
        shutil.rmtree(ba_work, ignore_errors=True)
    ba_work.mkdir(parents=True, exist_ok=True)
    try:
        vggt_npz = ba_work / "vggt_init.npz"
        out_npz = ba_work / "ba_result.npz"
        out_json = ba_work / "ba_result.json"
        cfg_path = ba_work / "ba_cfg.json"

        img_names = [f"ba_{i:03d}.png" for i in range(len(rgba_paths))]
        np.savez(
            vggt_npz,
            extrinsics=np.stack(extrinsics_list, axis=0),
            intrinsics=np.array(intrinsics_list, dtype=np.float64),
            pts=pts_cat,
            rgb=rgb_cat,
        )
        cfg_path.write_text(
            json.dumps(
                {
                    "mode": "ba_refine",
                    "vggt_npz": str(vggt_npz),
                    "rgba_paths": [str(p) for p in rgba_paths],
                    "img_names": img_names,
                    "ba_images": str(ba_work / "images"),
                    "ba_masks": str(ba_work / "masks"),
                    "ba_out": str(ba_work / "out"),
                    "db_path": str(ba_work / "database.db"),
                    "out_npz": str(out_npz),
                    "out_json": str(out_json),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"
        env["OPENBLAS_NUM_THREADS"] = "4"

        subproc_script = Path(__file__).resolve().parent / "_colmap_subproc.py"
        proc = subprocess.run(
            [sys.executable, str(subproc_script), str(cfg_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=120,
        )
        if proc.returncode != 0 or not out_json.exists() or not out_npz.exists():
            return None

        meta = json.loads(out_json.read_text(encoding="utf-8"))
        if not meta.get("ok"):
            return None

        data = np.load(out_npz)
        ext_arr = data["extrinsics"]
        int_arr = data["intrinsics"]
        return {
            "extrinsics": [ext_arr[i] for i in range(len(ext_arr))],
            "intrinsics": [tuple(float(v) for v in int_arr[i]) for i in range(len(int_arr))],
            "pts": data["pts"],
            "rgb": data["rgb"],
            "reproj_error_px": float(meta["reproj_error_px"]),
            "refined_count": int(meta.get("refined_count", 0)),
            "refined_idxs": [int(i) for i in meta.get("refined_idxs", [])],
        }
    except Exception:
        return None
    finally:
        if ba_work.exists():
            shutil.rmtree(ba_work, ignore_errors=True)


def _run_vggt_geometry(
    raw_paths: list[Path],
    rgba_paths: list[Path],
    job_dir: Path,
    remove_background: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict:
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images_square
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU，VGGT 需要 NVIDIA GPU 加速")

    if progress_cb:
        progress_cb(15, "正在加载 VGGT-1B 免标定几何引擎 (bfloat16)...")

    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    cache_snap = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--facebook--VGGT-1B"
        / "snapshots"
        / "860abec7937da0a4c03c41d3c269c366e82abdf9"
    )
    if (cache_snap / "model.safetensors").exists() and (cache_snap / "config.json").exists():
        model = VGGT.from_pretrained(str(cache_snap), local_files_only=True).to(device=device)
    else:
        model = VGGT.from_pretrained("facebook/VGGT-1B").to(device=device)
    model.track_head = None
    model.eval()

    vggt_work = job_dir / "vggt_work"
    try:
        if progress_cb:
            progress_cb(40, f"VGGT 正在对齐 {len(raw_paths)} 个前景视角...")

        if remove_background:
            # Composite RGBA foreground onto neutral mid-gray (128,128,128) so white/bright
            # objects retain crisp contour contrast instead of blending into white RGBA padding.
            if vggt_work.exists():
                shutil.rmtree(vggt_work)
            vggt_work.mkdir(parents=True, exist_ok=True)
            str_paths: list[str] = []
            for idx_v, rp_rgba in enumerate(rgba_paths):
                with Image.open(rp_rgba) as im_rgba:
                    rgba_im = im_rgba.convert("RGBA")
                    bg_gray = Image.new("RGBA", rgba_im.size, (128, 128, 128, 255))
                    comp = Image.alpha_composite(bg_gray, rgba_im).convert("RGB")
                out_gray = vggt_work / f"vggt_{idx_v:03d}.jpg"
                comp.save(out_gray, quality=95)
                str_paths.append(str(out_gray))
        else:
            str_paths = [str(p) for p in raw_paths]

        images_sq, orig_coords = load_and_preprocess_images_square(str_paths, target_size=518)
        images_in = images_sq.unsqueeze(0).to(device=device)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=dtype):
                preds = model(images_in)

        pose_enc = preds["pose_enc"].float()
        extrinsics_t, intrinsics_t = pose_encoding_to_extri_intri(
            pose_enc, image_size_hw=(518, 518)
        )

        extrinsics = extrinsics_t[0].cpu().numpy()
        intrinsics_518 = intrinsics_t[0].cpu().numpy()
        world_points = preds["world_points"][0].float().cpu().numpy()
        world_conf = preds["world_points_conf"][0].float().cpu().numpy()
        coords_np = orig_coords.numpy()
    finally:
        if vggt_work.exists():
            shutil.rmtree(vggt_work, ignore_errors=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    if progress_cb:
        progress_cb(75, "正在执行前景掩码点云过滤与坐标归一化...")

    per_view_pts: list[np.ndarray] = []
    per_view_rgb: list[np.ndarray] = []
    num_views = len(rgba_paths)
    img_sizes: list[tuple[int, int]] = []
    scaled_intrinsics: list[tuple[float, float, float, float]] = []
    extrinsics_list: list[np.ndarray] = []

    for i in range(num_views):
        rgba = Image.open(rgba_paths[i]).convert("RGBA")
        orig_w, orig_h = rgba.size
        img_sizes.append((orig_w, orig_h))
        extrinsics_list.append(extrinsics[i])

        x1, y1, x2, y2, _, _ = coords_np[i]
        max_dim = max(orig_w, orig_h)
        scale = 518.0 / float(max_dim)

        fx = float(intrinsics_518[i, 0, 0]) / scale
        fy = float(intrinsics_518[i, 1, 1]) / scale
        cx = (float(intrinsics_518[i, 0, 2]) - float(x1)) / scale
        cy = (float(intrinsics_518[i, 1, 2]) - float(y1)) / scale
        scaled_intrinsics.append((fx, fy, cx, cy))

        pts_i = world_points[i]
        conf_i = world_conf[i]

        u_grid, v_grid = np.meshgrid(np.arange(518), np.arange(518))
        valid = (
            (u_grid >= x1 + 2)
            & (u_grid < x2 - 2)
            & (v_grid >= y1 + 2)
            & (v_grid < y2 - 2)
            & np.isfinite(pts_i[..., 0])
            & np.isfinite(pts_i[..., 1])
            & np.isfinite(pts_i[..., 2])
        )

        valid_confs = conf_i[valid]
        if valid_confs.size > 0:
            c_thresh = float(np.percentile(valid_confs, 45))
            valid &= conf_i >= c_thresh

        rgba_arr = np.array(rgba)
        us = u_grid[valid]
        vs = v_grid[valid]
        u_orig = np.clip(np.round((us - x1) / scale).astype(np.int32), 0, orig_w - 1)
        v_orig = np.clip(np.round((vs - y1) / scale).astype(np.int32), 0, orig_h - 1)

        px_rgba = rgba_arr[v_orig, u_orig]
        if remove_background:
            fg_mask = px_rgba[:, 3] > 140
            if np.sum(fg_mask) < 200:
                fg_mask = px_rgba[:, 3] > 32
        else:
            fg_mask = np.ones(len(px_rgba), dtype=bool)

        pts_fg = pts_i[vs[fg_mask], us[fg_mask]]
        rgb_fg = px_rgba[fg_mask, :3]
        per_view_pts.append(pts_fg)
        per_view_rgb.append(rgb_fg)

    non_empty_pts = [p for p in per_view_pts if len(p) > 0]
    if not non_empty_pts:
        raise RuntimeError("未能从输入图像中提取有效 3D 点云，请确保主体清晰且包含多个拍摄角度")

    pts_all_initial = np.concatenate(non_empty_pts, axis=0)

    # Anti-blur Gate 1: prune severely misaligned VGGT views whose silhouette overlap < 84%
    if remove_background and num_views > 4:
        kept_indices = _prune_vggt_outliers(
            extrinsics_list, scaled_intrinsics, img_sizes, rgba_paths, pts_all_initial, min_inlier=0.84
        )
    else:
        kept_indices = list(range(num_views))

    used_raw_paths = [raw_paths[i] for i in kept_indices]
    used_rgba_paths = [rgba_paths[i] for i in kept_indices]
    used_extrinsics = [extrinsics_list[i] for i in kept_indices]
    used_intrinsics = [scaled_intrinsics[i] for i in kept_indices]
    used_sizes = [img_sizes[i] for i in kept_indices]

    kept_pts_chunks = [per_view_pts[i] for i in kept_indices if len(per_view_pts[i]) > 0]
    kept_rgb_chunks = [per_view_rgb[i] for i in kept_indices if len(per_view_rgb[i]) > 0]
    pts_cat = np.concatenate(kept_pts_chunks, axis=0) if kept_pts_chunks else pts_all_initial
    rgb_cat = np.concatenate(kept_rgb_chunks, axis=0) if kept_rgb_chunks else np.concatenate(
        [r for r in per_view_rgb if len(r) > 0], axis=0
    )

    pose_engine_used = "vggt"
    reproj_error_px: float | None = None

    # Anti-blur Gate 2: Foreground-masked SIFT triangulation + global BA refinement
    if remove_background and len(kept_indices) >= 6:
        if progress_cb:
            progress_cb(84, f"正在执行前景 SIFT 光束法平差 (BA) 精修 {len(kept_indices)} 视角...")
        ba_res = _refine_vggt_with_ba(
            used_extrinsics, used_intrinsics, used_rgba_paths, pts_cat, rgb_cat, job_dir
        )
        if ba_res is not None:
            pose_engine_used = "vggt+ba"
            reproj_error_px = round(ba_res["reproj_error_px"], 3)
            used_extrinsics = ba_res["extrinsics"]
            used_intrinsics = ba_res["intrinsics"]
            pts_cat = ba_res["pts"]
            rgb_cat = ba_res["rgb"]

            # Post-BA silhouette sanity check ONLY for sparse non-BA views aligned via Sim(3);
            # views inside refined_set are already sub-pixel BA-verified (<1px) and kept unconditionally.
            refined_set = set(ba_res.get("refined_idxs", []))
            sparse_checks = [k for k in range(len(used_rgba_paths)) if k not in refined_set]
            if sparse_checks and len(pts_cat) > 0:
                pts_step = max(1, len(pts_cat) // 4000)
                pts_sample = pts_cat[::pts_step]
                post_keep: list[int] = []
                for k in range(len(used_rgba_paths)):
                    if k in refined_set:
                        post_keep.append(k)
                    else:
                        with Image.open(used_rgba_paths[k]) as im_k:
                            alpha_k = np.asarray(im_k.convert("RGBA"))[:, :, 3]
                        score_k = _compute_fg_mask_inliers(
                            used_extrinsics[k], used_intrinsics[k], used_sizes[k], pts_sample, alpha_k
                        )
                        if score_k >= 0.78:
                            post_keep.append(k)
                if len(post_keep) >= 4 and len(post_keep) < len(kept_indices):
                    kept_indices = [kept_indices[k] for k in post_keep]
                    used_raw_paths = [used_raw_paths[k] for k in post_keep]
                    used_rgba_paths = [used_rgba_paths[k] for k in post_keep]
                    used_extrinsics = [used_extrinsics[k] for k in post_keep]
                    used_intrinsics = [used_intrinsics[k] for k in post_keep]
                    used_sizes = [used_sizes[k] for k in post_keep]

    if progress_cb:
        progress_cb(92, f"写入前景对齐 COLMAP 数据集 ({pose_engine_used})...")

    res = _write_normalized_dataset(
        extrinsics_list=used_extrinsics,
        intrinsics_list=used_intrinsics,
        img_sizes=used_sizes,
        pts_clean=pts_cat,
        rgb_clean=rgb_cat,
        raw_paths=used_raw_paths,
        rgba_paths=used_rgba_paths,
        job_dir=job_dir,
        pose_engine_used=pose_engine_used,
        reproj_error_px=reproj_error_px,
    )
    res["registered_indices"] = kept_indices
    return res


def estimate_geometry_and_write_colmap(
    raw_paths: list[Path],
    rgba_paths: list[Path],
    job_dir: Path,
    remove_background: bool = True,
    pose_engine: Literal["auto", "colmap", "vggt"] = "auto",
    progress_cb: Callable[[int, str], None] | None = None,
    frame_batches: list[int] | None = None,
) -> dict:
    """
    Dual-engine 3D geometry & camera calibration:
      - 'colmap': pycolmap sub-pixel SIFT + Bundle Adjustment
      - 'vggt': VGGT-1B pose-free foreground alignment (ideal for sparse/turntable)
      - 'auto': attempts pycolmap sub-pixel calibration first when >=6 views,
                seamlessly falling back to VGGT-1B if texture/background prevents SfM.
    """
    if pose_engine == "colmap":
        return _run_pycolmap_geometry(
            raw_paths, rgba_paths, job_dir, remove_background, progress_cb, frame_batches=frame_batches
        )

    if pose_engine == "vggt":
        return _run_vggt_geometry(raw_paths, rgba_paths, job_dir, remove_background, progress_cb)

    # 'auto': prefer sub-pixel pycolmap when enough views exist
    if len(raw_paths) >= 6:
        try:
            return _run_pycolmap_geometry(
                raw_paths, rgba_paths, job_dir, remove_background, progress_cb, frame_batches=frame_batches
            )
        except Exception as exc:
            if progress_cb:
                progress_cb(12, f"自动回退至 VGGT 前景部位识别 ({str(exc)[:60]})")

    return _run_vggt_geometry(raw_paths, rgba_paths, job_dir, remove_background, progress_cb)
