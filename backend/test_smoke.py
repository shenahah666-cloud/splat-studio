from __future__ import annotations

import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))

from pipeline.ingest import ingest_inputs
from pipeline.masking import mask_frames
from pipeline.geometry import estimate_geometry_and_write_colmap
from pipeline.trainer import run_brush_training


def _render_synthetic_views(out_dir: Path, n_views: int = 8) -> list[Path]:
    """Renders 8 crisp multi-angle perspective views of a 3D colored pedestal + totem."""
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = 640, 640
    fx = fy = 620.0
    cx, cy = w / 2.0, h / 2.0

    # Define 3D box faces (vertices & distinct vibrant colors)
    faces = [
        # Front (+Z)
        ([(-0.45, -0.55, 0.45), (0.45, -0.55, 0.45), (0.45, 0.55, 0.45), (-0.45, 0.55, 0.45)], (40, 180, 245)),
        # Back (-Z)
        ([(0.45, -0.55, -0.45), (-0.45, -0.55, -0.45), (-0.45, 0.55, -0.45), (0.45, 0.55, -0.45)], (240, 90, 60)),
        # Left (-X)
        ([(-0.45, -0.55, -0.45), (-0.45, -0.55, 0.45), (-0.45, 0.55, 0.45), (-0.45, 0.55, -0.45)], (70, 210, 120)),
        # Right (+X)
        ([(0.45, -0.55, 0.45), (0.45, -0.55, -0.45), (0.45, 0.55, -0.45), (0.45, 0.55, 0.45)], (220, 80, 210)),
        # Top (-Y in OpenCV)
        ([(-0.45, -0.55, -0.45), (0.45, -0.55, -0.45), (0.45, -0.55, 0.45), (-0.45, -0.55, 0.45)], (245, 220, 70)),
        # Bottom (+Y in OpenCV)
        ([(-0.45, 0.55, 0.45), (0.45, 0.55, 0.45), (0.45, 0.55, -0.45), (-0.45, 0.55, -0.45)], (130, 130, 180)),
    ]

    paths: list[Path] = []
    radius = 2.4
    for i in range(n_views):
        az = (i / n_views) * 2.0 * math.pi
        el = 0.28
        cam_pos = np.array([
            radius * math.cos(el) * math.sin(az),
            -radius * math.sin(el),
            radius * math.cos(el) * math.cos(az),
        ])
        fwd = -cam_pos / np.linalg.norm(cam_pos)
        world_up = np.array([0.0, -1.0, 0.0])
        right = np.cross(fwd, world_up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)
        t = -R @ cam_pos

        img = np.full((h, w, 3), 232, dtype=np.uint8)
        # Subtle textured backdrop stripes for pose cues
        for gx in range(0, w, 64):
            cv2.line(img, (gx, 0), (gx, h), (218, 220, 226), 1)

        # Painter's algorithm sort by face center depth
        poly_draw = []
        for pts3, color in faces:
            pts_cam = [(R @ np.array(p) + t) for p in pts3]
            z_avg = sum(p[2] for p in pts_cam) / 4.0
            proj = np.array([
                [int(round(fx * p[0] / p[2] + cx)), int(round(fy * p[1] / p[2] + cy))]
                for p in pts_cam
            ], dtype=np.int32)
            poly_draw.append((z_avg, proj, color))

        poly_draw.sort(key=lambda x: -x[0])
        for _, poly, color in poly_draw:
            cv2.fillConvexPoly(img, poly, color)
            cv2.polylines(img, [poly], True, (25, 25, 30), 3)
            # Inner circle pattern for rich texture features
            center = np.mean(poly, axis=0).astype(int)
            cv2.circle(img, tuple(center), 26, (255, 255, 255), -1)
            cv2.circle(img, tuple(center), 14, (30, 30, 40), -1)

        p = out_dir / f"view_{i:02d}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(p)
    return paths


def main():
    smoke_dir = ROOT_DIR / "workspace" / "smoke_test"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("[1/5] Generating 8 synthetic multi-view test images...")
    raw_inputs = _render_synthetic_views(smoke_dir / "inputs", n_views=8)

    print("[2/5] Running ingest...")
    qa = ingest_inputs(raw_inputs, smoke_dir, mode="fast")
    print(f"      kept={qa['kept_count']} rejected={qa['rejected_count']}")

    print("[3/5] Running rembg masking...")
    rgba_paths = mask_frames(qa["raw_paths"], smoke_dir, remove_background=True, ultra=False)
    print(f"      masked {len(rgba_paths)} frames")

    print("[4/5] Running VGGT-1B geometry alignment (RTX 5060)...")
    geom = estimate_geometry_and_write_colmap(
        qa["raw_paths"],
        rgba_paths,
        smoke_dir,
        remove_background=True,
        progress_cb=lambda p, m: print(f"      [{p}%] {m}"),
    )
    print(f"      initial_points={geom['initial_points']}")

    print("[5/5] Running Brush 3DGS training (fast mode)...")
    res = run_brush_training(
        smoke_dir,
        mode="fast",
        remove_background=True,
        progress_cb=lambda p, m, e: print(f"      [{p}%] {m}") if p in (15, 50, 97, 100) else None,
    )

    elapsed = time.time() - t0
    print(
        f"SMOKE TEST PASSED in {elapsed:.1f}s! "
        f"gaussians={res['gaussian_count']} "
        f"ply_bytes={res['ply_path'].stat().st_size} "
        f"splat_bytes={res['splat_path'].stat().st_size}"
    )


if __name__ == "__main__":
    main()
