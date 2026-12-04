from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Literal

from .ply_to_splat import convert_ply_to_splat

ROOT_DIR = Path(__file__).resolve().parents[2]
BRUSH_EXE = ROOT_DIR / "bin" / "brush" / "brush_app.exe"

STEP_RE = re.compile(r"(?:step|iter(?:ation)?)\s*[:=]?\s*(\d+)\s*/\s*(\d+)", re.IGNORECASE)
PSNR_RE = re.compile(r"psnr\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def run_brush_training(
    job_dir: Path,
    mode: Literal["fast", "ultra"] = "fast",
    remove_background: bool = True,
    version_num: int = 1,
    pose_engine_used: str = "pycolmap",
    progress_cb: Callable[[int, str, dict], None] | None = None,
) -> dict:
    """
    Runs Brush v0.3.0 headless 3DGS optimization on RTX 5060 via Vulkan/WebGPU,
    with tuned speed/precision hyperparameters and versioned output archiving.
    """
    if not BRUSH_EXE.exists():
        raise FileNotFoundError(f"未找到 Brush 引擎：{BRUSH_EXE}")

    dataset_dir = job_dir / "dataset"
    exports_dir = job_dir / "exports"
    if exports_dir.exists():
        shutil.rmtree(exports_dir)
    exports_dir.mkdir(parents=True, exist_ok=True)

    if remove_background:
        if pose_engine_used == "pycolmap":
            alpha_weight = "0.28"
        elif pose_engine_used == "vggt+ba":
            alpha_weight = "0.22"
        else:
            alpha_weight = "0.16"
    else:
        alpha_weight = "0.0"

    if mode == "fast":
        total_steps = 4500
        export_every = 2250
        max_splats = 360000
        refine_every = 100
        growth_stop = 3200
        max_res = 1024
        grad_thresh = "0.00004"
    else:
        total_steps = 9500
        export_every = 3200
        max_splats = 650000
        refine_every = 120
        growth_stop = 7000
        max_res = 1280
        grad_thresh = "0.00003"

    cmd = [
        str(BRUSH_EXE),
        str(dataset_dir),
        "--total-steps",
        str(total_steps),
        "--export-every",
        str(export_every),
        "--export-path",
        str(exports_dir),
        "--export-name",
        "step_{iter}.ply",
        "--max-splats",
        str(max_splats),
        "--refine-every",
        str(refine_every),
        "--growth-stop-iter",
        str(growth_stop),
        "--growth-grad-threshold",
        grad_thresh,
        "--ssim-weight",
        "0.25",
        "--max-resolution",
        str(max_res),
        "--sh-degree",
        "3",
        "--match-alpha-weight",
        alpha_weight,
    ]

    proc = subprocess.Popen(
        cmd,
        cwd=str(job_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    last_psnr: float | None = None
    last_preview_name: str | None = None
    logs: list[str] = []

    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line:
            continue
        logs.append(line)
        if len(logs) > 60:
            logs.pop(0)

        pct = None
        m_step = STEP_RE.search(line)
        if m_step:
            cur = int(m_step.group(1))
            tot = max(1, int(m_step.group(2)))
            pct = min(95, int((cur / tot) * 95))

        m_psnr = PSNR_RE.search(line)
        if m_psnr:
            last_psnr = float(m_psnr.group(1))

        ply_files = sorted(exports_dir.glob("step_*.ply"), key=lambda p: p.stat().st_mtime)
        if ply_files and ply_files[-1].name != last_preview_name:
            last_preview_name = ply_files[-1].name

        if progress_cb:
            extra = {
                "psnr": last_psnr,
                "latest_preview_ply_url": (
                    f"/jobs/{job_dir.name}/exports/{last_preview_name}"
                    if last_preview_name
                    else None
                ),
            }
            progress_cb(pct if pct is not None else 20, line[:110], extra)

    ret = proc.wait()
    if ret != 0:
        tail = "\n".join(logs[-12:])
        raise RuntimeError(f"Brush 3DGS 训练失败 (exit {ret}):\n{tail}")

    ply_candidates = sorted(exports_dir.glob("*.ply"), key=lambda p: p.stat().st_mtime)
    if not ply_candidates:
        raise RuntimeError("Brush 运行完成但未生成任何 .ply 模型文件")

    final_src_ply = ply_candidates[-1]
    final_ply = job_dir / "model.ply"
    final_splat = job_dir / "model.splat"
    shutil.copyfile(final_src_ply, final_ply)

    if progress_cb:
        progress_cb(97, "正在清洗悬浮噪点并生成轻量化 .splat 资产...", {"psnr": last_psnr})

    stats = convert_ply_to_splat(final_ply, final_splat)
    pruned_floaters = int(stats.get("pruned_floaters", 0))

    # Archive version snapshot under versions/v{N}/
    ver_dir = job_dir / "versions" / f"v{version_num}"
    ver_dir.mkdir(parents=True, exist_ok=True)
    ver_ply = ver_dir / "model.ply"
    ver_splat = ver_dir / "model.splat"
    shutil.copyfile(final_ply, ver_ply)
    shutil.copyfile(final_splat, ver_splat)
    cam_viz = job_dir / "cameras_viz.json"
    if cam_viz.exists():
        shutil.copyfile(cam_viz, ver_dir / "cameras_viz.json")

    if progress_cb:
        clean_note = f"，已清除 {pruned_floaters:,} 噪点" if pruned_floaters > 0 else ""
        progress_cb(
            100,
            f"v{version_num} 重建完成 ({stats['gaussian_count']:,} 个 3D 高斯{clean_note})",
            {"psnr": last_psnr, "gaussian_count": stats["gaussian_count"]},
        )

    return {
        "ply_path": final_ply,
        "splat_path": final_splat,
        "ver_ply_path": ver_ply,
        "ver_splat_path": ver_splat,
        "gaussian_count": stats["gaussian_count"],
        "pruned_floaters": pruned_floaters,
        "bbox_min": stats["bbox_min"],
        "bbox_max": stats["bbox_max"],
        "psnr": last_psnr,
        "total_steps": total_steps,
    }
