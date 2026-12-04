from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import torch

from pipeline.geometry import estimate_geometry_and_write_colmap
from pipeline.ingest import ingest_inputs
from pipeline.masking import harmonize_batch_exposure, mask_frames
from pipeline.trainer import BRUSH_EXE, run_brush_training

ROOT_DIR = Path(__file__).resolve().parent.parent
JOBS_DIR = ROOT_DIR / "workspace" / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="SplatStudio 3DGS API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/jobs", StaticFiles(directory=str(JOBS_DIR)), name="jobs")

_GPU_LOCK = threading.Lock()
_JOBS: dict[str, dict] = {}


def _migrate_job_compat(job: dict) -> dict:
    """Ensures older jobs created in v1 work seamlessly with v2 versioned UI."""
    job.setdefault("pose_engine", "vggt")
    job.setdefault("pose_engine_used", "vggt")
    job.setdefault("reproj_error_px", None)
    job.setdefault("coverage", None)
    job.setdefault("batch_count", 1)

    if job.get("qa") and isinstance(job["qa"].get("frames"), list):
        for idx, f in enumerate(job["qa"]["frames"]):
            f.setdefault("frame_id", f"legacy_{idx:03d}")
            f.setdefault("batch", 1)
            f.setdefault("enabled", True)

    if "versions" not in job:
        if job.get("status") == "completed" and job.get("ply_url"):
            job["versions"] = [
                {
                    "version": 1,
                    "mode": job.get("mode", "fast"),
                    "pose_engine_used": job.get("pose_engine_used", "vggt"),
                    "reproj_error_px": job.get("reproj_error_px"),
                    "frame_count": job.get("qa", {}).get("kept_count", 0) if job.get("qa") else 0,
                    "gaussian_count": job.get("gaussian_count", 0),
                    "psnr": job.get("psnr"),
                    "elapsed_sec": job.get("elapsed_sec", 0),
                    "ply_url": job["ply_url"],
                    "splat_url": job.get("splat_url"),
                    "cameras_url": job.get("cameras_url"),
                    "ply_size_mb": job.get("ply_size_mb"),
                    "splat_size_mb": job.get("splat_size_mb"),
                    "bbox_min": job.get("bbox_min"),
                    "bbox_max": job.get("bbox_max"),
                    "created_at": job.get("created_at", time.time()),
                }
            ]
        else:
            job["versions"] = []
    return job


def _load_existing_jobs():
    for d in sorted(JOBS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        meta_file = d / "job_meta.json"
        if meta_file.exists():
            try:
                data = _migrate_job_compat(json.loads(meta_file.read_text(encoding="utf-8")))
                if data.get("status") == "running":
                    data["status"] = "failed"
                    data["stage"] = "failed"
                    data["stage_label"] = "上次任务被中断"
                    data["message"] = "后端服务重启或曾意外中断，可点击“当前视角重精雕”继续（历史版本已保留）"
                    meta_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                _JOBS[data["job_id"]] = data
            except Exception:
                pass


_load_existing_jobs()


def _persist_job(job: dict):
    job_dir = JOBS_DIR / job["job_id"]
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "job_meta.json").write_text(
        json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _run_pipeline_worker(
    job_id: str,
    new_input_paths: list[Path] | None,
    mode: Literal["fast", "ultra"],
    remove_background: bool,
    pose_engine: Literal["auto", "colmap", "vggt"],
    is_append: bool = False,
):
    job = _JOBS[job_id]
    job_dir = JOBS_DIR / job_id
    masked_pool_dir = job_dir / "masked_pool"
    masked_pool_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def update(stage: str, stage_label: str, progress: int, message: str, extra: dict | None = None):
        job["stage"] = stage
        job["stage_label"] = stage_label
        job["progress"] = progress
        job["message"] = message
        job["elapsed_sec"] = round(time.time() - started, 1)
        if extra:
            for k, v in extra.items():
                if v is not None:
                    job[k] = v
        _persist_job(job)

    with _GPU_LOCK:
        try:
            # Stage 1 & 2: Ingest & Mask new files (if any)
            if new_input_paths:
                batch_num = int(job.get("batch_count", 1))
                update("ingest", "1/5 智能去糊挑帧", 6, f"正在评估第 {batch_num} 批补拍素材锐度...")
                max_new = 18 if (is_append and mode == "fast") else 24 if is_append else None
                qa_new = ingest_inputs(
                    new_input_paths,
                    job_dir,
                    mode=mode,
                    batch_num=batch_num,
                    max_new_frames=max_new,
                )
                new_raw_paths = qa_new.pop("raw_paths")

                update("masking", "2/5 发丝级主体分割", 20, f"正在抠取第 {batch_num} 批新增视角主体...")

                def mask_cb(pct: int, msg: str):
                    update("masking", "2/5 发丝级主体分割", 20 + int(pct * 0.14), msg)

                temp_dataset_imgs = mask_frames(
                    new_raw_paths,
                    job_dir,
                    remove_background=remove_background,
                    ultra=(mode == "ultra"),
                    progress_cb=mask_cb,
                )
                # Archive masked PNGs into masked_pool/ so future rebuilds/deletes never lose files
                for idx, p in enumerate(temp_dataset_imgs):
                    pool_dest = masked_pool_dir / p.name
                    shutil.copyfile(p, pool_dest)
                    qa_new["frames"][idx]["masked_url"] = f"/jobs/{job_id}/masked_pool/{p.name}"

                if job.get("qa") is None:
                    job["qa"] = qa_new
                else:
                    old_qa = job["qa"]
                    merged_frames = old_qa["frames"] + qa_new["frames"]
                    # Cap total active frames at 42 by retaining sharpest frames if exceeded
                    enabled_frames = [f for f in merged_frames if f.get("enabled", True)]
                    if len(enabled_frames) > 42:
                        enabled_sorted = sorted(enabled_frames, key=lambda f: f["sharpness"])
                        drop_count = len(enabled_frames) - 42
                        drop_ids = {f["frame_id"] for f in enabled_sorted[:drop_count]}
                        for f in merged_frames:
                            if f["frame_id"] in drop_ids:
                                f["enabled"] = False
                    for i, f in enumerate(merged_frames):
                        f["index"] = i
                    old_qa["frames"] = merged_frames
                    old_qa["total_input"] += qa_new["total_input"]
                    old_qa["rejected_count"] += qa_new["rejected_count"]
                    old_qa["kept_count"] = sum(1 for f in merged_frames if f.get("enabled", True))
                _persist_job(job)

            # Collect currently enabled frames from the project asset pool
            active_frames = [f for f in job["qa"]["frames"] if f.get("enabled", True)]
            if len(active_frames) < 2:
                raise RuntimeError("当前可用视角少于 2 张，请追加补拍照片后再重建")

            raw_paths = [job_dir / "raw_frames" / f["filename"] for f in active_frames]
            pool_rgba_paths: list[Path] = []
            need_remask: list[tuple[int, Path]] = []

            for i, f in enumerate(active_frames):
                png_name = f"{Path(f['filename']).stem}.png"
                pool_png = masked_pool_dir / png_name
                legacy_png = job_dir / "dataset" / "images" / png_name
                if pool_png.exists():
                    pool_rgba_paths.append(pool_png)
                elif legacy_png.exists():
                    shutil.copyfile(legacy_png, pool_png)
                    pool_rgba_paths.append(pool_png)
                else:
                    need_remask.append((i, raw_paths[i]))
                    pool_rgba_paths.append(pool_png)

            if need_remask:
                update("masking", "2/5 发丝级主体分割", 28, "正在补全缺失帧掩码...")
                remasked = mask_frames(
                    [p for _, p in need_remask],
                    job_dir,
                    remove_background=remove_background,
                    ultra=(mode == "ultra"),
                )
                for (orig_i, _), p in zip(need_remask, remasked):
                    shutil.copyfile(p, pool_rgba_paths[orig_i])

            active_batches = [int(f.get("batch", 1)) for f in active_frames]
            rgba_paths = harmonize_batch_exposure(
                pool_rgba_paths, active_batches, job_dir / "dataset" / "images"
            )

            # Stage 3: Dual-Engine Pose & Geometry Alignment
            update(
                "geometry",
                "3/5 亚像素几何对齐",
                36,
                f"正在对齐 {len(raw_paths)} 个视角（模式: {pose_engine}）...",
            )

            def geom_cb(pct: int, msg: str):
                update("geometry", "3/5 亚像素几何对齐", 36 + int(pct * 0.22), msg)

            geom_info = estimate_geometry_and_write_colmap(
                raw_paths,
                rgba_paths,
                job_dir,
                remove_background=remove_background,
                pose_engine=pose_engine,
                progress_cb=geom_cb,
                frame_batches=active_batches,
            )
            registered_indices = geom_info.get("registered_indices", list(range(len(active_frames))))
            view_part_labels = geom_info.get("view_part_labels", [])
            reg_label_map = {
                int(idx): (view_part_labels[k] if k < len(view_part_labels) else "")
                for k, idx in enumerate(registered_indices)
            }
            outlier_tag = "位姿偏离" if str(geom_info.get("pose_engine_used", "")).startswith("vggt") else "未对齐"
            for i, f in enumerate(active_frames):
                is_reg = i in reg_label_map
                f["registered"] = is_reg
                f["part_label"] = reg_label_map[i] if is_reg else outlier_tag
            for f in job["qa"]["frames"]:
                if not f.get("enabled", True):
                    f["registered"] = False

            job["cameras_url"] = f"/jobs/{job_id}/cameras_viz.json"
            job["initial_points"] = geom_info["initial_points"]
            job["pose_engine_used"] = geom_info["pose_engine_used"]
            job["reproj_error_px"] = geom_info["reproj_error_px"]
            job["coverage"] = geom_info["coverage"]

            # Stage 4: Brush High-Precision 3DGS Optimization
            version_num = len(job.get("versions", [])) + 1
            update(
                "training",
                f"4/5 高精 3DGS 重建 (v{version_num})",
                60,
                f"正在 RTX 5060 上精雕 v{version_num}（{geom_info['pose_engine_used']} 位姿）...",
            )

            def train_cb(pct: int, msg: str, extra: dict):
                update(
                    "training",
                    f"4/5 高精 3DGS 重建 (v{version_num})",
                    60 + int(pct * 0.38),
                    msg,
                    extra,
                )

            train_info = run_brush_training(
                job_dir,
                mode=mode,
                remove_background=remove_background,
                version_num=version_num,
                pose_engine_used=geom_info["pose_engine_used"],
                progress_cb=train_cb,
            )

            # Stage 5: Record Version Snapshot & Complete
            ply_mb = round(train_info["ply_path"].stat().st_size / (1024 * 1024), 2)
            splat_mb = round(train_info["splat_path"].stat().st_size / (1024 * 1024), 2)
            elapsed_total = round(time.time() - started, 1)

            aligned_views = int(geom_info.get("view_count", len(raw_paths)))
            ver_entry = {
                "version": version_num,
                "mode": mode,
                "pose_engine_used": geom_info["pose_engine_used"],
                "reproj_error_px": geom_info["reproj_error_px"],
                "frame_count": aligned_views,
                "gaussian_count": train_info["gaussian_count"],
                "pruned_floaters": train_info.get("pruned_floaters", 0),
                "psnr": train_info["psnr"],
                "elapsed_sec": elapsed_total,
                "ply_url": f"/jobs/{job_id}/versions/v{version_num}/model.ply",
                "splat_url": f"/jobs/{job_id}/versions/v{version_num}/model.splat",
                "cameras_url": f"/jobs/{job_id}/versions/v{version_num}/cameras_viz.json",
                "ply_size_mb": ply_mb,
                "splat_size_mb": splat_mb,
                "bbox_min": train_info["bbox_min"],
                "bbox_max": train_info["bbox_max"],
                "created_at": time.time(),
            }
            job.setdefault("versions", []).append(ver_entry)
            job["status"] = "completed"
            job["ply_url"] = ver_entry["ply_url"]
            job["splat_url"] = ver_entry["splat_url"]
            job["cameras_url"] = ver_entry["cameras_url"]
            job["ply_size_mb"] = ply_mb
            job["splat_size_mb"] = splat_mb
            job["pruned_floaters"] = train_info.get("pruned_floaters", 0)

            update(
                "completed",
                f"5/5 v{version_num} 重建完成",
                100,
                f"v{version_num} 完成！对齐 {aligned_views}/{len(raw_paths)} 视角 · {train_info['gaussian_count']:,} 高斯 ({geom_info['pose_engine_used']})",
                {
                    "gaussian_count": train_info["gaussian_count"],
                    "pruned_floaters": train_info.get("pruned_floaters", 0),
                    "psnr": train_info["psnr"],
                    "bbox_min": train_info["bbox_min"],
                    "bbox_max": train_info["bbox_max"],
                },
            )
        except Exception as exc:
            job["status"] = "failed"
            job["error"] = str(exc)
            update("failed", "重建失败", job.get("progress", 0), f"错误：{exc}")


@app.get("/api/health")
def health():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
    try:
        import pycolmap  # noqa: F401
        pycolmap_ready = True
    except Exception:
        pycolmap_ready = False

    return {
        "ok": True,
        "cuda": torch.cuda.is_available(),
        "gpu": gpu_name,
        "compute_capability": f"sm_{cap[0]}{cap[1]}" if cap else None,
        "torch": torch.__version__,
        "brush_ready": BRUSH_EXE.exists(),
        "pycolmap_ready": pycolmap_ready,
    }


@app.get("/api/jobs")
def list_jobs():
    items = sorted(_JOBS.values(), key=lambda j: j.get("created_at", 0), reverse=True)
    return {"jobs": items}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


class RenameJobBody(BaseModel):
    name: str


class BulkFramesBody(BaseModel):
    action: Literal["enable_all", "disable_outliers"]


@app.patch("/api/jobs/{job_id}")
def rename_job(job_id: str, body: RenameJobBody):
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="模型项目不存在")
    cleaned = body.name.strip()[:40]
    if not cleaned:
        raise HTTPException(status_code=400, detail="项目名称不能为空")
    job["name"] = cleaned
    _persist_job(job)
    return {"job": job}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="模型项目不存在")
    if job.get("status") == "running":
        raise HTTPException(status_code=409, detail="当前项目正在重建中，暂不可删除")
    job_dir = JOBS_DIR / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    _JOBS.pop(job_id, None)
    return {"ok": True, "job_id": job_id}


def _safe_upload_filename(idx: int, orig_filename: str | None, prefix: str = "upload") -> str:
    """Produces an ASCII-only filename on disk so OpenCV/COLMAP/Brush never hit Windows CJK path bugs."""
    suffix = Path(orig_filename or "").suffix.lower()
    if (
        len(suffix) >= 2
        and len(suffix) <= 10
        and suffix.startswith(".")
        and suffix[1:].isascii()
        and suffix[1:].isalnum()
    ):
        safe_ext = suffix
    else:
        safe_ext = ".bin"
    return f"{idx:03d}_{prefix}{safe_ext}"


@app.post("/api/jobs")
async def create_job(
    files: list[UploadFile] = File(...),
    mode: Literal["fast", "ultra"] = Form("fast"),
    remove_background: bool = Form(True),
    pose_engine: Literal["auto", "colmap", "vggt"] = Form("auto"),
    name: str = Form("未命名 3D 模型"),
):
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传 2 张图片或 1 段视频")

    job_id = f"job_{time.strftime('%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}"
    job_dir = JOBS_DIR / job_id
    uploads_dir = job_dir / "uploads" / "b1"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for idx, f in enumerate(files):
        dest = uploads_dir / _safe_upload_filename(idx, f.filename, prefix="upload")
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved_paths.append(dest)

    job = {
        "job_id": job_id,
        "name": name.strip() or f"3D模型_{job_id[-5:]}",
        "mode": mode,
        "remove_background": remove_background,
        "pose_engine": pose_engine,
        "pose_engine_used": None,
        "reproj_error_px": None,
        "coverage": None,
        "batch_count": 1,
        "versions": [],
        "status": "running",
        "stage": "queued",
        "stage_label": "排队准备中",
        "progress": 2,
        "message": "文件已接收，等待 GPU 管线启动...",
        "created_at": time.time(),
        "elapsed_sec": 0.0,
        "qa": None,
        "gaussian_count": 0,
        "psnr": None,
        "cameras_url": None,
        "ply_url": None,
        "splat_url": None,
        "latest_preview_ply_url": None,
        "error": None,
    }
    _JOBS[job_id] = job
    _persist_job(job)

    t = threading.Thread(
        target=_run_pipeline_worker,
        args=(job_id, saved_paths, mode, remove_background, pose_engine, False),
        daemon=True,
    )
    t.start()

    return {"job_id": job_id, "job": job}


@app.post("/api/jobs/{job_id}/append")
async def append_to_job(
    job_id: str,
    files: list[UploadFile] = File(...),
    mode: Literal["fast", "ultra"] = Form("fast"),
    remove_background: bool = Form(True),
    pose_engine: Literal["auto", "colmap", "vggt"] = Form("auto"),
):
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="模型项目不存在")
    if job.get("status") == "running":
        raise HTTPException(status_code=409, detail="当前项目正在重建中，请稍候完成后再追加")
    if not files:
        raise HTTPException(status_code=400, detail="请选择要追加的图片或视频")

    next_batch = int(job.get("batch_count", 1)) + 1
    job_dir = JOBS_DIR / job_id
    uploads_dir = job_dir / "uploads" / f"b{next_batch}"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for idx, f in enumerate(files):
        dest = uploads_dir / _safe_upload_filename(idx, f.filename, prefix="append")
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved_paths.append(dest)

    job["batch_count"] = next_batch
    job["mode"] = mode
    job["remove_background"] = remove_background
    job["pose_engine"] = pose_engine
    job["status"] = "running"
    job["stage"] = "queued"
    job["stage_label"] = "准备追加补全"
    job["progress"] = 3
    job["message"] = f"已追加 {len(saved_paths)} 个新素材，准备合并重建..."
    job["error"] = None
    _persist_job(job)

    t = threading.Thread(
        target=_run_pipeline_worker,
        args=(job_id, saved_paths, mode, remove_background, pose_engine, True),
        daemon=True,
    )
    t.start()

    return {"job_id": job_id, "job": job}


@app.delete("/api/jobs/{job_id}/frames/{frame_id}")
def toggle_or_remove_frame(job_id: str, frame_id: str):
    job = _JOBS.get(job_id)
    if not job or not job.get("qa"):
        raise HTTPException(status_code=404, detail="项目或素材列表不存在")
    if job.get("status") == "running":
        raise HTTPException(status_code=409, detail="重建进行中，暂不可删除帧")

    frames = job["qa"]["frames"]
    target = next((f for f in frames if f.get("frame_id") == frame_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="找不到指定视角")

    enabled_count = sum(1 for f in frames if f.get("enabled", True))
    if target.get("enabled", True) and enabled_count <= 2:
        raise HTTPException(status_code=400, detail="至少保留 2 个视角才能进行 3D 重建")

    target["enabled"] = not target.get("enabled", True)
    job["qa"]["kept_count"] = sum(1 for f in frames if f.get("enabled", True))
    _persist_job(job)
    return {"job": job}


@app.post("/api/jobs/{job_id}/frames/bulk")
def bulk_update_frames(job_id: str, body: BulkFramesBody):
    job = _JOBS.get(job_id)
    if not job or not job.get("qa"):
        raise HTTPException(status_code=404, detail="项目或素材列表不存在")
    if job.get("status") == "running":
        raise HTTPException(status_code=409, detail="重建进行中，暂不可批量调整")

    frames = job["qa"]["frames"]
    if body.action == "enable_all":
        for f in frames:
            f["enabled"] = True
    elif body.action == "disable_outliers":
        candidates = [f for f in frames if f.get("enabled", True) and f.get("registered") is False]
        enabled_total = sum(1 for f in frames if f.get("enabled", True))
        can_disable = max(0, enabled_total - 2)
        for f in candidates[:can_disable]:
            f["enabled"] = False

    job["qa"]["kept_count"] = sum(1 for f in frames if f.get("enabled", True))
    _persist_job(job)
    return {"job": job}


@app.post("/api/jobs/{job_id}/rebuild")
def rebuild_job(
    job_id: str,
    mode: Literal["fast", "ultra"] = Form("ultra"),
    remove_background: bool = Form(True),
    pose_engine: Literal["auto", "colmap", "vggt"] = Form("auto"),
):
    job = _JOBS.get(job_id)
    if not job or not job.get("qa"):
        raise HTTPException(status_code=404, detail="项目不存在")
    if job.get("status") == "running":
        raise HTTPException(status_code=409, detail="当前项目正在重建中")

    job["mode"] = mode
    job["remove_background"] = remove_background
    job["pose_engine"] = pose_engine
    job["status"] = "running"
    job["stage"] = "queued"
    job["stage_label"] = "准备重新精雕"
    job["progress"] = 5
    job["message"] = "正在使用当前精选视角重新执行高精度建模..."
    job["error"] = None
    _persist_job(job)

    t = threading.Thread(
        target=_run_pipeline_worker,
        args=(job_id, None, mode, remove_background, pose_engine, False),
        daemon=True,
    )
    t.start()

    return {"job_id": job_id, "job": job}


@app.get("/api/jobs/{job_id}/download/{fmt}")
def download_model(
    job_id: str,
    fmt: Literal["ply", "splat"],
    version: int | None = Query(default=None),
):
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="模型尚未就绪")

    if version is not None:
        file_path = JOBS_DIR / job_id / "versions" / f"v{version}" / f"model.{fmt}"
        if not file_path.exists():
            file_path = JOBS_DIR / job_id / f"model.{fmt}"
    else:
        file_path = JOBS_DIR / job_id / f"model.{fmt}"

    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"找不到 .{fmt} 文件")

    safe_name = "".join(c for c in job["name"] if c.isalnum() or c in ("-", "_", " ")).strip() or job_id
    suffix = f"_v{version}" if version is not None else ""
    return FileResponse(
        path=str(file_path),
        media_type="application/octet-stream",
        filename=f"{safe_name}{suffix}.{fmt}",
    )
