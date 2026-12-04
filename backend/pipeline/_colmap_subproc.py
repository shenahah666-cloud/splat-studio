from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pycolmap


def _write_png_safe(path: Path, arr: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError(f"无法编码 PNG: {path.name}")
    path.write_bytes(buf.tobytes())


def _write_foreground_masks(rgba_paths: list[Path], names: list[str], mask_dir: Path) -> None:
    mask_dir.mkdir(parents=True, exist_ok=True)
    kernel = np.ones((5, 5), dtype=np.uint8)
    for name, rp in zip(names, rgba_paths):
        with Image.open(rp) as im:
            arr = np.asarray(im.convert("RGBA"))
        alpha = (arr[:, :, 3] > 128).astype(np.uint8) * 255
        alpha = cv2.dilate(alpha, kernel, iterations=1)
        _write_png_safe(mask_dir / f"{name}.png", alpha)


def _umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Computes Sim(3) (scale, R, t) mapping dst ~= scale * (R @ src) + t."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    denom = float(np.mean(np.sum(xs ** 2, axis=1)))
    if denom < 1e-10:
        raise RuntimeError("相机基线过小，无法拟合 Sim(3) 对齐")
    cov = (xd.T @ xs) / float(len(src))
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R_u = U @ D @ Vt
    scale = float(np.trace(np.diag(S) @ D) / denom)
    if not np.isfinite(scale) or scale <= 1e-6:
        raise RuntimeError("Sim(3) 尺度退化")
    t_u = mu_d - scale * (R_u @ mu_s)
    return scale, R_u, t_u


def _run_sfm(cfg: dict) -> int:
    sfm_images = Path(cfg["sfm_images"])
    sfm_sparse = Path(cfg["sfm_sparse"])
    db_path = Path(cfg["db_path"])
    raw_names: list[str] = cfg["sfm_names"]
    rgba_paths = [Path(p) for p in cfg["rgba_paths"]]
    remove_background: bool = bool(cfg["remove_background"])
    min_required: int = int(cfg["min_required"])
    frame_batches: list[int] = [int(b) for b in cfg.get("frame_batches") or ([1] * len(raw_names))]
    out_npz = Path(cfg["out_npz"])
    out_json = Path(cfg["out_json"])

    name_to_idx = {name: idx for idx, name in enumerate(raw_names)}

    if remove_background and cfg.get("sfm_masks"):
        sfm_masks = Path(cfg["sfm_masks"])
        _write_foreground_masks(rgba_paths, raw_names, sfm_masks)
        reader_opts = pycolmap.ImageReaderOptions(camera_model="PINHOLE", mask_path=str(sfm_masks))
    else:
        reader_opts = pycolmap.ImageReaderOptions(camera_model="PINHOLE")

    extract_opts = pycolmap.FeatureExtractionOptions()
    extract_opts.max_image_size = 1600
    extract_opts.num_threads = 4
    extract_opts.sift.peak_threshold = 0.004
    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(sfm_images),
        camera_mode=pycolmap.CameraMode.PER_IMAGE,
        reader_options=reader_opts,
        extraction_options=extract_opts,
    )

    match_opts = pycolmap.FeatureMatchingOptions()
    match_opts.num_threads = 4
    pycolmap.match_exhaustive(database_path=str(db_path), matching_options=match_opts)

    reconstructions = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(sfm_images),
        output_path=str(sfm_sparse),
    )

    if not reconstructions:
        raise RuntimeError("pycolmap 未能成功重建有效视角（可能是转盘/手转物体或纯色反光表面）")

    best_rec = max(reconstructions.values(), key=lambda r: (r.num_reg_images(), r.num_points3D()))
    reg_count = best_rec.num_reg_images()
    if reg_count < min_required or best_rec.num_points3D() < 120:
        raise RuntimeError(
            f"pycolmap 仅注册 {reg_count}/{len(raw_names)} 张视角，未达到高精度门限"
        )

    reproj_err = round(float(best_rec.compute_mean_reprojection_error()), 3)

    rgba_arrays: list[np.ndarray] = []
    img_sizes_all: list[tuple[int, int]] = []
    for p in rgba_paths:
        with Image.open(p) as im:
            arr = np.array(im.convert("RGBA"))
        rgba_arrays.append(arr)
        img_sizes_all.append((arr.shape[1], arr.shape[0]))

    sfm_img_id_to_orig_idx: dict[int, int] = {}
    for img_id, img_obj in best_rec.images.items():
        if not img_obj.has_pose:
            continue
        orig_idx = name_to_idx.get(img_obj.name)
        if orig_idx is not None:
            sfm_img_id_to_orig_idx[img_id] = orig_idx

    ordered_pairs = sorted(sfm_img_id_to_orig_idx.items(), key=lambda kv: kv[1])

    # Per-batch registration gate: refuse partial SfM when a supplement batch fails to register
    batch_totals: dict[int, int] = {}
    batch_regs: dict[int, int] = {}
    for idx_b in range(len(raw_names)):
        b_num = frame_batches[idx_b] if idx_b < len(frame_batches) else 1
        batch_totals[b_num] = batch_totals.get(b_num, 0) + 1
    for _, orig_idx in ordered_pairs:
        b_num = frame_batches[orig_idx] if orig_idx < len(frame_batches) else 1
        batch_regs[b_num] = batch_regs.get(b_num, 0) + 1

    dropped_batches: list[str] = []
    for b_num, tot_b in sorted(batch_totals.items()):
        reg_b = batch_regs.get(b_num, 0)
        if reg_b < max(1, int(np.ceil(tot_b * 0.5))):
            dropped_batches.append(f"B{b_num}({reg_b}/{tot_b})")
    if dropped_batches:
        dropped_desc = "、".join(dropped_batches)
        raise RuntimeError(
            f"pycolmap 未能将补拍批次 {dropped_desc} 对齐到主模型，自动切换 VGGT 主体部位识别引擎"
        )

    reg_indices: list[int] = []
    extrinsics_list: list[np.ndarray] = []
    intrinsics_list: list[list[float]] = []
    used_sizes: list[list[int]] = []

    for img_id, orig_idx in ordered_pairs:
        img_obj = best_rec.images[img_id]
        cam_obj = best_rec.cameras[img_obj.camera_id]
        pose = img_obj.cam_from_world()
        R = np.asarray(pose.rotation.matrix(), dtype=np.float64)
        t = np.asarray(pose.translation, dtype=np.float64).reshape(3, 1)
        extrinsics_list.append(np.hstack([R, t]))
        intrinsics_list.append(
            [
                float(cam_obj.focal_length_x),
                float(cam_obj.focal_length_y),
                float(cam_obj.principal_point_x),
                float(cam_obj.principal_point_y),
            ]
        )
        reg_indices.append(orig_idx)
        w, h = img_sizes_all[orig_idx]
        used_sizes.append([w, h])

    fg_pts: list[np.ndarray] = []
    fg_rgb: list[np.ndarray] = []
    total_pts_3d = best_rec.num_points3D()

    for pt in best_rec.points3D.values():
        if remove_background:
            fg_votes = 0
            total_votes = 0
            for elem in pt.track.elements:
                orig_idx = sfm_img_id_to_orig_idx.get(elem.image_id)
                if orig_idx is None:
                    continue
                img_obj = best_rec.images[elem.image_id]
                xy = img_obj.point2D(elem.point2D_idx).xy
                arr = rgba_arrays[orig_idx]
                px = int(round(xy[0]))
                py = int(round(xy[1]))
                if 0 <= px < arr.shape[1] and 0 <= py < arr.shape[0]:
                    total_votes += 1
                    if arr[py, px, 3] > 128:
                        fg_votes += 1
            if total_votes == 0 or (fg_votes / total_votes) < 0.5:
                continue
        fg_pts.append(np.asarray(pt.xyz, dtype=np.float64))
        fg_rgb.append(np.asarray(pt.color, dtype=np.uint8))

    if remove_background and (len(fg_pts) < 60 or (total_pts_3d > 0 and len(fg_pts) / total_pts_3d < 0.08)):
        raise RuntimeError(
            f"pycolmap 检测到静止背景主导特征（前景点仅 {len(fg_pts)}/{total_pts_3d}），将切换至前景追踪引擎"
        )

    np.savez(
        out_npz,
        extrinsics=np.stack(extrinsics_list, axis=0),
        intrinsics=np.array(intrinsics_list, dtype=np.float64),
        pts=np.array(fg_pts, dtype=np.float64),
        rgb=np.array(fg_rgb, dtype=np.uint8),
    )
    out_json.write_text(
        json.dumps(
            {
                "ok": True,
                "reproj_error_px": reproj_err,
                "reg_indices": reg_indices,
                "used_sizes": used_sizes,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return 0


def _run_ba_refine(cfg: dict) -> int:
    vggt_data = np.load(cfg["vggt_npz"])
    extrinsics = np.asarray(vggt_data["extrinsics"], dtype=np.float64)
    intrinsics = np.asarray(vggt_data["intrinsics"], dtype=np.float64)
    pts = np.asarray(vggt_data["pts"], dtype=np.float64)
    rgb = np.asarray(vggt_data["rgb"], dtype=np.uint8)

    rgba_paths = [Path(p) for p in cfg["rgba_paths"]]
    img_names: list[str] = cfg["img_names"]
    ba_images = Path(cfg["ba_images"])
    ba_masks = Path(cfg["ba_masks"])
    ba_out = Path(cfg["ba_out"])
    db_path = Path(cfg["db_path"])
    out_npz = Path(cfg["out_npz"])
    out_json = Path(cfg["out_json"])

    ba_images.mkdir(parents=True, exist_ok=True)
    ba_masks.mkdir(parents=True, exist_ok=True)
    ba_out.mkdir(parents=True, exist_ok=True)

    kernel = np.ones((5, 5), dtype=np.uint8)
    for name, rp in zip(img_names, rgba_paths):
        with Image.open(rp) as im:
            arr = np.asarray(im.convert("RGBA"))
        alpha_f = arr[:, :, 3:4].astype(np.float32) / 255.0
        rgb_gray = (arr[:, :, :3].astype(np.float32) * alpha_f + 128.0 * (1.0 - alpha_f)).astype(np.uint8)
        bgr_gray = cv2.cvtColor(rgb_gray, cv2.COLOR_RGB2BGR)
        _write_png_safe(ba_images / name, bgr_gray)

        mask = cv2.dilate((arr[:, :, 3] > 128).astype(np.uint8) * 255, kernel, iterations=1)
        _write_png_safe(ba_masks / f"{name}.png", mask)

    ro = pycolmap.ImageReaderOptions(camera_model="PINHOLE", mask_path=str(ba_masks))
    eo = pycolmap.FeatureExtractionOptions()
    eo.max_image_size = 1600
    eo.num_threads = 4
    eo.sift.peak_threshold = 0.004
    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(ba_images),
        camera_mode=pycolmap.CameraMode.PER_IMAGE,
        reader_options=ro,
        extraction_options=eo,
    )

    mo = pycolmap.FeatureMatchingOptions()
    mo.num_threads = 4
    pycolmap.match_exhaustive(database_path=str(db_path), matching_options=mo)

    name_to_idx = {name: idx for idx, name in enumerate(img_names)}
    clean_rec = pycolmap.Reconstruction()
    with pycolmap.Database.open(str(db_path)) as db:
        db_cams = {c.camera_id: c for c in db.read_all_cameras()}
        db_imgs = db.read_all_images()

    for db_im in db_imgs:
        idx = name_to_idx[db_im.name]
        c = db_cams[db_im.camera_id]
        c.params = np.asarray(intrinsics[idx], dtype=np.float64)
        clean_rec.add_camera(c)

        rig = pycolmap.Rig(rig_id=c.camera_id)
        rig.add_ref_sensor(c.sensor_id)
        clean_rec.add_rig(rig)

        R_b = extrinsics[idx, :3, :3]
        t_b = extrinsics[idx, :3, 3]
        v_pose = pycolmap.Rigid3d(pycolmap.Rotation3d(R_b), t_b)
        fr = pycolmap.Frame(frame_id=db_im.image_id, rig_id=c.camera_id, rig_from_world=v_pose)
        fr.add_data_id(pycolmap.data_t(c.sensor_id, db_im.image_id))
        clean_rec.add_frame(fr)

        ni = pycolmap.Image(image_id=db_im.image_id, name=db_im.name, camera_id=c.camera_id)
        ni.frame_id = db_im.image_id
        clean_rec.add_image(ni)

    tri_rec = pycolmap.triangulate_points(clean_rec, str(db_path), str(ba_images), str(ba_out))
    ba_opts = pycolmap.BundleAdjustmentOptions()
    ba_opts.refine_focal_length = False
    ba_opts.refine_principal_point = False
    ba_opts.refine_extra_params = False
    pycolmap.bundle_adjustment(tri_rec, ba_opts)

    if tri_rec.num_points3D() < 80:
        raise RuntimeError(f"前景 SIFT 三角化点数不足 ({tri_rec.num_points3D()})")

    reproj_err = float(tri_rec.compute_mean_reprojection_error())
    if not np.isfinite(reproj_err) or reproj_err >= 2.5:
        raise RuntimeError(f"BA 重投影误差过高 ({reproj_err:.3f}px)")

    by_name = {im.name: im for im in tri_rec.images.values()}
    refined_idxs = [
        idx for idx, n in enumerate(img_names)
        if n in by_name and by_name[n].num_points3D >= 15
    ]
    if len(refined_idxs) < 4:
        raise RuntimeError(f"有效 BA 观测视角不足 ({len(refined_idxs)})")

    sparse_idxs = [idx for idx in range(len(img_names)) if idx not in set(refined_idxs)]

    C_before = np.array(
        [-extrinsics[i, :3, :3].T @ extrinsics[i, :3, 3] for i in range(len(img_names))],
        dtype=np.float64,
    )
    C_after_ref = np.array(
        [
            -np.asarray(by_name[img_names[i]].cam_from_world().rotation.matrix(), dtype=np.float64).T
            @ np.asarray(by_name[img_names[i]].cam_from_world().translation, dtype=np.float64)
            for i in refined_idxs
        ],
        dtype=np.float64,
    )

    scale, R_u, t_u = _umeyama_sim3(C_before[refined_idxs], C_after_ref)

    out_extrinsics = np.zeros_like(extrinsics)
    for i in refined_idxs:
        pose = by_name[img_names[i]].cam_from_world()
        R_a = np.asarray(pose.rotation.matrix(), dtype=np.float64)
        t_a = np.asarray(pose.translation, dtype=np.float64).reshape(3, 1)
        out_extrinsics[i] = np.hstack([R_a, t_a])

    for i in sparse_idxs:
        C_new = scale * (R_u @ C_before[i]) + t_u
        R_new = extrinsics[i, :3, :3] @ R_u.T
        t_new = -R_new @ C_new
        out_extrinsics[i] = np.hstack([R_new, t_new.reshape(3, 1)])

    pts_vggt_aligned = scale * (pts @ R_u.T) + t_u
    if len(pts_vggt_aligned) > 45000:
        stride = max(1, len(pts_vggt_aligned) // 45000)
        pts_sub = pts_vggt_aligned[::stride]
        rgb_sub = rgb[::stride]
    else:
        pts_sub = pts_vggt_aligned
        rgb_sub = rgb

    # Filter Sim(3)-aligned dense VGGT points against exact post-BA view silhouettes
    if len(pts_sub) > 0 and len(refined_idxs) > 0:
        sample_step = max(1, len(refined_idxs) // 8)
        check_idxs = refined_idxs[::sample_step][:8]
        seen_count = np.zeros(len(pts_sub), dtype=np.int32)
        fg_hits = np.zeros(len(pts_sub), dtype=np.int32)
        for v_idx in check_idxs:
            with Image.open(rgba_paths[v_idx]) as im:
                alpha = np.asarray(im.convert("RGBA"))[:, :, 3]
            h, w = alpha.shape
            fx, fy, cx, cy = intrinsics[v_idx]
            R_v = out_extrinsics[v_idx, :3, :3]
            t_v = out_extrinsics[v_idx, :3, 3]
            pc = (R_v @ pts_sub.T).T + t_v
            z_safe = np.where(pc[:, 2] > 0.05, pc[:, 2], 1.0)
            u = fx * pc[:, 0] / z_safe + cx
            v = fy * pc[:, 1] / z_safe + cy
            in_box = (pc[:, 2] > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            if np.any(in_box):
                seen_count[in_box] += 1
                ui = u[in_box].astype(np.int32)
                vi = v[in_box].astype(np.int32)
                fg_hits[in_box] += (alpha[vi, ui] > 64).astype(np.int32)
        keep_mask = (seen_count > 0) & ((fg_hits / np.maximum(seen_count, 1)) >= 0.5)
        if int(np.sum(keep_mask)) >= 1000:
            pts_vggt_clean = pts_sub[keep_mask]
            rgb_vggt_clean = rgb_sub[keep_mask]
        else:
            pts_vggt_clean = pts_sub
            rgb_vggt_clean = rgb_sub
    else:
        pts_vggt_clean = pts_sub
        rgb_vggt_clean = rgb_sub

    pts_ba = np.array([pt.xyz for pt in tri_rec.points3D.values()], dtype=np.float64)
    rgb_ba = np.array([pt.color for pt in tri_rec.points3D.values()], dtype=np.uint8)
    if len(pts_ba) > 0:
        pts_merged = np.concatenate([pts_ba, pts_vggt_clean], axis=0)
        rgb_merged = np.concatenate([rgb_ba, rgb_vggt_clean], axis=0)
    else:
        pts_merged = pts_vggt_clean
        rgb_merged = rgb_vggt_clean

    np.savez(
        out_npz,
        extrinsics=out_extrinsics,
        intrinsics=intrinsics,
        pts=pts_merged,
        rgb=rgb_merged,
    )
    out_json.write_text(
        json.dumps(
            {
                "ok": True,
                "reproj_error_px": round(reproj_err, 3),
                "refined_count": len(refined_idxs),
                "refined_idxs": refined_idxs,
                "ba_points3d": int(len(pts_ba)),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print(json.dumps({"ok": False, "error": "missing config path"}, ensure_ascii=False))
        return 2

    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    mode = cfg.get("mode", "sfm")
    if mode == "ba_refine":
        return _run_ba_refine(cfg)
    return _run_sfm(cfg)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        if len(sys.argv) >= 2:
            try:
                cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
                Path(cfg["out_json"]).write_text(
                    json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False),
                    encoding="utf-8",
                )
            except Exception:
                pass
        print(f"PYCOLMAP_ERR: {exc}", file=sys.stderr)
        raise SystemExit(1)
