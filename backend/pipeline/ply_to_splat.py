from __future__ import annotations

from pathlib import Path
import struct
import numpy as np

SH_C0 = 0.28209479177387814

_DTYPE_MAP = {
    "char": ("b", 1),
    "int8": ("b", 1),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "int16": ("h", 2),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}


def _parse_ply_header(fp) -> tuple[int, list[tuple[str, str]], str, list[str]]:
    format_name = "binary_little_endian"
    vertex_count = 0
    props: list[tuple[str, str]] = []
    header_lines: list[str] = []
    in_vertex = False

    while True:
        line_bytes = fp.readline()
        if not line_bytes:
            raise ValueError("Unexpected EOF while reading PLY header")
        line = line_bytes.decode("ascii", errors="ignore").rstrip("\r\n")
        stripped = line.strip()
        if stripped == "end_header":
            break
        header_lines.append(line)
        parts = stripped.split()
        if not parts:
            continue
        if parts[0] == "format":
            format_name = parts[1]
        elif parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                vertex_count = int(parts[2])
        elif parts[0] == "property" and in_vertex and parts[1] != "list":
            props.append((parts[2], parts[1]))

    return vertex_count, props, format_name, header_lines


def _write_clean_ply(ply_path: Path, header_lines: list[str], kept_data: np.ndarray) -> None:
    new_header: list[str] = []
    replaced = False
    for line in header_lines:
        parts = line.strip().split()
        if not replaced and len(parts) >= 3 and parts[0] == "element" and parts[1] == "vertex":
            new_header.append(f"element vertex {len(kept_data)}")
            replaced = True
        else:
            new_header.append(line)
    header_bytes = ("\n".join(new_header) + "\nend_header\n").encode("ascii")
    tmp_path = ply_path.with_suffix(".ply.tmp")
    with open(tmp_path, "wb") as fp:
        fp.write(header_bytes)
        fp.write(np.ascontiguousarray(kept_data).tobytes())
    tmp_path.replace(ply_path)


def clean_and_convert_ply(ply_path: Path, splat_path: Path, clean_ply: bool = True) -> dict:
    """
    Filters ultra-transparent fog, needle spikes, and far spatial floaters from a standard
    3DGS binary PLY file, optionally rewrites the cleaned .ply in-place, and exports an
    importance-sorted 32-byte-per-splat .splat file along with geometry statistics.
    """
    with open(ply_path, "rb") as fp:
        count, props, fmt, header_lines = _parse_ply_header(fp)
        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format for .splat conversion: {fmt}")

        dtype_fields = []
        for name, ptype in props:
            if ptype not in _DTYPE_MAP:
                raise ValueError(f"Unsupported PLY property type: {ptype}")
            dtype_fields.append((name, "<" + _DTYPE_MAP[ptype][0]))

        rec_dtype = np.dtype(dtype_fields)
        data = np.frombuffer(fp.read(count * rec_dtype.itemsize), dtype=rec_dtype, count=count)

    if count == 0:
        splat_path.write_bytes(b"")
        return {
            "gaussian_count": 0,
            "pruned_floaters": 0,
            "bbox_min": [0, 0, 0],
            "bbox_max": [0, 0, 0],
        }

    x = data["x"].astype(np.float32)
    y = data["y"].astype(np.float32)
    z = data["z"].astype(np.float32)

    s0 = np.exp(np.clip(data["scale_0"].astype(np.float32), -12.0, 6.0))
    s1 = np.exp(np.clip(data["scale_1"].astype(np.float32), -12.0, 6.0))
    s2 = np.exp(np.clip(data["scale_2"].astype(np.float32), -12.0, 6.0))

    r0 = data["rot_0"].astype(np.float32)
    r1 = data["rot_1"].astype(np.float32)
    r2 = data["rot_2"].astype(np.float32)
    r3 = data["rot_3"].astype(np.float32)

    op_raw = data["opacity"].astype(np.float32)
    opacity = 1.0 / (1.0 + np.exp(-np.clip(op_raw, -15.0, 15.0)))

    finite_mask = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & np.isfinite(s0)
        & np.isfinite(s1)
        & np.isfinite(s2)
        & np.isfinite(r0)
        & np.isfinite(r1)
        & np.isfinite(r2)
        & np.isfinite(r3)
        & np.isfinite(opacity)
    )

    max_scale = np.maximum(np.maximum(s0, s1), s2)
    min_scale = np.minimum(np.minimum(s0, s1), s2)
    spike_mask = (max_scale > 0.55) | ((max_scale > 0.14) & ((max_scale / np.maximum(min_scale, 1e-6)) > 28.0))

    solid = finite_mask & (opacity > 0.15) & (~spike_mask)
    if np.any(solid):
        coords_solid = np.stack([x[solid], y[solid], z[solid]], axis=1)
    else:
        coords_solid = np.stack([x[finite_mask], y[finite_mask], z[finite_mask]], axis=1)

    if len(coords_solid) > 0:
        center = np.median(coords_solid, axis=0)
        dists_solid = np.linalg.norm(coords_solid - center, axis=1)
        max_radius = max(2.2, float(np.percentile(dists_solid, 96)) * 2.15)
        all_coords = np.stack([x, y, z], axis=1)
        spatial_ok = np.linalg.norm(all_coords - center, axis=1) <= max_radius
    else:
        spatial_ok = np.ones(count, dtype=bool)

    clean_mask = finite_mask & (opacity >= 0.025) & (~spike_mask) & spatial_ok
    min_keep = min(count, max(200, int(count * 0.35)))
    if int(np.sum(clean_mask)) >= min_keep:
        keep_mask = clean_mask
    else:
        keep_mask = finite_mask if int(np.sum(finite_mask)) > 0 else np.ones(count, dtype=bool)

    kept_count = int(np.sum(keep_mask))
    pruned_floaters = int(count - kept_count)

    if clean_ply and pruned_floaters > 0:
        _write_clean_ply(ply_path, header_lines, data[keep_mask])

    x = x[keep_mask]
    y = y[keep_mask]
    z = z[keep_mask]
    s0 = s0[keep_mask]
    s1 = s1[keep_mask]
    s2 = s2[keep_mask]
    r0 = r0[keep_mask]
    r1 = r1[keep_mask]
    r2 = r2[keep_mask]
    r3 = r3[keep_mask]
    opacity = opacity[keep_mask]

    rnorm = np.sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3) + 1e-12
    r0, r1, r2, r3 = r0 / rnorm, r1 / rnorm, r2 / rnorm, r3 / rnorm

    f0 = data["f_dc_0"].astype(np.float32)[keep_mask]
    f1 = data["f_dc_1"].astype(np.float32)[keep_mask]
    f2 = data["f_dc_2"].astype(np.float32)[keep_mask]
    red = np.clip((0.5 + SH_C0 * f0) * 255.0, 0.0, 255.0).astype(np.uint8)
    green = np.clip((0.5 + SH_C0 * f1) * 255.0, 0.0, 255.0).astype(np.uint8)
    blue = np.clip((0.5 + SH_C0 * f2) * 255.0, 0.0, 255.0).astype(np.uint8)
    alpha = np.clip(opacity * 255.0, 0.0, 255.0).astype(np.uint8)

    # Importance sort descending
    importance = opacity * (s0 * s1 * s2)
    order = np.argsort(-importance)

    out_dtype = np.dtype(
        [
            ("pos", "<f4", (3,)),
            ("scale", "<f4", (3,)),
            ("rgba", "u1", (4,)),
            ("rot", "u1", (4,)),
        ]
    )
    out = np.empty(kept_count, dtype=out_dtype)
    out["pos"][:, 0] = x[order]
    out["pos"][:, 1] = y[order]
    out["pos"][:, 2] = z[order]
    out["scale"][:, 0] = s0[order]
    out["scale"][:, 1] = s1[order]
    out["scale"][:, 2] = s2[order]
    out["rgba"][:, 0] = red[order]
    out["rgba"][:, 1] = green[order]
    out["rgba"][:, 2] = blue[order]
    out["rgba"][:, 3] = alpha[order]
    out["rot"][:, 0] = np.clip(r0[order] * 128.0 + 128.0, 0.0, 255.0).astype(np.uint8)
    out["rot"][:, 1] = np.clip(r1[order] * 128.0 + 128.0, 0.0, 255.0).astype(np.uint8)
    out["rot"][:, 2] = np.clip(r2[order] * 128.0 + 128.0, 0.0, 255.0).astype(np.uint8)
    out["rot"][:, 3] = np.clip(r3[order] * 128.0 + 128.0, 0.0, 255.0).astype(np.uint8)

    splat_path.write_bytes(out.tobytes())

    # Compute core bounding box (filtering ultra-low opacity outliers)
    solid_out = opacity > 0.15
    if np.any(solid_out):
        sx, sy, sz = x[solid_out], y[solid_out], z[solid_out]
    else:
        sx, sy, sz = x, y, z

    return {
        "gaussian_count": kept_count,
        "pruned_floaters": pruned_floaters,
        "bbox_min": [float(np.percentile(sx, 2)), float(np.percentile(sy, 2)), float(np.percentile(sz, 2))],
        "bbox_max": [float(np.percentile(sx, 98)), float(np.percentile(sy, 98)), float(np.percentile(sz, 98))],
    }


def convert_ply_to_splat(ply_path: Path, splat_path: Path) -> dict:
    return clean_and_convert_ply(ply_path, splat_path, clean_ply=True)
