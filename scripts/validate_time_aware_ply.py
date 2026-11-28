from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_PLY = Path(
    r"D:\zra\PROJECTS\Github\4C4D\data\SplatROM\ISH822_aria_inspecting_3ab0"
    r"\diagnostics\time_aware_cloud_full_v1\time_aware_cloud_pilot.ply"
)
MAX_FRAME_INDEX = 296
TIME_SCALE = (MAX_FRAME_INDEX + 1.0) / 10.0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the full time-aware SplatROM PLY with the same plyfile "
            "reader used by 4C4D's fetchPly()."
        )
    )
    parser.add_argument("--ply", type=Path, default=DEFAULT_PLY)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    try:
        from plyfile import PlyData
    except ImportError:
        print("ERROR: 'plyfile' is not installed in this Python environment.")
        print("Install it with:")
        print('  python -m pip install "plyfile==0.8.1"')
        return 2

    ply_path = args.ply.expanduser().resolve()
    if not ply_path.is_file():
        print(f"ERROR: PLY file not found: {ply_path}")
        return 2

    print(f"Reading PLY: {ply_path}")
    ply = PlyData.read(str(ply_path))
    elements_by_name = {element.name: element for element in ply.elements}
    if "vertex" not in elements_by_name:
        raise ValueError("PLY has no 'vertex' element")

    vertex = elements_by_name["vertex"]
    names = [prop.name for prop in vertex.properties]
    required = ["x", "y", "z", "red", "green", "blue", "time"]
    missing = [name for name in required if name not in names]
    if missing:
        raise ValueError(f"Missing required vertex properties: {missing}; found {names}")

    # Mirror the extraction performed by 4C4D's fetchPly().
    xyz = np.column_stack((vertex["x"], vertex["y"], vertex["z"])).astype(np.float64)
    rgb_raw = np.column_stack((vertex["red"], vertex["green"], vertex["blue"]))
    colors = rgb_raw.astype(np.float64) / 255.0
    point_time = np.asarray(vertex["time"], dtype=np.float64)[:, None]

    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"Unexpected xyz shape: {xyz.shape}")
    if colors.shape != xyz.shape:
        raise ValueError(f"Color shape {colors.shape} does not match xyz {xyz.shape}")
    if point_time.shape != (len(xyz), 1):
        raise ValueError(f"4C4D time array shape should be (N,1), got {point_time.shape}")
    if len(xyz) == 0:
        raise ValueError("PLY contains zero vertices")

    finite_xyz = bool(np.isfinite(xyz).all())
    finite_colors = bool(np.isfinite(colors).all())
    finite_time = bool(np.isfinite(point_time).all())
    if not (finite_xyz and finite_colors and finite_time):
        raise ValueError("Non-finite xyz, color, or time values detected")
    if np.any(colors < 0.0) or np.any(colors > 1.0):
        raise ValueError("RGB values are outside the [0,1] range after /255")

    t = point_time[:, 0]
    frame_index = np.rint(t * TIME_SCALE).astype(np.int32)
    reconstructed_t = frame_index.astype(np.float64) / TIME_SCALE
    max_time_mapping_error = float(np.max(np.abs(t - reconstructed_t)))
    if max_time_mapping_error > 1e-4:
        raise ValueError(
            f"Time values do not match the 4C4D filename mapping: max error "
            f"{max_time_mapping_error:.8g}"
        )

    counts = Counter(int(i) for i in frame_index)
    expected_frames = set(range(MAX_FRAME_INDEX + 1))
    observed_frames = set(counts)
    missing_frames = sorted(expected_frames - observed_frames)
    unexpected_frames = sorted(observed_frames - expected_frames)
    if missing_frames or unexpected_frames:
        raise ValueError(
            f"Frame-time coverage mismatch; missing={missing_frames[:20]}, "
            f"unexpected={unexpected_frames[:20]}"
        )

    count_values = np.asarray([counts[i] for i in range(MAX_FRAME_INDEX + 1)], dtype=np.int64)
    report = {
        "status": "PASS",
        "test_type": "plyfile_4c4d_fetchPly_compatibility_and_time_property_audit",
        "ply_path": str(ply_path),
        "ply_format": "ascii" if bool(getattr(ply, "text", False)) else "binary",
        "vertex_count": int(len(xyz)),
        "vertex_properties": names,
        "required_properties_present": True,
        "fetchPly_array_shapes": {
            "points": list(xyz.shape),
            "colors": list(colors.shape),
            "normals": list(xyz.shape),
            "time": list(point_time.shape),
        },
        "finite_values": {
            "xyz": finite_xyz,
            "colors": finite_colors,
            "time": finite_time,
        },
        "xyz_min": xyz.min(axis=0).tolist(),
        "xyz_max": xyz.max(axis=0).tolist(),
        "rgb_raw_min": rgb_raw.min(axis=0).astype(float).tolist(),
        "rgb_raw_max": rgb_raw.max(axis=0).astype(float).tolist(),
        "colors_after_fetchPly_divide_by_255_range": [
            float(colors.min()), float(colors.max())
        ],
        "time_range": [float(t.min()), float(t.max())],
        "time_scale_from_4c4d": TIME_SCALE,
        "time_mapping_max_abs_error": max_time_mapping_error,
        "unique_frame_times": int(len(counts)),
        "frame_indices_contiguous_0_to_296": not missing_frames and not unexpected_frames,
        "per_frame_point_count": {
            "min": int(count_values.min()),
            "max": int(count_values.max()),
            "mean": float(count_values.mean()),
            "median": float(np.median(count_values)),
            "p05": float(np.percentile(count_values, 5)),
            "p95": float(np.percentile(count_values, 95)),
        },
        "missing_frame_indices": missing_frames,
        "unexpected_frame_indices": unexpected_frames,
        "interpretation": (
            "PLY parses with plyfile; the time field has the (N,1) shape and "
            "timestamp mapping expected by 4C4D fetchPly/create_from_pcd. This "
            "does not execute CUDA initialization or training."
        ),
    }

    out_path = args.out or (ply_path.parent / "native_ply_time_audit.json")
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== TIME-AWARE PLY VALIDATION: PASS ===")
    print(f"Vertices: {len(xyz):,}")
    print(f"PLY format: {report['ply_format']}")
    print(f"4C4D-style arrays: points {xyz.shape}, colors {colors.shape}, time {point_time.shape}")
    print(f"Time range: {t.min():.8f} to {t.max():.8f}")
    print(f"Distinct timestamps: {len(counts)} / 297")
    print(
        "Points/frame: "
        f"min={count_values.min()}, median={np.median(count_values):.0f}, "
        f"max={count_values.max()}"
    )
    print(f"Max timestamp mapping error: {max_time_mapping_error:.3g}")
    print(f"Report: {out_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
