from __future__ import annotations

import argparse
import importlib
import json
import math
import shutil
import sys
import types
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np


class BasicPointCloud(NamedTuple):
    points: np.ndarray
    colors: np.ndarray
    normals: np.ndarray
    time: np.ndarray | None = None


def install_reader_only_shims(fourc4d_root: Path) -> None:
    """Keep the real 4C4D COLMAP/PLY reader; stub helpers unused by CPU I/O path."""
    scene_pkg = types.ModuleType("scene")
    scene_pkg.__path__ = [str(fourc4d_root / "scene")]
    sys.modules["scene"] = scene_pkg

    utils_pkg = types.ModuleType("utils")
    utils_pkg.__path__ = [str(fourc4d_root / "utils")]
    sys.modules["utils"] = utils_pkg

    # readColmapSceneInfo does not use Torch unless CUDA FPS downsampling is requested.
    torch_stub = types.ModuleType("torch")
    sys.modules["torch"] = torch_stub

    gaussian_model_stub = types.ModuleType("scene.gaussian_model")
    gaussian_model_stub.BasicPointCloud = BasicPointCloud
    sys.modules["scene.gaussian_model"] = gaussian_model_stub
    scene_pkg.gaussian_model = gaussian_model_stub

    graphics_stub = types.ModuleType("utils.graphics_utils")

    def get_world_to_view_2(R, t, translate=np.array([0.0, 0.0, 0.0]), scale=1.0):
        rt = np.zeros((4, 4), dtype=np.float64)
        rt[:3, :3] = np.asarray(R).transpose()
        rt[:3, 3] = np.asarray(t)
        rt[3, 3] = 1.0
        c2w = np.linalg.inv(rt)
        center = c2w[:3, 3]
        c2w[:3, 3] = (center + translate) * scale
        return np.asarray(np.linalg.inv(c2w), dtype=np.float32)

    def focal2fov(focal, pixels):
        return 2.0 * math.atan(float(pixels) / (2.0 * float(focal)))

    def fov2focal(fov, pixels):
        return float(pixels) / (2.0 * math.tan(float(fov) / 2.0))

    graphics_stub.getWorld2View2 = get_world_to_view_2
    graphics_stub.focal2fov = focal2fov
    graphics_stub.fov2focal = fov2focal
    sys.modules["utils.graphics_utils"] = graphics_stub
    utils_pkg.graphics_utils = graphics_stub

    general_stub = types.ModuleType("utils.general_utils")

    def unused_fps(*_args, **_kwargs):
        raise RuntimeError("CUDA FPS was unexpectedly called in no-downsampling smoke test")

    general_stub.fps = unused_fps
    sys.modules["utils.general_utils"] = general_stub
    utils_pkg.general_utils = general_stub

    sh_stub = types.ModuleType("utils.sh_utils")

    def unused_sh2rgb(*_args, **_kwargs):
        raise RuntimeError("SH2RGB was unexpectedly called in reader smoke test")

    sh_stub.SH2RGB = unused_sh2rgb
    sys.modules["utils.sh_utils"] = sh_stub
    utils_pkg.sh_utils = sh_stub

    tqdm_stub = types.ModuleType("tqdm")
    tqdm_stub.tqdm = lambda iterable, *args, **kwargs: iterable
    sys.modules["tqdm"] = tqdm_stub

    imagesize_stub = types.ModuleType("imagesize")
    sys.modules["imagesize"] = imagesize_stub


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "CPU-only integration smoke test: load the full time-aware PLY and all "
            "1,188 frames through the actual local 4C4D readColmapSceneInfo function."
        )
    )
    parser.add_argument(
        "--fourc4d-root", type=Path, default=script_dir.parent.parent / "4C4D"
    )
    parser.add_argument(
        "--source-scene",
        type=Path,
        default=None,
        help="Original adapted 4C4D scene; defaults to the SplatROM SHOW3D scene.",
    )
    parser.add_argument(
        "--time-ply",
        type=Path,
        default=None,
        help="Full-sequence time-aware PLY; defaults to time_aware_cloud_full_v1 output.",
    )
    parser.add_argument(
        "--probe-scene",
        type=Path,
        default=None,
        help="New isolated probe directory. It must not already exist.",
    )
    parser.add_argument("--expected-frames", type=int, default=1188)
    parser.add_argument("--expected-points", type=int, default=110757)
    args = parser.parse_args()

    fourc4d_root = args.fourc4d_root.resolve()
    source_scene = (
        args.source_scene.resolve()
        if args.source_scene
        else fourc4d_root / "data" / "SplatROM" / "ISH822_aria_inspecting_3ab0"
    )
    time_ply = (
        args.time_ply.resolve()
        if args.time_ply
        else source_scene
        / "diagnostics"
        / "time_aware_cloud_full_v1"
        / "time_aware_cloud_pilot.ply"
    )
    probe_scene = (
        args.probe_scene.resolve()
        if args.probe_scene
        else source_scene / "diagnostics" / "time_aware_reader_probe_v1"
    )

    reader_path = fourc4d_root / "scene" / "dataset_readers.py"
    source_sparse = source_scene / "sparse" / "0"
    required = [
        reader_path,
        source_sparse / "cameras.bin",
        source_sparse / "images.bin",
        source_scene / "images",
        time_ply,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))
    if probe_scene.exists():
        raise FileExistsError(
            f"Probe directory already exists; refusing to overwrite: {probe_scene}"
        )

    # Require the real plyfile dependency: this is specifically a native-reader test.
    plyfile_module = importlib.import_module("plyfile")
    plyfile_version = getattr(plyfile_module, "__version__", "unknown")

    # Prepare a separate scene containing only camera metadata and the candidate PLY.
    # The 1,188 images remain in place and are referenced by absolute path.
    sparse_probe = probe_scene / "sparse" / "0"
    sparse_probe.mkdir(parents=True)
    for name in ("cameras.bin", "images.bin", "cameras.txt", "images.txt"):
        src = source_sparse / name
        if src.exists():
            shutil.copy2(src, sparse_probe / name)
    shutil.copy2(time_ply, sparse_probe / "points3D.ply")

    if str(fourc4d_root) not in sys.path:
        sys.path.insert(0, str(fourc4d_root))
    install_reader_only_shims(fourc4d_root)
    reader = importlib.import_module("scene.dataset_readers")

    images_dir = (source_scene / "images").resolve()
    scene_info = reader.readColmapSceneInfo(
        str(probe_scene),
        images=str(images_dir),
        eval=False,
        num_pts=200000,  # >110,757: preserve every point; no CUDA/FPS downsampling.
        time_duration=[0.0, 10.0],
        downsample_method="random",
    )

    train_cameras = list(scene_info.train_cameras)
    test_cameras = list(scene_info.test_cameras)
    pcd = scene_info.point_cloud
    if pcd is None:
        raise RuntimeError("4C4D reader returned point_cloud=None")

    expected_names = sorted(path.stem for path in images_dir.glob("*.png"))
    actual_names = sorted(camera.image_name for camera in train_cameras)
    if len(expected_names) != args.expected_frames or actual_names != expected_names:
        raise AssertionError(
            f"Frame registration mismatch: expected={len(expected_names)}, "
            f"loaded={len(actual_names)}, configured={args.expected_frames}"
        )
    if len(train_cameras) != args.expected_frames or test_cameras:
        raise AssertionError(
            f"Expected {args.expected_frames} train cameras and 0 test cameras; "
            f"got {len(train_cameras)} and {len(test_cameras)}"
        )

    frame_counts = Counter(camera.image_name.split("_")[0] for camera in train_cameras)
    expected_per_camera = {f"cam{i:02d}": args.expected_frames // 4 for i in range(4)}
    if dict(frame_counts) != expected_per_camera:
        raise AssertionError(
            f"Per-camera counts mismatch: got={dict(frame_counts)}, expected={expected_per_camera}"
        )

    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)
    normals = np.asarray(pcd.normals)
    times = None if pcd.time is None else np.asarray(pcd.time)
    if points.shape != (args.expected_points, 3):
        raise AssertionError(f"Unexpected points shape: {points.shape}")
    if colors.shape != (args.expected_points, 3) or normals.shape != (args.expected_points, 3):
        raise AssertionError(f"Unexpected color/normal shapes: {colors.shape}, {normals.shape}")
    if times is None or times.shape != (args.expected_points, 1):
        raise AssertionError(f"Expected time shape ({args.expected_points}, 1), got {None if times is None else times.shape}")
    if not all(np.isfinite(array).all() for array in (points, colors, normals, times)):
        raise AssertionError("Non-finite point cloud values returned by 4C4D reader")

    # 4C4D maps frame index i to i / ((max_index + 1) / 10), with max_index=296.
    max_frame_index = max(int(name[-4:]) for name in expected_names)
    denominator = (max_frame_index + 1.0) / 10.0
    expected_times = np.arange(max_frame_index + 1, dtype=np.float64) / denominator
    observed_times = times[:, 0].astype(np.float64)
    nearest_indices = np.rint(observed_times * denominator).astype(np.int32)
    if nearest_indices.min() != 0 or nearest_indices.max() != max_frame_index:
        raise AssertionError("Time values do not cover the expected frame-index range")
    reconstructed_times = nearest_indices.astype(np.float64) / denominator
    max_time_error = float(np.max(np.abs(observed_times - reconstructed_times)))
    if max_time_error > 2e-6:
        raise AssertionError(f"Point time values deviate from 4C4D mapping: {max_time_error}")
    unique_indices, point_counts = np.unique(nearest_indices, return_counts=True)
    if not np.array_equal(unique_indices, np.arange(max_frame_index + 1)):
        missing_indices = sorted(set(range(max_frame_index + 1)) - set(unique_indices.tolist()))
        raise AssertionError(f"Missing point-cloud timestamps: {missing_indices[:20]}")

    camera_times_ok = True
    max_camera_time_error = 0.0
    for cam in train_cameras:
        frame_index = int(cam.image_name[-4:])
        expected = frame_index / denominator
        error = abs(float(cam.timestamp) - expected)
        max_camera_time_error = max(max_camera_time_error, error)
        if error > 1e-9:
            camera_times_ok = False
            raise AssertionError(f"Camera timestamp mismatch for {cam.image_name}: {cam.timestamp} vs {expected}")

    # Check that all four native CameraInfo records retain calibrated intrinsics.
    cameras_bin = reader.read_intrinsics_binary(str(sparse_probe / "cameras.bin"))
    extrinsics_bin = reader.read_extrinsics_binary(str(sparse_probe / "images.bin"))
    extr_by_name = {record.name: record for record in extrinsics_bin.values()}
    camera_by_name = {camera.image_name + ".png": camera for camera in train_cameras}
    intrinsic_checks = []
    for name, extr in sorted(extr_by_name.items()):
        cam = camera_by_name[name]
        intr = cameras_bin[extr.camera_id]
        expected = [float(v) for v in intr.params[:4]]
        observed = [float(cam.fl_x), float(cam.fl_y), float(cam.cx), float(cam.cy)]
        if not np.allclose(observed, expected, rtol=0.0, atol=1e-6):
            raise AssertionError(f"Intrinsic propagation failed for {name}: {observed} != {expected}")
        intrinsic_checks.append({"image": name, "expected": expected, "observed": observed})

    normalization = scene_info.nerf_normalization
    translate = np.asarray(normalization["translate"], dtype=np.float64)
    radius = float(normalization["radius"])
    if translate.shape != (3,) or not np.isfinite(translate).all() or not math.isfinite(radius) or radius <= 0:
        raise AssertionError("Camera normalization is invalid")

    report = {
        "status": "PASS",
        "test_type": "actual_4c4d_readColmapSceneInfo_full_sequence_time_aware_ply_cpu_io",
        "fourc4d_root": str(fourc4d_root),
        "reader_file": str(reader_path),
        "source_scene": str(source_scene),
        "probe_scene": str(probe_scene),
        "images_dir": str(images_dir),
        "point_cloud_source": str(time_ply),
        "reader_function": "scene.dataset_readers.readColmapSceneInfo",
        "ply_backend": "native_plyfile",
        "plyfile_version": str(plyfile_version),
        "num_pts_limit": 200000,
        "downsampling_executed": False,
        "train_cameras": len(train_cameras),
        "test_cameras": len(test_cameras),
        "per_camera_frame_counts": dict(frame_counts),
        "max_camera_timestamp_error": max_camera_time_error,
        "point_cloud_vertices": int(points.shape[0]),
        "point_cloud_shapes": {
            "points": list(points.shape),
            "colors": list(colors.shape),
            "normals": list(normals.shape),
            "time": list(times.shape),
        },
        "point_time_range": [float(times.min()), float(times.max())],
        "unique_point_timestamps": int(len(unique_indices)),
        "missing_point_frame_indices": [],
        "points_per_timestamp": {
            "min": int(point_counts.min()),
            "max": int(point_counts.max()),
            "mean": float(point_counts.mean()),
            "median": float(np.median(point_counts)),
        },
        "max_point_time_mapping_error": max_time_error,
        "all_point_cloud_values_finite": True,
        "intrinsics_propagated": intrinsic_checks,
        "nerf_normalization": {"translate": translate.tolist(), "radius": radius},
        "limitations": [
            "This executes the local 4C4D readColmapSceneInfo and binary COLMAP parsers with native plyfile, while stubbing unused CUDA/training imports.",
            "All 110,757 time-aware PLY points are preserved because num_pts_limit is 200,000; no CUDA FPS or point downsampling is performed.",
            "The test does not construct 4C4D GaussianModel parameters, execute CUDA rasterization, optimize, or train 4DGS.",
            "CameraInfo.image remains None here; full image preprocessing was tested separately.",
            "A pass establishes full-scene reader integration and timestamp ingestion, not reconstruction accuracy or initialization quality.",
        ],
    }
    report_path = probe_scene / "time_aware_reader_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nREPORT: {report_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nTIME-AWARE READER TEST FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
