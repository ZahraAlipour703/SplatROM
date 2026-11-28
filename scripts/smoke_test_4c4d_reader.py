from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import types
from pathlib import Path
from typing import NamedTuple

import numpy as np


class BasicPointCloud(NamedTuple):
    points: np.ndarray
    colors: np.ndarray
    normals: np.ndarray
    time: np.ndarray | None = None


def install_reader_only_shims(fourc4d_root: Path) -> str:
    """Stub only unused CUDA/training helpers; keep 4C4D reader + COLMAP parser real."""
    scene_pkg = types.ModuleType("scene")
    scene_pkg.__path__ = [str(fourc4d_root / "scene")]
    sys.modules["scene"] = scene_pkg

    utils_pkg = types.ModuleType("utils")
    utils_pkg.__path__ = [str(fourc4d_root / "utils")]
    sys.modules["utils"] = utils_pkg

    # readColmapSceneInfo does not use torch in this small CPU-only probe.
    torch_stub = types.ModuleType("torch")
    sys.modules["torch"] = torch_stub

    gaussian_model_stub = types.ModuleType("scene.gaussian_model")
    gaussian_model_stub.BasicPointCloud = BasicPointCloud
    sys.modules["scene.gaussian_model"] = gaussian_model_stub
    scene_pkg.gaussian_model = gaussian_model_stub

    graphics_stub = types.ModuleType("utils.graphics_utils")

    def get_world_to_view_2(R, t, translate=np.array([0.0, 0.0, 0.0]), scale=1.0):
        # Exact NumPy transform used by 4C4D's utils/graphics_utils.py.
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
        raise RuntimeError("CUDA FPS was called unexpectedly in reader-only smoke test")

    general_stub.fps = unused_fps
    sys.modules["utils.general_utils"] = general_stub
    utils_pkg.general_utils = general_stub

    sh_stub = types.ModuleType("utils.sh_utils")

    def unused_sh2rgb(*_args, **_kwargs):
        raise RuntimeError("SH2RGB was called unexpectedly in reader-only smoke test")

    sh_stub.SH2RGB = unused_sh2rgb
    sys.modules["utils.sh_utils"] = sh_stub
    utils_pkg.sh_utils = sh_stub

    # These imports are present in dataset_readers.py but are not used by this path.
    tqdm_stub = types.ModuleType("tqdm")
    tqdm_stub.tqdm = lambda iterable, *args, **kwargs: iterable
    sys.modules["tqdm"] = tqdm_stub
    imagesize_stub = types.ModuleType("imagesize")
    sys.modules["imagesize"] = imagesize_stub

    # Prefer the real plyfile package when installed. Otherwise use a narrow ASCII-PLY
    # reader; the SplatROM anchor exporter writes ASCII PLY with scalar vertex fields.
    try:
        importlib.import_module("plyfile")
        return "installed_plyfile"
    except Exception:
        ply_stub = types.ModuleType("plyfile")

        class _VertexTable:
            def __init__(self, data):
                self.data = data

            def __getitem__(self, key):
                return self.data[key]

            def __contains__(self, key):
                return key in self.data

        class _PlyData:
            def __init__(self, elements):
                self.elements = elements

            def __getitem__(self, key):
                return self.elements[key]

            @classmethod
            def read(cls, path):
                path = Path(path)
                with path.open("r", encoding="ascii") as f:
                    if f.readline().strip() != "ply":
                        raise ValueError("Not a PLY file")
                    fmt = None
                    vertex_count = None
                    properties = []
                    in_vertex = False
                    while True:
                        line = f.readline()
                        if not line:
                            raise ValueError("PLY header ended before end_header")
                        parts = line.strip().split()
                        if not parts:
                            continue
                        if parts[0] == "format":
                            fmt = parts[1]
                        elif parts[0] == "element":
                            in_vertex = parts[1] == "vertex"
                            if in_vertex:
                                vertex_count = int(parts[2])
                        elif parts[0] == "property" and in_vertex:
                            if len(parts) != 3:
                                raise ValueError("List-valued PLY vertex properties are unsupported")
                            properties.append((parts[1], parts[2]))
                        elif parts[0] == "end_header":
                            break
                    if fmt != "ascii":
                        raise ValueError(f"Fallback PLY reader requires ASCII format, got {fmt!r}")
                    if vertex_count is None or vertex_count < 0:
                        raise ValueError("PLY vertex count missing or invalid")
                    if not properties:
                        raise ValueError("PLY vertex properties missing")
                    raw = []
                    for _ in range(vertex_count):
                        row = f.readline()
                        if not row:
                            raise ValueError("PLY ended before all vertex rows were read")
                        values = row.split()
                        if len(values) != len(properties):
                            raise ValueError("PLY vertex row width does not match its header")
                        raw.append(values)
                dtype_map = {
                    "char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2",
                    "int": "i4", "uint": "u4", "float": "f4", "double": "f8",
                }
                dtype = [(name, dtype_map[prop_type]) for prop_type, name in properties]
                arr = np.empty(vertex_count, dtype=dtype)
                for row_idx, row in enumerate(raw):
                    for (prop_type, name), value in zip(properties, row):
                        arr[name][row_idx] = float(value) if prop_type in ("float", "double") else int(value)
                return cls({"vertex": _VertexTable({name: arr[name] for _typ, name in properties})})

        class _PlyElement:
            @staticmethod
            def describe(*_args, **_kwargs):
                raise RuntimeError("PLY writing is not part of this read-only test")

        ply_stub.PlyData = _PlyData
        ply_stub.PlyElement = _PlyElement
        sys.modules["plyfile"] = ply_stub
        return "ascii_ply_fallback"


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="CPU-only smoke test of the local 4C4D COLMAP scene reader.")
    parser.add_argument(
        "--fourc4d-root",
        type=Path,
        default=script_dir.parent.parent / "4C4D",
        help="Local 4C4D repository root",
    )
    parser.add_argument(
        "--probe-scene",
        type=Path,
        default=None,
        help="Probe scene created by preflight_splatrom_4c4d.py",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Full source images directory. Defaults to the original scene's images folder.",
    )
    parser.add_argument(
        "--expect-frames",
        type=int,
        default=1188,
        help="Expected number of PNG frames across all cameras (default: 1188).",
    )
    args = parser.parse_args()

    fourc4d_root = args.fourc4d_root.resolve()
    probe_scene = (
        args.probe_scene.resolve()
        if args.probe_scene
        else fourc4d_root
        / "data"
        / "SplatROM"
        / "ISH822_aria_inspecting_3ab0"
        / "diagnostics"
        / "4c4d_loader_probe_v1"
    )

    reader_path = fourc4d_root / "scene" / "dataset_readers.py"
    sparse = probe_scene / "sparse" / "0"
    images_dir = (
        args.images_dir.resolve()
        if args.images_dir
        else (probe_scene.parent.parent / "images").resolve()
    )
    required = [reader_path, sparse / "cameras.bin", sparse / "images.bin", sparse / "points3D.ply", images_dir]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required reader/probe inputs:\n" + "\n".join(missing))

    if str(fourc4d_root) not in sys.path:
        sys.path.insert(0, str(fourc4d_root))

    ply_backend = install_reader_only_shims(fourc4d_root)
    reader = importlib.import_module("scene.dataset_readers")

    # Execute the actual 4C4D readColmapSceneInfo function from the local checkout.
    # eval=False avoids the repository's unrelated default camera-name split.
    scene_info = reader.readColmapSceneInfo(
        str(probe_scene), images=str(images_dir), eval=False
    )

    train_cameras = list(scene_info.train_cameras)
    test_cameras = list(scene_info.test_cameras)
    pcd = scene_info.point_cloud
    if pcd is None:
        raise RuntimeError("4C4D reader returned point_cloud=None")

    expected_names = sorted(p.stem for p in images_dir.glob("*.png"))
    actual_names = sorted(c.image_name for c in train_cameras)
    if len(expected_names) != args.expect_frames:
        raise AssertionError(
            f"Expected {args.expect_frames} PNG frames in {images_dir}; found {len(expected_names)}"
        )
    if actual_names != expected_names:
        raise AssertionError(
            f"Loaded camera/image names differ. expected_count={len(expected_names)}; "
            f"actual_count={len(actual_names)}"
        )
    if len(train_cameras) != args.expect_frames or test_cameras:
        raise AssertionError(
            f"Expected {args.expect_frames} train cameras and 0 test cameras; "
            f"got {len(train_cameras)} and {len(test_cameras)}"
        )

    from collections import Counter
    camera_counts = Counter(c.image_name.split("_")[0] for c in train_cameras)
    expected_camera_counts = {f"cam{i:02d}": args.expect_frames // 4 for i in range(4)}
    if dict(camera_counts) != expected_camera_counts:
        raise AssertionError(
            f"Unexpected per-camera frame counts: {dict(camera_counts)}; "
            f"expected={expected_camera_counts}"
        )

    max_frame_index = max(int(name[-4:]) for name in expected_names)
    time_denominator = (max_frame_index + 1.0) / 10.0
    max_loaded_time = 0.0
    for cam in train_cameras:
        frame_index = int(cam.image_name[-4:])
        expected_time = frame_index / time_denominator
        observed_time = float(cam.timestamp)
        if not math.isclose(observed_time, expected_time, rel_tol=0.0, abs_tol=1e-9):
            raise AssertionError(
                f"Incorrect 4C4D timestamp for {cam.image_name}: "
                f"expected={expected_time}, observed={observed_time}"
            )
        max_loaded_time = max(max_loaded_time, observed_time)

    point_count = int(np.asarray(pcd.points).shape[0])
    if point_count != 366:
        raise AssertionError(f"Expected 366 PLY vertices; reader returned {point_count}")
    if np.asarray(pcd.points).shape != (366, 3):
        raise AssertionError(f"Unexpected point shape: {np.asarray(pcd.points).shape}")
    if np.asarray(pcd.colors).shape != (366, 3) or np.asarray(pcd.normals).shape != (366, 3):
        raise AssertionError("Unexpected PLY color/normal array shape")
    if not np.isfinite(pcd.points).all() or not np.isfinite(pcd.colors).all():
        raise AssertionError("Non-finite point cloud values returned by reader")

    # Verify the local principal-point patch is not merely present as text: the actual
    # CameraInfo objects returned by the reader must carry the four intrinsics.
    cameras_bin = reader.read_intrinsics_binary(str(sparse / "cameras.bin"))
    extrinsics_bin = reader.read_extrinsics_binary(str(sparse / "images.bin"))
    extr_by_name = {e.name: e for e in extrinsics_bin.values()}
    camera_by_name = {c.image_name + ".png": c for c in train_cameras}
    intrinsic_checks = []
    for name, extr in sorted(extr_by_name.items()):
        cam = camera_by_name[name]
        intr = cameras_bin[extr.camera_id]
        expected = [float(v) for v in intr.params[:4]]
        observed = [float(cam.fl_x), float(cam.fl_y), float(cam.cx), float(cam.cy)]
        if not np.allclose(observed, expected, rtol=0.0, atol=1e-6):
            raise AssertionError(f"Intrinsics were not propagated for {name}: expected={expected}, observed={observed}")
        intrinsic_checks.append({"image": name, "expected": expected, "observed": observed})

    normalization = scene_info.nerf_normalization
    translate = np.asarray(normalization["translate"], dtype=np.float64)
    radius = float(normalization["radius"])
    if translate.shape != (3,) or not np.isfinite(translate).all() or not math.isfinite(radius) or radius <= 0:
        raise AssertionError(f"Invalid camera normalization: translate={translate}, radius={radius}")

    report = {
        "status": "PASS",
        "test_type": "actual_local_4c4d_readColmapSceneInfo_cpu_io_smoke_test",
        "fourc4d_root": str(fourc4d_root),
        "reader_file": str(reader_path),
        "probe_scene": str(probe_scene),
        "images_dir": str(images_dir),
        "reader_function": "scene.dataset_readers.readColmapSceneInfo",
        "eval": False,
        "ply_backend": ply_backend,
        "train_cameras": len(train_cameras),
        "test_cameras": len(test_cameras),
        "per_camera_frame_counts": dict(camera_counts),
        "max_loaded_timestamp": max_loaded_time,
        "image_count": len(actual_names),
        "point_cloud_vertices": point_count,
        "point_cloud_shapes": {
            "points": list(np.asarray(pcd.points).shape),
            "colors": list(np.asarray(pcd.colors).shape),
            "normals": list(np.asarray(pcd.normals).shape),
            "time": None if pcd.time is None else list(np.asarray(pcd.time).shape),
        },
        "intrinsics_propagated": intrinsic_checks,
        "nerf_normalization": {"translate": translate.tolist(), "radius": radius},
        "limitations": [
            "This executes 4C4D's local readColmapSceneInfo and COLMAP binary parser, but stubs unused CUDA/training imports.",
            "No CUDA rasterizer, optimization, rendering, or 4DGS training is executed.",
            "CameraInfo.image remains None in this metadata-only reader path; image decoding by the training dataset is not tested.",
            "A PASS establishes metadata/PLY reader compatibility for all enumerated frames, not CUDA training success or adequate 4DGS initialization from 366 points.",
        ],
    }
    report_path = probe_scene / "reader_smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nREPORT: {report_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nREADER SMOKE TEST FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
