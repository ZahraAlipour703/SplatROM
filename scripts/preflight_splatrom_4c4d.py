from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_SCENE = Path(
    r"D:\zra\PROJECTS\Github\4C4D\data\SplatROM\ISH822_aria_inspecting_3ab0"
)
DEFAULT_FOURC4D_ROOT = Path(r"D:\zra\PROJECTS\Github\4C4D")
DEFAULT_PLY = DEFAULT_SCENE / "diagnostics" / "anchor0_tracks_v1" / "anchor0_tracks_preview.ply"
CAMERAS = ["cam00", "cam01", "cam02", "cam03"]
ANCHORS = [f"{cam}_0000.png" for cam in CAMERAS]
EXPECTED_PER_CAMERA = 297


def fail(message: str) -> None:
    raise RuntimeError(message)


def parse_cameras_text(path: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.strip().split()
        if not p or p[0].startswith("#"):
            continue
        if len(p) < 8:
            fail(f"Malformed camera record in {path}: {line}")
        cid, model, width, height = int(p[0]), p[1], int(p[2]), int(p[3])
        params = [float(x) for x in p[4:]]
        if model != "PINHOLE" or len(params) != 4:
            fail(f"Expected PINHOLE with fx,fy,cx,cy in {path}; got {model} {params}")
        out[cid] = {"model": model, "width": width, "height": height, "params": params}
    return out


def parse_cameras_binary(path: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            fail(f"Invalid cameras.bin header: {path}")
        count = struct.unpack("<Q", raw)[0]
        for _ in range(count):
            raw = f.read(24)
            if len(raw) != 24:
                fail(f"Truncated cameras.bin record: {path}")
            cid, model_id, width, height = struct.unpack("<iiQQ", raw)
            if model_id != 1:
                fail(f"Camera {cid}: expected COLMAP PINHOLE model id 1, got {model_id}")
            raw = f.read(32)
            if len(raw) != 32:
                fail(f"Truncated PINHOLE params in {path}")
            params = list(struct.unpack("<dddd", raw))
            out[cid] = {"model": "PINHOLE", "width": width, "height": height, "params": params}
        if f.read(1):
            fail(f"Unexpected trailing bytes in cameras.bin: {path}")
    return out


def parse_images_text(path: Path) -> dict[str, dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    out: dict[str, dict[str, Any]] = {}
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 10:
            fail(f"Malformed image record in {path}: {line}")
        image_id = int(p[0])
        qvec = [float(x) for x in p[1:5]]
        tvec = [float(x) for x in p[5:8]]
        camera_id = int(p[8])
        name = " ".join(p[9:])
        # COLMAP text format has a second line containing POINTS2D. The adapter
        # deliberately writes it empty for the four camera anchor records.
        if i < len(lines):
            points2d_line = lines[i].strip()
            if points2d_line and not points2d_line.startswith("#"):
                fail(f"Expected empty POINTS2D line after anchor {name}; got: {points2d_line}")
            i += 1
        out[name] = {
            "image_id": image_id,
            "camera_id": camera_id,
            "qvec": qvec,
            "tvec": tvec,
        }
    return out


def parse_images_binary(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            fail(f"Invalid images.bin header: {path}")
        count = struct.unpack("<Q", raw)[0]
        for _ in range(count):
            raw = f.read(64)
            if len(raw) != 64:
                fail(f"Truncated images.bin fixed record: {path}")
            vals = struct.unpack("<Idddddddi", raw)
            image_id = vals[0]
            qvec = list(vals[1:5])
            tvec = list(vals[5:8])
            camera_id = vals[8]
            name_bytes = bytearray()
            while True:
                b = f.read(1)
                if not b:
                    fail(f"Unterminated image name in {path}")
                if b == b"\x00":
                    break
                name_bytes.extend(b)
            name = name_bytes.decode("utf-8")
            raw = f.read(8)
            if len(raw) != 8:
                fail(f"Missing POINTS2D count for {name} in {path}")
            n2d = struct.unpack("<Q", raw)[0]
            if n2d:
                fail(f"Expected zero POINTS2D observations for camera anchor {name}; got {n2d}")
            out[name] = {
                "image_id": image_id,
                "camera_id": camera_id,
                "qvec": qvec,
                "tvec": tvec,
                "points2d_count": n2d,
            }
        if f.read(1):
            fail(f"Unexpected trailing bytes in images.bin: {path}")
    return out


def parse_ascii_ply(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with path.open("r", encoding="ascii") as f:
        if f.readline().strip() != "ply":
            fail(f"Not a PLY file: {path}")
        fmt = f.readline().strip()
        if fmt != "format ascii 1.0":
            fail(f"Expected ASCII PLY 1.0, got {fmt!r} in {path}")
        count = None
        props: list[str] = []
        in_vertex = False
        while True:
            line = f.readline()
            if not line:
                fail(f"Unexpected EOF in PLY header: {path}")
            p = line.strip().split()
            if not p:
                continue
            if p[0] == "element":
                in_vertex = len(p) >= 3 and p[1] == "vertex"
                if in_vertex:
                    count = int(p[2])
            elif p[0] == "property" and in_vertex:
                props.append(p[-1])
            elif p[0] == "end_header":
                break
        if count is None:
            fail(f"PLY has no vertex element: {path}")
        required = ["x", "y", "z", "red", "green", "blue"]
        missing = [x for x in required if x not in props]
        if missing:
            fail(f"PLY missing fields {missing}: {path}")
        rows = []
        for idx in range(count):
            line = f.readline()
            if not line:
                fail(f"PLY ended at vertex {idx}/{count}: {path}")
            vals = line.split()
            if len(vals) != len(props):
                fail(f"PLY vertex {idx}: expected {len(props)} properties, got {len(vals)}")
            rows.append([float(x) for x in vals])
    data = np.asarray(rows, dtype=np.float64)
    xyz = data[:, [props.index("x"), props.index("y"), props.index("z")]]
    rgb = data[:, [props.index("red"), props.index("green"), props.index("blue")]]
    if len(xyz) == 0 or not np.isfinite(xyz).all() or not np.isfinite(rgb).all():
        fail("Point cloud is empty or contains non-finite values")
    if np.any(rgb < 0) or np.any(rgb > 255):
        fail("PLY RGB values are outside [0,255]")
    return xyz, rgb, props


def git_head(repo: Path) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                           capture_output=True, text=True)
        return r.stdout.strip()
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Non-destructive SplatROM-to-4C4D input preflight and probe builder.")
    ap.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    ap.add_argument("--fourc4d-root", type=Path, default=DEFAULT_FOURC4D_ROOT)
    ap.add_argument("--ply", type=Path, default=DEFAULT_PLY)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    scene = args.scene.resolve()
    fourc4d = args.fourc4d_root.resolve()
    sparse = scene / "sparse" / "0"
    images_dir = scene / "images"
    source_ply = args.ply.resolve()
    out = (args.out or scene / "diagnostics" / "4c4d_loader_probe_v1").resolve()

    required = [sparse / "cameras.bin", sparse / "images.bin", sparse / "cameras.txt",
                sparse / "images.txt", source_ply, fourc4d / "scene" / "dataset_readers.py"]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        fail("Missing required input(s):\n" + "\n".join(missing))
    if out.exists():
        fail(f"Probe output already exists; refusing to overwrite: {out}\nChoose another --out path or rename the old probe folder.")

    print("=== 4C4D SOURCE SCENE PREFLIGHT ===")
    camera_txt = parse_cameras_text(sparse / "cameras.txt")
    camera_bin = parse_cameras_binary(sparse / "cameras.bin")
    image_txt = parse_images_text(sparse / "images.txt")
    image_bin = parse_images_binary(sparse / "images.bin")

    if len(camera_txt) != 4 or len(camera_bin) != 4:
        fail(f"Expected four cameras; text={len(camera_txt)}, binary={len(camera_bin)}")
    if len(image_txt) != 4 or len(image_bin) != 4:
        fail(f"Expected four anchor images; text={len(image_txt)}, binary={len(image_bin)}")

    for cid in range(1, 5):
        a, b = camera_txt[cid], camera_bin[cid]
        if (a["width"], a["height"], a["model"]) != (b["width"], b["height"], b["model"]):
            fail(f"Camera {cid}: cameras.txt and cameras.bin metadata mismatch")
        if not np.allclose(a["params"], b["params"], atol=1e-8, rtol=0):
            fail(f"Camera {cid}: cameras.txt and cameras.bin intrinsics mismatch")
        print(f"camera {cid}: {a['model']} {a['width']}x{a['height']} fx/fy/cx/cy={np.round(a['params'], 4).tolist()}")

    for ci, name in enumerate(ANCHORS, start=1):
        if name not in image_txt or name not in image_bin:
            fail(f"Anchor record missing in text or binary images model: {name}")
        a, b = image_txt[name], image_bin[name]
        if a["image_id"] != ci or b["image_id"] != ci or a["camera_id"] != ci or b["camera_id"] != ci:
            fail(f"Anchor IDs do not match expected camera mapping for {name}")
        if not np.allclose(a["qvec"], b["qvec"], atol=1e-10, rtol=0):
            fail(f"{name}: text and binary quaternion mismatch")
        if not np.allclose(a["tvec"], b["tvec"], atol=1e-10, rtol=0):
            fail(f"{name}: text and binary translation mismatch")
        image_path = images_dir / name
        if not image_path.is_file():
            fail(f"Missing anchor image: {image_path}")
        im = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if im is None:
            fail(f"Cannot decode anchor image: {image_path}")
        expected_size = (camera_txt[ci]["width"], camera_txt[ci]["height"])
        if (im.shape[1], im.shape[0]) != expected_size:
            fail(f"{name}: image dimensions disagree with camera {ci} calibration")
        print(f"anchor {name}: image_id={ci}, camera_id={ci}, size={im.shape[1]}x{im.shape[0]}, POINTS2D=0")

    print("\n=== FULL 4-CAMERA SEQUENCE CHECK ===")
    image_counts = {}
    for cam in CAMERAS:
        files = sorted(images_dir.glob(f"{cam}_*.png"))
        indices = []
        for path in files:
            suffix = path.stem[-4:]
            if not suffix.isdigit():
                fail(f"Unexpected frame filename: {path.name}")
            indices.append(int(suffix))
        if len(files) != EXPECTED_PER_CAMERA:
            fail(f"{cam}: expected {EXPECTED_PER_CAMERA} images, found {len(files)}")
        if indices != list(range(EXPECTED_PER_CAMERA)):
            fail(f"{cam}: frame indices must be exactly 0000..0296, got {indices[:3]}..{indices[-3:]}")
        image_counts[cam] = len(files)
        print(f"{cam}: {len(files)} frames; indices {indices[0]:04d}..{indices[-1]:04d}")

    all_png = list(images_dir.glob("*.png"))
    if len(all_png) != EXPECTED_PER_CAMERA * 4:
        fail(f"Expected 1,188 PNGs exactly, found {len(all_png)}")
    last_time = 296 / ((296 + 1.0) / 10.0)
    print(f"Total images: {len(all_png)}; 4C4D last-frame time formula gives {last_time:.8f}")

    print("\n=== SPARSE POINT-CLOUD CHECK ===")
    xyz, rgb, props = parse_ascii_ply(source_ply)
    print(f"PLY vertices: {len(xyz)}")
    print(f"PLY properties: {props}")
    print("XYZ min (m):", np.round(xyz.min(axis=0), 5).tolist())
    print("XYZ max (m):", np.round(xyz.max(axis=0), 5).tolist())
    print("RGB range:", [int(rgb.min()), int(rgb.max())])
    print("No normals are present; 4C4D fetchPly defaults missing normals to zero.")

    print("\n=== 4C4D INTRINSICS PATCH CHECK ===")
    reader_path = fourc4d / "scene" / "dataset_readers.py"
    reader_text = reader_path.read_text(encoding="utf-8", errors="replace")
    patch_tokens = ["cx = intr.params[2]", "cy = intr.params[3]", "fl_x=focal_length_x", "cx=cx", "cy=cy"]
    patch_ok = all(token in reader_text for token in patch_tokens)
    print("Principal-point/focal-length patch:", "APPLIED" if patch_ok else "NOT DETECTED")
    if not patch_ok:
        print("WARNING: apply scripts/4c4d_preserve_show3d_intrinsics.patch in the 4C4D checkout before loader/training tests.")

    # Make a separate, small probe scene. It contains only the four anchor images,
    # their original camera records, and the existing sparse PLY. The 1,188-image
    # source scene is audited above and is not copied or modified.
    probe_images = out / "images"
    probe_sparse = out / "sparse" / "0"
    probe_sparse.mkdir(parents=True)
    probe_images.mkdir(parents=True)
    for name in ANCHORS:
        shutil.copy2(images_dir / name, probe_images / name)
    for name in ("cameras.bin", "images.bin", "cameras.txt", "images.txt"):
        shutil.copy2(sparse / name, probe_sparse / name)
    shutil.copy2(source_ply, probe_sparse / "points3D.ply")

    # Check that the probe matches 4C4D's expected dataset layout.
    expected_probe_files = [probe_sparse / "cameras.bin", probe_sparse / "images.bin", probe_sparse / "points3D.ply"]
    if not all(p.is_file() for p in expected_probe_files):
        fail("Probe scene is incomplete after copying")
    if len(list(probe_images.glob("*.png"))) != 4:
        fail("Probe scene must contain exactly four anchor images")

    report = {
        "status": "PASS" if patch_ok else "PASS_WITH_INTRINSICS_PATCH_REQUIRED",
        "source_scene": str(scene),
        "source_point_cloud": str(source_ply),
        "probe_scene": str(out),
        "full_sequence_images": len(all_png),
        "images_per_camera": image_counts,
        "anchor_images": ANCHORS,
        "camera_records": len(camera_bin),
        "anchor_image_records": len(image_bin),
        "point_cloud_vertices": int(len(xyz)),
        "point_cloud_properties": props,
        "camera_intrinsics_binary_text_match": True,
        "anchor_extrinsics_binary_text_match": True,
        "all_image_dimensions_match_calibration_for_anchors": True,
        "last_frame_4c4d_time": last_time,
        "principal_point_patch_detected": patch_ok,
        "probe_contains": ["4 anchor PNGs", "cameras.bin", "images.bin", "cameras.txt", "images.txt", "points3D.ply"],
        "limitations": [
            "This is a format and dataset preflight, not execution of the full 4C4D PyTorch/CUDA loader.",
            "The probe scene contains only the four anchor frames; the source scene retains all 1,188 frames.",
            "The 366-point cloud is sparse and has not been shown sufficient for 4DGS initialization.",
            "No point observations are written into the four COLMAP anchor image records; 4C4D's current reader uses these records for camera poses, while the PLY is read separately.",
        ],
    }
    (out / "preflight_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "README_PROBE.txt").write_text(
        "SplatROM -> 4C4D non-destructive loader probe\n\n"
        "Contains four anchor images, copied camera records, and the diagnostic sparse point cloud as points3D.ply.\n"
        "This is a format preflight only; it is not a training dataset and does not modify the original scene.\n",
        encoding="utf-8",
    )

    print("\n=== PROBE SCENE CREATED ===")
    print("Probe:", out)
    print("Point cloud copied as sparse/0/points3D.ply")
    print("Original adapter scene and sparse/0 were not modified.")
    print("Report:", out / "preflight_report.json")
    if not patch_ok:
        print("NEXT: apply the intrinsics patch before attempting to use the 4C4D reader.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}")
        raise
