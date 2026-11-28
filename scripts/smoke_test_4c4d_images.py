from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

DEFAULT_SCENE = Path(
    r"D:\zra\PROJECTS\Github\4C4D\data\SplatROM\ISH822_aria_inspecting_3ab0"
)
DEFAULT_OUT = (
    DEFAULT_SCENE
    / "diagnostics"
    / "4c4d_image_loader_v1"
    / "image_loader_report.json"
)
IMAGE_RE = re.compile(r"^(cam\d{2})_(\d{4})\.png$", re.IGNORECASE)


def parse_camera_table(path: Path) -> dict[str, dict]:
    """Read camera dimensions and PINHOLE calibration from COLMAP cameras.txt."""
    by_id: dict[int, dict] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 8:
            raise ValueError(f"Malformed camera record: {line}")
        camera_id = int(p[0])
        model = p[1]
        width, height = int(p[2]), int(p[3])
        params = [float(x) for x in p[4:]]
        if model == "PINHOLE":
            if len(params) != 4:
                raise ValueError(f"Expected 4 PINHOLE parameters: {line}")
            fx, fy, cx, cy = params
        elif model == "SIMPLE_PINHOLE":
            if len(params) != 3:
                raise ValueError(f"Expected 3 SIMPLE_PINHOLE parameters: {line}")
            fx, cx, cy = params
            fy = fx
        else:
            raise ValueError(f"Unsupported 4C4D camera model {model!r}")
        by_id[camera_id] = {
            "camera_id": camera_id,
            "model": model,
            "width": width,
            "height": height,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
        }
    return by_id


def parse_anchor_camera_names(path: Path, cameras: dict[int, dict]) -> dict[str, dict]:
    """Map camera prefixes (cam00, ...) to their calibrated dimensions."""
    mapping: dict[str, dict] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 10:
            continue
        try:
            camera_id = int(p[8])
        except ValueError:
            continue
        image_name = p[9]
        prefix = image_name.split("_")[0]
        if camera_id not in cameras:
            raise ValueError(f"Image {image_name} references missing camera ID {camera_id}")
        if prefix in mapping:
            raise ValueError(f"Duplicate anchor camera prefix: {prefix}")
        mapping[prefix] = cameras[camera_id]
    if not mapping:
        raise ValueError(f"No anchor image camera records parsed from {path}")
    return mapping


def target_size(width: int, height: int, resolution: float) -> tuple[int, int]:
    """Mirror 4C4D utils/camera_utils.py loadCam resolution handling."""
    if resolution in (1, 2, 3, 4, 8):
        scale = float(resolution)
    elif resolution == -1:
        global_down = width / 1600.0 if width > 1600 else 1.0
        scale = global_down
    elif resolution > 0:
        scale = width / float(resolution)
    else:
        raise ValueError("resolution must be -1, 1, 2, 3, 4, 8, or a positive target width")
    return max(1, round(width / scale)), max(1, round(height / scale))


def process_like_4c4d(img: np.ndarray, white_background: bool) -> np.ndarray:
    """Mirror CameraDataset._load_and_process_image from 4C4D."""
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError(f"Expected an RGB/BGR or RGBA/BGRA image, got shape {img.shape}")
    if img.dtype != np.uint8:
        raise ValueError(f"Expected uint8 PNG data, got dtype {img.dtype}")

    arr = img.astype(np.float32) / 255.0
    bg = np.array([1.0, 1.0, 1.0] if white_background else [0.0, 0.0, 0.0], dtype=np.float32)
    if arr.shape[2] == 4:
        rgb = arr[:, :, 2::-1]
        alpha = arr[:, :, 3:4]
        output = rgb * alpha + bg * (1.0 - alpha)
    else:
        output = arr[:, :, 2::-1]
    return output


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CPU-only validation of the 4C4D lazy OpenCV image-loading/preprocessing path."
    )
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--resolution",
        type=float,
        default=-1,
        help="Mirror 4C4D loadCam: -1=default, 1=full, 2=half, or target width such as 1600.",
    )
    parser.add_argument("--white-background", action="store_true")
    parser.add_argument("--expected-frames-per-camera", type=int, default=297)
    args = parser.parse_args()

    scene = args.scene.resolve()
    image_dir = scene / "images"
    sparse0 = scene / "sparse" / "0"
    cameras_txt = sparse0 / "cameras.txt"
    images_txt = sparse0 / "images.txt"

    for p in (image_dir, cameras_txt, images_txt):
        if not p.exists():
            raise FileNotFoundError(p)

    cameras = parse_camera_table(cameras_txt)
    camera_by_prefix = parse_anchor_camera_names(images_txt, cameras)

    image_paths = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not image_paths:
        raise RuntimeError(f"No PNG images found in {image_dir}")

    frame_indices: dict[str, list[int]] = defaultdict(list)
    channel_counts = Counter()
    dtype_counts = Counter()
    per_camera: dict[str, dict] = {}
    dimension_mismatches = []
    decode_failures = []
    preprocessing_failures = []
    min_values, max_values = [], []
    total_pixels = 0
    resized_shapes = set()
    decoded_bytes_estimate = 0

    for idx, path in enumerate(image_paths, start=1):
        match = IMAGE_RE.match(path.name)
        if not match:
            decode_failures.append({"image": path.name, "error": "filename does not match camNN_NNNN.png"})
            continue
        prefix, frame_text = match.groups()
        frame_index = int(frame_text)
        frame_indices[prefix].append(frame_index)
        expected = camera_by_prefix.get(prefix)
        if expected is None:
            decode_failures.append({"image": path.name, "error": f"no anchor calibration for {prefix}"})
            continue

        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            decode_failures.append({"image": path.name, "error": "cv2.imread returned None"})
            continue
        if img.ndim != 3:
            decode_failures.append({"image": path.name, "error": f"unsupported dimensionality {img.shape}"})
            continue

        height, width = img.shape[:2]
        channels = int(img.shape[2])
        channel_counts[str(channels)] += 1
        dtype_counts[str(img.dtype)] += 1
        decoded_bytes_estimate += int(img.nbytes)
        total_pixels += int(width * height)

        if width != expected["width"] or height != expected["height"]:
            dimension_mismatches.append({
                "image": path.name,
                "expected_wh": [expected["width"], expected["height"]],
                "actual_wh": [width, height],
            })

        try:
            output_w, output_h = target_size(width, height, args.resolution)
            resized = cv2.resize(img, (output_w, output_h), interpolation=cv2.INTER_LINEAR)
            processed = process_like_4c4d(resized, args.white_background)
            if processed.shape != (output_h, output_w, 3):
                raise ValueError(f"processed shape is {processed.shape}, expected {(output_h, output_w, 3)}")
            if not np.isfinite(processed).all():
                raise ValueError("processed image contains NaN or Inf")
            if processed.min() < -1e-6 or processed.max() > 1.0 + 1e-6:
                raise ValueError(f"processed range [{processed.min()}, {processed.max()}] is outside [0,1]")
            resized_shapes.add((output_h, output_w))
            min_values.append(float(processed.min()))
            max_values.append(float(processed.max()))
        except Exception as exc:
            preprocessing_failures.append({"image": path.name, "error": str(exc)})

        if prefix not in per_camera:
            per_camera[prefix] = {
                "frames": 0,
                "source_wh": [width, height],
                "expected_wh": [expected["width"], expected["height"]],
                "processed_wh": [output_w, output_h] if "output_w" in locals() else None,
            }
        per_camera[prefix]["frames"] += 1

        if idx % 100 == 0:
            print(f"Checked {idx}/{len(image_paths)} images...", flush=True)

    counts_ok = (
        len(per_camera) == len(camera_by_prefix)
        and all(v["frames"] == args.expected_frames_per_camera for v in per_camera.values())
    )
    contiguous_ok = True
    for prefix, indices in frame_indices.items():
        values = sorted(indices)
        expected_values = list(range(args.expected_frames_per_camera))
        if values != expected_values:
            contiguous_ok = False
            break

    passed = (
        not decode_failures
        and not preprocessing_failures
        and not dimension_mismatches
        and counts_ok
        and contiguous_ok
        and len(image_paths) == len(camera_by_prefix) * args.expected_frames_per_camera
    )

    report = {
        "status": "PASS" if passed else "FAIL",
        "test_type": "cpu_opencv_full_sequence_image_decode_and_4c4d_preprocessing_smoke_test",
        "scene": str(scene),
        "images_dir": str(image_dir),
        "image_count": len(image_paths),
        "camera_count": len(camera_by_prefix),
        "expected_frames_per_camera": args.expected_frames_per_camera,
        "per_camera": per_camera,
        "per_camera_frame_counts": {k: len(v) for k, v in sorted(frame_indices.items())},
        "frame_indices_contiguous_from_zero": contiguous_ok,
        "all_images_decoded": not decode_failures,
        "all_images_match_calibration_dimensions": not dimension_mismatches,
        "all_images_passed_4c4d_preprocessing": not preprocessing_failures,
        "channel_counts": dict(channel_counts),
        "dtype_counts": dict(dtype_counts),
        "processed_image_shapes_hwc": [[h, w, 3] for h, w in sorted(resized_shapes)],
        "processed_pixel_range_global": [min(min_values), max(max_values)] if min_values else None,
        "total_source_pixels": total_pixels,
        "sum_of_decoded_image_bytes_sequential_estimate": decoded_bytes_estimate,
        "resolution_argument": args.resolution,
        "white_background": args.white_background,
        "dataloader_required_for_4c4d_custom_images": True,
        "dataloader_note": (
            "4C4D readColmapCameras leaves CameraInfo.image=None. For this custom image directory, "
            "Scene construction must use --dataloader so CameraDataset loads image_path lazily; "
            "without it loadCam attempts PILtoTorch(None)."
        ),
        "errors": {
            "decode_or_filename": decode_failures[:20],
            "dimension_mismatches": dimension_mismatches[:20],
            "preprocessing": preprocessing_failures[:20],
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": [
            "CPU-only test; does not construct the complete CUDA training Scene or execute rasterization.",
            "Mirrors the OpenCV resize and BGR/BGRA-to-RGB preprocessing in 4C4D utils/data_utils.py.",
            "Does not test photometric calibration, temporal reconstruction quality, or Gaussian optimization.",
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {args.out}. Use --out with a new filename.")
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== IMAGE LOADER SMOKE TEST ===")
    print(f"Status: {report['status']}")
    print(f"Images: {len(image_paths)}")
    print(f"Camera counts: {report['per_camera_frame_counts']}")
    print(f"Channels: {dict(channel_counts)}; dtypes: {dict(dtype_counts)}")
    print(f"Dimension mismatches: {len(dimension_mismatches)}")
    print(f"Decode/filename errors: {len(decode_failures)}")
    print(f"Preprocessing errors: {len(preprocessing_failures)}")
    print(f"Report: {args.out}")
    print("\nNOTE: Use --dataloader for 4C4D Scene construction with this dataset.")
    return 0 if passed else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
