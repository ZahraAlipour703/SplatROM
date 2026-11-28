from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from plyfile import PlyData

VIEWS = ("rig0", "rig1", "rig2", "rig3")
CAM_COLMAP = {view: f"cam{i:02d}" for i, view in enumerate(VIEWS)}
DEFAULT_FRAMES = "25,222"


def fail(message: str) -> None:
    raise RuntimeError(message)


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        fail(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        fail(f"Expected a JSON object in {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        fail(f"Required JSONL file not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    fail(f"Invalid JSON at {path}:{line_no}: {exc}")
                if not isinstance(row, dict):
                    fail(f"Expected object at {path}:{line_no}")
                rows.append(row)
    return rows


def index_by_sample(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = str(row.get("sample_id", ""))
        if not sid or sid in out:
            fail(f"{label}: missing or duplicate sample_id {sid!r}")
        out[sid] = row
    return out


def project_world_mm(points_world_mm: np.ndarray, camera: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Project SHOW3D rig-world millimeter points using packaged camera calibration."""
    points = np.asarray(points_world_mm, dtype=np.float64).reshape(-1, 3)
    Tcw = np.asarray(camera["T_camera_from_world"], dtype=np.float64)
    K = np.asarray(camera["K"], dtype=np.float64)
    if Tcw.shape != (4, 4) or K.shape != (3, 3):
        fail("Unexpected camera transform or intrinsic matrix shape")
    camera_xyz = points @ Tcw[:3, :3].T + Tcw[:3, 3]
    z = camera_xyz[:, 2]
    uv_h = camera_xyz @ K.T
    uv = uv_h[:, :2] / np.maximum(uv_h[:, 2:3], 1e-12)
    valid = np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 1e-6)
    return uv, valid


def draw_projected_cloud(
    image: np.ndarray,
    cloud_world_mm: np.ndarray,
    cloud_support: list[set[str]],
    num_views: np.ndarray,
    camera: dict[str, Any],
    colmap_camera_name: str,
) -> dict[str, int]:
    h, w = image.shape[:2]
    uv, in_front = project_world_mm(cloud_world_mm, camera)
    supported = np.asarray([colmap_camera_name in names for names in cloud_support], dtype=bool)
    visible = in_front & supported
    inside = visible & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)

    # Color by the number of source views supporting each triangulated point.
    support_colors = {
        2: (0, 220, 255),   # yellow in BGR
        3: (255, 180, 0),   # light blue
        4: (0, 255, 80),    # green
    }
    for point_idx in np.flatnonzero(inside):
        x, y = np.rint(uv[point_idx]).astype(int)
        color = support_colors.get(int(num_views[point_idx]), (255, 255, 255))
        cv2.circle(image, (x, y), 2 if num_views[point_idx] < 4 else 3, color, -1, cv2.LINE_AA)

    return {
        "cloud_points_total_for_frame": int(len(cloud_world_mm)),
        "cloud_points_supported_by_this_view": int(supported.sum()),
        "supported_points_in_front": int((supported & in_front).sum()),
        "supported_points_inside_image": int(inside.sum()),
        "supported_points_outside_image_or_behind": int(supported.sum() - inside.sum()),
    }


def draw_hand(image: np.ndarray, landmarks_mm: np.ndarray, camera: dict[str, Any], color: tuple[int, int, int]) -> dict[str, int]:
    # Standard 21-joint hand topology (wrist + four joints per finger).
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
    ]
    uv, in_front = project_world_mm(landmarks_mm, camera)
    h, w = image.shape[:2]
    inside = in_front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    for a, b in edges:
        if inside[a] and inside[b]:
            p1 = tuple(np.rint(uv[a]).astype(int))
            p2 = tuple(np.rint(uv[b]).astype(int))
            cv2.line(image, p1, p2, color, 2, cv2.LINE_AA)
    for j in np.flatnonzero(inside):
        x, y = np.rint(uv[j]).astype(int)
        cv2.circle(image, (x, y), 4, color, -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), 4, (255, 255, 255), 1, cv2.LINE_AA)
    return {"joints_in_front": int(in_front.sum()), "joints_inside_image": int(inside.sum())}


def draw_object_mesh(
    image: np.ndarray,
    vertices_local_mm: np.ndarray,
    faces: np.ndarray,
    object_row: dict[str, Any],
    camera: dict[str, Any],
    face_stride: int,
) -> dict[str, int]:
    R = np.asarray(object_row["rotation_object_to_world"], dtype=np.float64)
    t = np.asarray(object_row["translation_world_mm"], dtype=np.float64).reshape(1, 3)
    if R.shape != (3, 3) or t.shape != (1, 3):
        fail("Unexpected object pose shape")
    vertices_world = vertices_local_mm @ R.T + t
    uv, in_front = project_world_mm(vertices_world, camera)
    h, w = image.shape[:2]
    face_subset = faces[::max(1, face_stride)]
    drawn = 0
    for tri in face_subset:
        if not bool(np.all(in_front[tri])):
            continue
        tri_uv = uv[tri]
        if not np.isfinite(tri_uv).all():
            continue
        # Skip triangles entirely far outside the image to avoid needless raster work.
        if (tri_uv[:, 0].max() < -100 or tri_uv[:, 0].min() > w + 100
                or tri_uv[:, 1].max() < -100 or tri_uv[:, 1].min() > h + 100):
            continue
        poly = np.rint(tri_uv).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [poly], True, (255, 0, 255), 1, cv2.LINE_AA)
        drawn += 1
    inside = in_front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return {
        "mesh_vertices_in_front": int(in_front.sum()),
        "mesh_vertices_inside_image": int(inside.sum()),
        "mesh_triangles_drawn": int(drawn),
    }


def letterbox(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    tw, th = size
    h, w = image.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    x0, y0 = (tw - nw) // 2, (th - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def main() -> int:
    script_root = Path(__file__).resolve().parents[1]
    default_scene = script_root.parent / "4C4D" / "data" / "SplatROM" / "ISH822_aria_inspecting_3ab0"
    default_package = script_root / "data" / "processed" / "splatrom_v1"

    parser = argparse.ArgumentParser(
        description="Project the full-sequence sparse cloud into source images with SHOW3D hand/object annotations."
    )
    parser.add_argument("--project-root", type=Path, default=script_root)
    parser.add_argument("--scene", type=Path, default=default_scene)
    parser.add_argument("--package", type=Path, default=default_package)
    parser.add_argument("--frames", type=str, default=DEFAULT_FRAMES, help="Adapter frame indices; default: 25,222")
    parser.add_argument("--face-stride", type=int, default=4, help="Draw every Nth object-mesh triangle; default 4")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.face_stride < 1:
        fail("--face-stride must be >= 1")
    frames = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    if not frames or len(set(frames)) != len(frames) or any(x < 0 or x >= 297 for x in frames):
        fail("--frames must contain unique adapter indices in [0,296]")

    scene = args.scene.resolve()
    package = args.package.resolve()
    output = (args.out.resolve() if args.out else scene / "diagnostics" / "cloud_annotation_overlays_v1")
    if output.exists():
        fail(f"Output directory already exists; refusing to overwrite: {output}")

    mapping_path = scene / "frame_mapping.csv"
    cloud_dir = scene / "diagnostics" / "time_aware_cloud_full_v1"
    ply_path = cloud_dir / "time_aware_cloud_pilot.ply"
    cloud_csv_path = cloud_dir / "time_aware_cloud_pilot.csv"
    manifest_path = package / "manifest.jsonl"
    hands_path = package / "annotations" / "hands.jsonl"
    objects_path = package / "annotations" / "objects.jsonl"
    cameras_path = package / "cameras" / "cameras.json"
    mesh_path = package / "geometry" / "object_mesh.npz"

    for path in (mapping_path, ply_path, cloud_csv_path, manifest_path, hands_path, objects_path, cameras_path, mesh_path):
        if not path.is_file():
            fail(f"Required input not found: {path}")

    frame_mapping: dict[int, dict[str, Any]] = {}
    with mapping_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            idx = int(row["adapter_frame_index"])
            item = {"sample_id": str(row["sample_id"]), "source_frame_index": int(row["source_frame_index"]), "time_4c4d": float(row["time_4c4d"])}
            if idx in frame_mapping and frame_mapping[idx] != item:
                fail(f"frame_mapping.csv has inconsistent records for adapter frame {idx}")
            frame_mapping[idx] = item
    for idx in frames:
        if idx not in frame_mapping:
            fail(f"Adapter frame {idx} missing from frame_mapping.csv")

    manifest = index_by_sample(read_jsonl(manifest_path), "manifest")
    hands = index_by_sample(read_jsonl(hands_path), "hands")
    objects = index_by_sample(read_jsonl(objects_path), "objects")
    camera_document = read_json(cameras_path)
    camera_map = camera_document.get("cameras", {})
    if set(camera_map) != set(VIEWS):
        fail(f"Expected camera records {VIEWS}; got {sorted(camera_map)}")

    mesh_data = np.load(mesh_path)
    vertices_local_mm = np.asarray(mesh_data["vertices_object_frame_mm"], dtype=np.float64)
    faces = np.asarray(mesh_data["faces"], dtype=np.int64)
    if vertices_local_mm.ndim != 2 or vertices_local_mm.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        fail("Unexpected object mesh vertex/face array shape")
    if faces.size and (faces.min() < 0 or faces.max() >= len(vertices_local_mm)):
        fail("Object mesh contains out-of-range face indices")

    # Read the native time-aware PLY and its row-aligned CSV metadata.
    ply = PlyData.read(str(ply_path))
    vertex = ply["vertex"]
    xyz_m = np.column_stack([vertex[k] for k in ("x", "y", "z")]).astype(np.float64)
    times = np.asarray(vertex["time"], dtype=np.float64).reshape(-1)
    cloud_world_mm_all = xyz_m * 1000.0
    cloud_rows: list[dict[str, Any]] = []
    with cloud_csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        cloud_rows = list(csv.DictReader(f))
    if len(cloud_rows) != len(cloud_world_mm_all):
        fail(f"PLY/CSV row mismatch: {len(cloud_world_mm_all)} vs {len(cloud_rows)}")
    csv_times = np.asarray([float(r["timestamp_4c4d"]) for r in cloud_rows], dtype=np.float64)
    csv_frames = np.asarray([int(r["frame_index"]) for r in cloud_rows], dtype=np.int32)
    if not np.allclose(times, csv_times, rtol=0.0, atol=2e-6):
        fail("PLY and point CSV timestamps are not row-aligned")
    if not np.isfinite(cloud_world_mm_all).all():
        fail("PLY contains non-finite coordinates")

    num_views = np.asarray([int(r["num_views"]) for r in cloud_rows], dtype=np.int32)
    cloud_support = [set(filter(None, str(r["camera_names"]).split(";"))) for r in cloud_rows]

    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "status": "PASS",
        "frames": [],
        "coordinate_convention": "PLY meters converted to SHOW3D rig-world millimeters; camera T_camera_from_world and K from package cameras.json",
        "point_projection_note": "Only points whose camera_names include the current camera are shown in that camera view. These are 3D projections, not stored original 2D keypoint coordinates.",
        "visual_interpretation_note": "This checks projected spatial alignment visually; it is not an independent accuracy metric and does not test occlusion.",
    }

    for frame_idx in frames:
        ref = frame_mapping[frame_idx]
        sid = ref["sample_id"]
        if sid not in manifest or sid not in hands or sid not in objects:
            fail(f"Missing package record for {sid}")
        hand_row = hands[sid]
        object_row = objects[sid]
        point_mask = csv_frames == frame_idx
        cloud = cloud_world_mm_all[point_mask]
        cloud_nviews = num_views[point_mask]
        cloud_names = [cloud_support[i] for i in np.flatnonzero(point_mask)]
        if len(cloud) == 0:
            fail(f"No point-cloud points for adapter frame {frame_idx}")

        panels: list[np.ndarray] = []
        frame_report: dict[str, Any] = {
            "adapter_frame_index": frame_idx,
            "source_frame_index": ref["source_frame_index"],
            "sample_id": sid,
            "time_4c4d": ref["time_4c4d"],
            "cloud_points": int(len(cloud)),
            "camera_results": {},
        }

        for view_name in VIEWS:
            camera = camera_map[view_name]
            image_rel = manifest[sid]["images"].get(view_name)
            if not image_rel:
                fail(f"Manifest has no image for {sid}/{view_name}")
            image_path = (package / str(image_rel)).resolve()
            try:
                image_path.relative_to(package)
            except ValueError:
                fail(f"Image path escapes package: {image_rel}")
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                fail(f"Could not decode image: {image_path}")
            h, w = image.shape[:2]
            if (w, h) != (int(camera["width"]), int(camera["height"])):
                fail(f"{view_name}: image size {(w, h)} does not match calibration {(camera['width'], camera['height'])}")

            camera_stats = draw_projected_cloud(image, cloud, cloud_names, cloud_nviews, camera, CAM_COLMAP[view_name])

            # Draw sparse object wireframe and the two annotated hand skeletons above the cloud.
            mesh_stats = draw_object_mesh(image, vertices_local_mm, faces, object_row, camera, args.face_stride)
            left = np.asarray(hand_row["left"]["landmarks_world_mm"], dtype=np.float64)
            right = np.asarray(hand_row["right"]["landmarks_world_mm"], dtype=np.float64)
            left_stats = draw_hand(image, left, camera, (255, 80, 30))
            right_stats = draw_hand(image, right, camera, (30, 70, 255))

            label = (
                f"{view_name} | adapter={frame_idx:03d} source={ref['source_frame_index']} "
                f"t={ref['time_4c4d']:.3f}s | cloud={len(cloud)}"
            )
            cv2.rectangle(image, (0, 0), (w, 38), (20, 20, 20), -1)
            cv2.putText(image, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.putText(image, "cloud: 2-view yellow / 3-view blue / 4-view green", (12, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(image, "mesh: magenta | left hand: cyan | right hand: red", (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)

            frame_report["camera_results"][view_name] = {
                **camera_stats,
                **mesh_stats,
                "left_hand": left_stats,
                "right_hand": right_stats,
                "image_width": w,
                "image_height": h,
                "image_path": str(image_path),
            }
            view_output = output / f"adapter_{frame_idx:03d}_{view_name}.png"
            if not cv2.imwrite(str(view_output), image):
                fail(f"Could not save overlay: {view_output}")
            panels.append(letterbox(image, (640, 512)))

        # 2x2 contact sheet. Each panel preserves its source aspect ratio.
        montage = np.zeros((1024, 1280, 3), dtype=np.uint8)
        montage[0:512, 0:640] = panels[0]
        montage[0:512, 640:1280] = panels[1]
        montage[512:1024, 0:640] = panels[2]
        montage[512:1024, 640:1280] = panels[3]
        montage_path = output / f"overlay_adapter_{frame_idx:03d}_source_{ref['source_frame_index']:04d}.png"
        if not cv2.imwrite(str(montage_path), montage):
            fail(f"Could not save montage: {montage_path}")
        frame_report["montage"] = str(montage_path)
        report["frames"].append(frame_report)
        print(f"Rendered adapter frame {frame_idx} (source {ref['source_frame_index']}): {len(cloud)} points")

    report_path = output / "cloud_annotation_overlay_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== CLOUD / ANNOTATION OVERLAYS COMPLETE ===")
    print(f"Output directory: {output}")
    print(f"Report: {report_path}")
    print("Montages:")
    for item in report["frames"]:
        print(f"  {item['montage']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        import sys
        print(f"CLOUD ANNOTATION OVERLAY FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
