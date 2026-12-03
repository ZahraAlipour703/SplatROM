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
THRESHOLDS_PX = (5.0, 10.0, 20.0, 40.0)
HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def fail(message: str) -> None:
    raise RuntimeError(message)


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        fail(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        fail(f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        fail(f"Required JSONL file not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"Invalid JSON at {path}:{line_number}: {exc}")
            if not isinstance(row, dict):
                fail(f"Expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def index_by_sample(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = str(row.get("sample_id", ""))
        if not sid or sid in result:
            fail(f"{label}: missing or duplicate sample_id {sid!r}")
        result[sid] = row
    return result


def project(points_world_mm: np.ndarray, camera: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points_world_mm, dtype=np.float64).reshape(-1, 3)
    Tcw = np.asarray(camera["T_camera_from_world"], dtype=np.float64)
    K = np.asarray(camera["K"], dtype=np.float64)
    if Tcw.shape != (4, 4) or K.shape != (3, 3):
        fail("Camera transform or K has an unexpected shape")
    xyz = points @ Tcw[:3, :3].T + Tcw[:3, 3]
    z = xyz[:, 2]
    uvh = xyz @ K.T
    uv = uvh[:, :2] / np.maximum(uvh[:, 2:3], 1e-12)
    valid = np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 1e-6)
    return uv, z, valid


def percentile_summary(values: np.ndarray) -> dict[str, float | int | None]:
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"count": 0, "mean": None, "median": None, "p90": None, "p95": None, "max": None}
    return {
        "count": int(len(a)),
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "max": float(np.max(a)),
    }


def threshold_fractions(values: np.ndarray, thresholds: tuple[float, ...] = THRESHOLDS_PX) -> dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {str(int(t)): 0.0 for t in thresholds}
    return {str(int(t)): float(np.mean(a <= t)) for t in thresholds}


def nearest_2d(query: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(query, dtype=np.float64).reshape(-1, 2)
    r = np.asarray(reference, dtype=np.float64).reshape(-1, 2)
    if len(q) == 0 or len(r) == 0:
        return np.full(len(q), np.nan), np.full(len(q), -1, dtype=np.int64)
    # Chunk over queries to keep memory bounded on 8 GB machines.
    distances = np.empty(len(q), dtype=np.float64)
    indices = np.empty(len(q), dtype=np.int64)
    for start in range(0, len(q), 256):
        block = q[start:start + 256]
        d2 = np.sum((block[:, None, :] - r[None, :, :]) ** 2, axis=2)
        idx = np.argmin(d2, axis=1)
        distances[start:start + len(block)] = np.sqrt(d2[np.arange(len(block)), idx])
        indices[start:start + len(block)] = idx
    return distances, indices


def point_to_skeleton_polyline(points: np.ndarray, joints: np.ndarray, valid_joints: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    jts = np.asarray(joints, dtype=np.float64).reshape(-1, 2)
    segments = [(a, b) for a, b in HAND_EDGES if valid_joints[a] and valid_joints[b]]
    if not segments:
        d, _ = nearest_2d(pts, jts[valid_joints])
        return d
    out = np.full(len(pts), np.inf, dtype=np.float64)
    for a, b in segments:
        p0, p1 = jts[a], jts[b]
        v = p1 - p0
        denom = float(np.dot(v, v))
        if denom <= 1e-12:
            dist = np.linalg.norm(pts - p0[None, :], axis=1)
        else:
            t = np.clip(((pts - p0[None, :]) @ v) / denom, 0.0, 1.0)
            closest = p0[None, :] + t[:, None] * v[None, :]
            dist = np.linalg.norm(pts - closest, axis=1)
        out = np.minimum(out, dist)
    # Also include joints in case a joint has no drawable incident edge.
    valid = jts[valid_joints]
    if len(valid):
        d, _ = nearest_2d(pts, valid)
        out = np.minimum(out, d)
    return out


def mask_from_mesh(uv: np.ndarray, z_valid: np.ndarray, faces: np.ndarray, width: int, height: int) -> tuple[np.ndarray, int]:
    mask = np.zeros((height, width), dtype=np.uint8)
    drawn = 0
    for tri in faces:
        if not bool(np.all(z_valid[tri])):
            continue
        tri_uv = uv[tri]
        if not np.isfinite(tri_uv).all():
            continue
        # Clip only triangles fully reasonably close to the viewport. All vertices
        # are expected inside for this scene; skip extreme projected outliers.
        if (tri_uv[:, 0].max() < -width or tri_uv[:, 0].min() > 2 * width
                or tri_uv[:, 1].max() < -height or tri_uv[:, 1].min() > 2 * height):
            continue
        poly = np.rint(tri_uv).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillConvexPoly(mask, poly, 255, lineType=cv2.LINE_8)
        drawn += 1
    return mask, drawn


def main() -> int:
    script_root = Path(__file__).resolve().parents[1]
    default_scene = script_root.parent / "4C4D" / "data" / "SplatROM" / "ISH822_aria_inspecting_3ab0"
    default_package = script_root / "data" / "processed" / "splatrom_v1"

    parser = argparse.ArgumentParser(description="Quantify 2D projected cloud coverage of annotated hands and object.")
    parser.add_argument("--scene", type=Path, default=default_scene)
    parser.add_argument("--package", type=Path, default=default_package)
    parser.add_argument("--frames", type=str, default="25,222", help="Adapter frame indices; defaults to 25,222")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    frames = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    if not frames or len(set(frames)) != len(frames) or any(x < 0 or x >= 297 for x in frames):
        fail("--frames must contain unique adapter frame indices in [0,296]")

    scene = args.scene.resolve()
    package = args.package.resolve()
    output = args.out.resolve() if args.out else scene / "diagnostics" / "projected_2d_coverage_v1"
    if output.exists():
        fail(f"Output already exists; refusing to overwrite: {output}")

    mapping: dict[int, dict[str, Any]] = {}
    with (scene / "frame_mapping.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            idx = int(row["adapter_frame_index"])
            val = {"sample_id": str(row["sample_id"]), "source_frame_index": int(row["source_frame_index"]), "time_4c4d": float(row["time_4c4d"])}
            if idx in mapping and mapping[idx] != val:
                fail(f"Conflicting frame mapping at adapter index {idx}")
            mapping[idx] = val
    for idx in frames:
        if idx not in mapping:
            fail(f"frame_mapping.csv has no adapter frame {idx}")

    manifest = index_by_sample(read_jsonl(package / "manifest.jsonl"), "manifest")
    hands = index_by_sample(read_jsonl(package / "annotations" / "hands.jsonl"), "hands")
    objects = index_by_sample(read_jsonl(package / "annotations" / "objects.jsonl"), "objects")
    camera_doc = read_json(package / "cameras" / "cameras.json")
    camera_map = camera_doc.get("cameras", {})
    if set(camera_map) != set(VIEWS):
        fail(f"Expected cameras {VIEWS}; got {sorted(camera_map)}")

    mesh_data = np.load(package / "geometry" / "object_mesh.npz")
    vertices_local = np.asarray(mesh_data["vertices_object_frame_mm"], dtype=np.float64)
    faces = np.asarray(mesh_data["faces"], dtype=np.int64)
    if vertices_local.ndim != 2 or vertices_local.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        fail("Unexpected object mesh shape")

    cloud_dir = scene / "diagnostics" / "time_aware_cloud_full_v1"
    ply_path = cloud_dir / "time_aware_cloud_pilot.ply"
    csv_path = cloud_dir / "time_aware_cloud_pilot.csv"
    ply = PlyData.read(str(ply_path))
    vertex = ply["vertex"]
    cloud_m = np.column_stack([vertex[k] for k in ("x", "y", "z")]).astype(np.float64)
    ply_time = np.asarray(vertex["time"], dtype=np.float64).reshape(-1)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        cloud_rows = list(csv.DictReader(stream))
    if len(cloud_rows) != len(cloud_m):
        fail(f"PLY/CSV row count mismatch: {len(cloud_m)} vs {len(cloud_rows)}")
    csv_time = np.asarray([float(r["timestamp_4c4d"]) for r in cloud_rows], dtype=np.float64)
    if not np.allclose(ply_time, csv_time, rtol=0.0, atol=2e-6):
        fail("PLY/CSV timestamps are not row-aligned")
    cloud_mm_all = cloud_m * 1000.0
    frame_ids = np.asarray([int(r["frame_index"]) for r in cloud_rows], dtype=np.int32)
    view_names = [set(filter(None, str(r["camera_names"]).split(";"))) for r in cloud_rows]
    n_views = np.asarray([int(r["num_views"]) for r in cloud_rows], dtype=np.int32)

    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "status": "PASS",
        "metric_scope": "2D projection-space association only; no semantic point labels or occlusion test",
        "frames": [],
        "thresholds_px": list(THRESHOLDS_PX),
        "interpretation_warning": "A small 2D distance does not prove 3D surface membership. Hand depth gaps and object vertex depth gaps are included as supplementary checks.",
    }
    csv_out: list[dict[str, Any]] = []

    for frame_idx in frames:
        ref = mapping[frame_idx]
        sid = ref["sample_id"]
        if sid not in manifest or sid not in hands or sid not in objects:
            fail(f"Missing annotation/manifest records for {sid}")
        mask = frame_ids == frame_idx
        cloud = cloud_mm_all[mask]
        point_views = [view_names[i] for i in np.flatnonzero(mask)]
        point_nviews = n_views[mask]
        if not len(cloud):
            fail(f"No cloud points for adapter frame {frame_idx}")

        hand_row = hands[sid]
        object_row = objects[sid]
        R = np.asarray(object_row["rotation_object_to_world"], dtype=np.float64)
        t = np.asarray(object_row["translation_world_mm"], dtype=np.float64).reshape(1, 3)
        object_world = vertices_local @ R.T + t

        frame_result: dict[str, Any] = {
            "adapter_frame_index": frame_idx,
            "source_frame_index": ref["source_frame_index"],
            "sample_id": sid,
            "cloud_point_count": int(len(cloud)),
            "per_camera": {},
        }

        for view in VIEWS:
            cam = camera_map[view]
            width, height = int(cam["width"]), int(cam["height"])
            cam_name = CAM_COLMAP[view]
            support = np.asarray([cam_name in s for s in point_views], dtype=bool)
            cloud_uv_all, cloud_z_all, cloud_front = project(cloud, cam)
            cloud_inside = cloud_front & (cloud_uv_all[:, 0] >= 0) & (cloud_uv_all[:, 0] < width) & (cloud_uv_all[:, 1] >= 0) & (cloud_uv_all[:, 1] < height)
            keep = support & cloud_inside
            cloud_uv = cloud_uv_all[keep]
            cloud_z = cloud_z_all[keep]
            cloud_views_count = point_nviews[keep]

            # Hand skeleton projection and association.
            hand_results: dict[str, Any] = {}
            for side in ("left", "right"):
                joints_world = np.asarray(hand_row[side]["landmarks_world_mm"], dtype=np.float64)
                joints_uv, joints_z, joints_front = project(joints_world, cam)
                joints_inside = joints_front & (joints_uv[:, 0] >= 0) & (joints_uv[:, 0] < width) & (joints_uv[:, 1] >= 0) & (joints_uv[:, 1] < height)
                d_joint, nearest_cloud_idx = nearest_2d(joints_uv[joints_inside], cloud_uv)
                abs_dz = np.full(len(d_joint), np.nan, dtype=np.float64)
                valid_near = nearest_cloud_idx >= 0
                if np.any(valid_near):
                    joint_indices = np.flatnonzero(joints_inside)
                    abs_dz[valid_near] = np.abs(joints_z[joint_indices[valid_near]] - cloud_z[nearest_cloud_idx[valid_near]])
                d_skeleton = point_to_skeleton_polyline(cloud_uv, joints_uv, joints_inside) if len(cloud_uv) else np.empty(0)
                hand_results[side] = {
                    "projected_joints_inside_image": int(joints_inside.sum()),
                    "joint_to_nearest_supported_cloud_pixel_distance_px": percentile_summary(d_joint),
                    "nearest_cloud_depth_gap_mm_for_each_joint": percentile_summary(abs_dz),
                    "joint_fraction_with_cloud_within_px": threshold_fractions(d_joint),
                    "cloud_point_to_2d_skeleton_distance_px": percentile_summary(d_skeleton),
                    "cloud_point_fraction_within_skeleton_px": threshold_fractions(d_skeleton),
                }
                for metric, vals in (
                    ("joint_to_cloud_median_px", d_joint),
                    ("joint_nearest_cloud_depth_gap_median_mm", abs_dz),
                    ("cloud_to_skeleton_median_px", d_skeleton),
                ):
                    csv_out.append({"adapter_frame_index": frame_idx, "source_frame_index": ref["source_frame_index"], "view": view, "metric": f"{side}_{metric}", "count": int(np.isfinite(vals).sum()), "median": float(np.nanmedian(vals)) if np.isfinite(vals).any() else ""})

            # Object: fill projected mesh triangles to construct an image-space silhouette mask.
            mesh_uv, mesh_z, mesh_front = project(object_world, cam)
            silhouette, triangles_drawn = mask_from_mesh(mesh_uv, mesh_front, faces, width, height)
            if np.any(silhouette):
                distance_to_silhouette = cv2.distanceTransform((silhouette == 0).astype(np.uint8), cv2.DIST_L2, 3)
                cloud_px = np.rint(cloud_uv).astype(np.int32) if len(cloud_uv) else np.empty((0, 2), dtype=np.int32)
                cloud_px[:, 0] = np.clip(cloud_px[:, 0], 0, width - 1) if len(cloud_px) else cloud_px[:, 0]
                cloud_px[:, 1] = np.clip(cloud_px[:, 1], 0, height - 1) if len(cloud_px) else cloud_px[:, 1]
                cloud_to_silhouette = distance_to_silhouette[cloud_px[:, 1], cloud_px[:, 0]] if len(cloud_px) else np.empty(0)
            else:
                cloud_to_silhouette = np.full(len(cloud_uv), np.nan)
            mesh_inside = mesh_front & (mesh_uv[:, 0] >= 0) & (mesh_uv[:, 0] < width) & (mesh_uv[:, 1] >= 0) & (mesh_uv[:, 1] < height)
            d_mesh_vertex, nearest_cloud_vertex_idx = nearest_2d(mesh_uv[mesh_inside], cloud_uv)
            mesh_dz = np.full(len(d_mesh_vertex), np.nan, dtype=np.float64)
            valid_vertex_near = nearest_cloud_vertex_idx >= 0
            if np.any(valid_vertex_near):
                vertex_indices = np.flatnonzero(mesh_inside)
                mesh_dz[valid_vertex_near] = np.abs(mesh_z[vertex_indices[valid_vertex_near]] - cloud_z[nearest_cloud_vertex_idx[valid_vertex_near]])

            support_dist = {str(k): int(np.sum(cloud_views_count == k)) for k in (2, 3, 4)}
            view_result = {
                "supported_cloud_points_inside_image": int(len(cloud_uv)),
                "support_view_count_distribution": support_dist,
                "hand_association": hand_results,
                "object_association": {
                    "projected_mesh_vertices_inside_image": int(mesh_inside.sum()),
                    "projected_mesh_triangles_rasterized": int(triangles_drawn),
                    "projected_mesh_silhouette_fraction_of_image": float(np.mean(silhouette > 0)),
                    "cloud_to_projected_object_silhouette_distance_px": percentile_summary(cloud_to_silhouette),
                    "cloud_fraction_within_object_silhouette_px": threshold_fractions(cloud_to_silhouette),
                    "mesh_vertex_to_nearest_supported_cloud_pixel_distance_px": percentile_summary(d_mesh_vertex),
                    "nearest_cloud_depth_gap_mm_for_each_mesh_vertex": percentile_summary(mesh_dz),
                    "mesh_vertex_fraction_with_cloud_within_px": threshold_fractions(d_mesh_vertex),
                },
            }
            frame_result["per_camera"][view] = view_result

            for metric, vals in (
                ("object_cloud_to_silhouette_median_px", cloud_to_silhouette),
                ("object_mesh_vertex_to_cloud_median_px", d_mesh_vertex),
                ("object_mesh_vertex_nearest_cloud_depth_gap_median_mm", mesh_dz),
            ):
                csv_out.append({"adapter_frame_index": frame_idx, "source_frame_index": ref["source_frame_index"], "view": view, "metric": metric, "count": int(np.isfinite(vals).sum()), "median": float(np.nanmedian(vals)) if np.isfinite(vals).any() else ""})

        report["frames"].append(frame_result)
        print(f"Audited adapter {frame_idx} / source {ref['source_frame_index']}: {len(cloud)} cloud points")

    report_path = output / "projected_2d_coverage_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_path = output / "projected_2d_coverage_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["adapter_frame_index", "source_frame_index", "view", "metric", "count", "median"])
        writer.writeheader()
        writer.writerows(csv_out)
    print("\n=== PROJECTED 2D COVERAGE AUDIT COMPLETE ===")
    print("Report:", report_path)
    print("CSV:", csv_path)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        import sys
        print(f"PROJECTED 2D COVERAGE AUDIT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
