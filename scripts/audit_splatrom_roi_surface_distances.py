from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


VIEWS = ("rig0", "rig1", "rig2", "rig3")
THRESHOLDS_MM = (5.0, 10.0, 20.0, 50.0, 100.0)
BLOCK_SIZE = 24


def fail(message: str) -> None:
    raise RuntimeError(message)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        fail(f"Required file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"Invalid JSON at {path}:{line_no}: {exc}")
            if not isinstance(value, dict):
                fail(f"Expected JSON object at {path}:{line_no}")
            rows.append(value)
    return rows


def index_by_sample(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = str(row.get("sample_id", ""))
        if not sid or sid in result:
            fail(f"{label}: missing or duplicate sample_id {sid!r}")
        result[sid] = row
    return result


def finite_array(value: Any, shape: tuple[int, ...] | None, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if shape is not None and array.shape != shape:
        fail(f"{label}: expected shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        fail(f"{label}: contains NaN or infinity")
    return array


def point_segment_distance(point: np.ndarray, joints: np.ndarray) -> float:
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
        (15, 16), (0, 17), (17, 18), (18, 19), (19, 20),
    )
    best = float("inf")
    for a, b in edges:
        start, end = joints[a], joints[b]
        direction = end - start
        denom = float(np.dot(direction, direction))
        if denom <= 1e-12:
            distance = float(np.linalg.norm(point - start))
        else:
            u = float(np.clip(np.dot(point - start, direction) / denom, 0.0, 1.0))
            closest = start + u * direction
            distance = float(np.linalg.norm(point - closest))
        best = min(best, distance)
    return best


def point_to_triangle_block(points: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Euclidean closest-point distances for P points against F nondegenerate triangles.

    Uses the Voronoi-region tests from the standard closest-point-on-triangle algorithm.
    Returns a (P,) array of minimum distances and the corresponding global triangle indices
    within the supplied triangles array.
    """
    n_points = len(points)
    n_triangles = len(triangles)
    if n_points == 0 or n_triangles == 0:
        return np.full(n_points, np.inf), np.full(n_points, -1, dtype=np.int64)

    P = points[:, None, :]                 # (P, 1, 3)
    A = triangles[None, :, 0, :]           # (1, F, 3)
    B = triangles[None, :, 1, :]
    C = triangles[None, :, 2, :]
    AB = B - A
    AC = C - A
    AP = P - A

    d1 = np.sum(AB * AP, axis=2)
    d2 = np.sum(AC * AP, axis=2)
    closest = np.empty((n_points, n_triangles, 3), dtype=np.float64)
    assigned = np.zeros((n_points, n_triangles), dtype=bool)

    # Vertex A region.
    mask = (d1 <= 0.0) & (d2 <= 0.0)
    closest[mask] = np.broadcast_to(A, closest.shape)[mask]
    assigned |= mask

    # Vertex B region.
    BP = P - B
    d3 = np.sum(AB * BP, axis=2)
    d4 = np.sum(AC * BP, axis=2)
    mask = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
    closest[mask] = np.broadcast_to(B, closest.shape)[mask]
    assigned |= mask

    # Edge AB region.
    vc = d1 * d4 - d3 * d2
    mask = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    denom = np.maximum(d1 - d3, 1e-30)
    v = d1 / denom
    q_ab = A + v[:, :, None] * AB
    closest[mask] = np.broadcast_to(q_ab, closest.shape)[mask]
    assigned |= mask

    # Vertex C region.
    CP = P - C
    d5 = np.sum(AB * CP, axis=2)
    d6 = np.sum(AC * CP, axis=2)
    mask = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
    closest[mask] = np.broadcast_to(C, closest.shape)[mask]
    assigned |= mask

    # Edge AC region.
    vb = d5 * d2 - d1 * d6
    mask = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    denom = np.maximum(d2 - d6, 1e-30)
    w = d2 / denom
    q_ac = A + w[:, :, None] * AC
    closest[mask] = np.broadcast_to(q_ac, closest.shape)[mask]
    assigned |= mask

    # Edge BC region.
    va = d3 * d6 - d5 * d4
    d4_minus_d3 = d4 - d3
    d5_minus_d6 = d5 - d6
    mask = (~assigned) & (va <= 0.0) & (d4_minus_d3 >= 0.0) & (d5_minus_d6 >= 0.0)
    denom = np.maximum(d4_minus_d3 + d5_minus_d6, 1e-30)
    w = d4_minus_d3 / denom
    q_bc = B + w[:, :, None] * (C - B)
    closest[mask] = np.broadcast_to(q_bc, closest.shape)[mask]
    assigned |= mask

    # Face interior region.
    mask = ~assigned
    denom = np.maximum(va + vb + vc, 1e-30)
    inv = 1.0 / denom
    v = vb * inv
    w = vc * inv
    q_face = A + v[:, :, None] * AB + w[:, :, None] * AC
    closest[mask] = np.broadcast_to(q_face, closest.shape)[mask]

    diff = P - closest
    distances = np.sqrt(np.sum(diff * diff, axis=2))
    best_idx = np.argmin(distances, axis=1)
    best_distance = distances[np.arange(n_points), best_idx]
    return best_distance, best_idx


def point_to_mesh(points: np.ndarray, triangles: np.ndarray, block_size: int = BLOCK_SIZE) -> tuple[np.ndarray, np.ndarray]:
    out_distance = np.empty(len(points), dtype=np.float64)
    out_index = np.empty(len(points), dtype=np.int64)
    for start in range(0, len(points), block_size):
        end = min(start + block_size, len(points))
        d, idx = point_to_triangle_block(points[start:end], triangles)
        out_distance[start:end] = d
        out_index[start:end] = idx
    return out_distance, out_index


def describe(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"count": 0}
    return {
        "count": int(len(values)),
        "mean_mm": float(np.mean(values)),
        "median_mm": float(np.median(values)),
        "p90_mm": float(np.percentile(values, 90)),
        "p95_mm": float(np.percentile(values, 95)),
        "max_mm": float(np.max(values)),
        "fraction_within_threshold_mm": {
            str(int(t)): float(np.mean(values <= t)) for t in THRESHOLDS_MM
        },
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    default_scene = root.parent / "4C4D" / "data" / "SplatROM" / "ISH822_aria_inspecting_3ab0"
    package = root / "data" / "processed" / "splatrom_v1"
    input_dir = root / "diagnostics" / "roi_multiview_cloud_v1"
    output_dir = root / "diagnostics" / "roi_surface_validation_v1"

    scene = default_scene
    tracks_path = input_dir / "roi_multiview_tracks.csv"
    mesh_path = package / "geometry" / "object_mesh.npz"
    hands_path = package / "annotations" / "hands.jsonl"
    objects_path = package / "annotations" / "objects.jsonl"

    print("SplatROM ROI surface-distance validation")
    print("Scene:", scene)
    print("Input tracks:", tracks_path)
    print("Package:", package)

    for path in (scene / "frame_mapping.csv", tracks_path, mesh_path, hands_path, objects_path):
        if not path.is_file():
            fail(f"Required input is missing: {path}")
    if output_dir.exists():
        fail(f"Output already exists; refusing to overwrite: {output_dir}")

    mesh = np.load(mesh_path)
    vertices_local = finite_array(mesh["vertices_object_frame_mm"], None, "object mesh vertices")
    faces = np.asarray(mesh["faces"], dtype=np.int64)
    if vertices_local.ndim != 2 or vertices_local.shape[1] != 3:
        fail(f"Unexpected mesh vertex shape: {vertices_local.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0:
        fail(f"Unexpected mesh face shape: {faces.shape}")
    if faces.min() < 0 or faces.max() >= len(vertices_local):
        fail("Object mesh contains invalid face indices")

    # Degenerate faces have no well-defined surface interior. Exclude them and report count.
    triangles_local_all = vertices_local[faces]
    cross = np.cross(triangles_local_all[:, 1] - triangles_local_all[:, 0],
                     triangles_local_all[:, 2] - triangles_local_all[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    valid_face_mask = np.isfinite(twice_area) & (twice_area > 1e-8)
    valid_face_indices = np.flatnonzero(valid_face_mask)
    if len(valid_face_indices) == 0:
        fail("Object mesh has no nondegenerate triangles")

    hands = index_by_sample(load_jsonl(hands_path), "hands")
    objects = index_by_sample(load_jsonl(objects_path), "objects")

    with tracks_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "adapter_frame_index", "source_frame_index", "sample_id", "num_views",
            "x_mm", "y_mm", "z_mm", "median_reprojection_px", "max_reprojection_px",
            "max_parallax_deg", "distance_left_hand_skeleton_mm",
            "distance_right_hand_skeleton_mm", "distance_object_nearest_vertex_mm",
            "nearest_annotation_region",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            fail(f"Track CSV is missing columns: {sorted(missing)}")
        track_rows = list(reader)

    if not track_rows:
        fail("Track CSV contains no accepted tracks")

    grouped: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(track_rows):
        sid = row["sample_id"]
        if sid not in hands or sid not in objects:
            fail(f"Missing annotations for sample_id {sid}")
        grouped[sid].append(i)

    points_all = np.asarray([
        [float(row["x_mm"]), float(row["y_mm"]), float(row["z_mm"])] for row in track_rows
    ], dtype=np.float64)
    if not np.isfinite(points_all).all():
        fail("Track CSV XYZ contains NaN or infinity")

    mesh_distance = np.empty(len(track_rows), dtype=np.float64)
    nearest_face = np.empty(len(track_rows), dtype=np.int64)
    exact_region: list[str] = [""] * len(track_rows)
    nearest_triangle_distances_by_frame: dict[int, list[float]] = defaultdict(list)
    frame_source: dict[int, int] = {}

    output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Loaded {len(track_rows):,} accepted tracks across {len(grouped)} timestamps")
    print(f"Mesh: {len(vertices_local):,} vertices; {len(faces):,} faces; {len(valid_face_indices):,} nondegenerate triangles")

    for frame_pos, (sid, indices) in enumerate(sorted(grouped.items(), key=lambda x: min(int(track_rows[k]["adapter_frame_index"]) for k in x[1])), 1):
        first = track_rows[indices[0]]
        frame_idx = int(first["adapter_frame_index"])
        source_idx = int(first["source_frame_index"])
        frame_source[frame_idx] = source_idx
        if any(int(track_rows[k]["adapter_frame_index"]) != frame_idx for k in indices):
            fail(f"Inconsistent adapter_frame_index for {sid}")
        if any(int(track_rows[k]["source_frame_index"]) != source_idx for k in indices):
            fail(f"Inconsistent source_frame_index for {sid}")

        obj = objects[sid]
        R = finite_array(obj["rotation_object_to_world"], (3, 3), f"{sid} object rotation")
        t = finite_array(obj["translation_world_mm"], (3,), f"{sid} object translation")
        vertices_world = vertices_local @ R.T + t.reshape(1, 3)
        triangles = vertices_world[faces[valid_face_indices]]
        pts = points_all[indices]
        d, local_face = point_to_mesh(pts, triangles)
        mesh_distance[indices] = d
        nearest_face[indices] = valid_face_indices[local_face]
        nearest_triangle_distances_by_frame[frame_idx].extend(d.tolist())

        left = finite_array(hands[sid]["left"]["landmarks_world_mm"], (21, 3), f"{sid} left hand")
        right = finite_array(hands[sid]["right"]["landmarks_world_mm"], (21, 3), f"{sid} right hand")
        for global_idx in indices:
            row = track_rows[global_idx]
            dl = float(row["distance_left_hand_skeleton_mm"])
            dr = float(row["distance_right_hand_skeleton_mm"])
            do = float(mesh_distance[global_idx])
            distances = {"left_hand": dl, "right_hand": dr, "object_surface": do}
            exact_region[global_idx] = min(distances, key=distances.get)

        if frame_pos % 25 == 0 or frame_pos == len(grouped):
            print(f"  validated {frame_pos}/{len(grouped)} timestamps")

    # Build point-level enriched CSV.
    point_csv = output_dir / "roi_surface_validation_tracks.csv"
    with point_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(track_rows[0].keys()) + [
            "distance_object_nearest_triangle_mm", "nearest_mesh_face_index",
            "nearest_annotation_region_surface_distance",
            "vertex_distance_minus_surface_distance_mm",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(track_rows):
            enriched = dict(row)
            old_vertex = float(row["distance_object_nearest_vertex_mm"])
            enriched["distance_object_nearest_triangle_mm"] = f"{mesh_distance[i]:.9f}"
            enriched["nearest_mesh_face_index"] = int(nearest_face[i])
            enriched["nearest_annotation_region_surface_distance"] = exact_region[i]
            enriched["vertex_distance_minus_surface_distance_mm"] = f"{old_vertex - mesh_distance[i]:.9f}"
            writer.writerow(enriched)

    per_frame_rows = []
    frame_counts: dict[int, Counter[str]] = defaultdict(Counter)
    for row in track_rows:
        frame_counts[int(row["adapter_frame_index"])][row["num_views"]] += 1
    for frame_idx in sorted(nearest_triangle_distances_by_frame):
        a = np.asarray(nearest_triangle_distances_by_frame[frame_idx], dtype=np.float64)
        per_frame_rows.append({
            "adapter_frame_index": frame_idx,
            "source_frame_index": frame_source[frame_idx],
            "track_count": len(a),
            "tracks_2view": frame_counts[frame_idx]["2"],
            "tracks_3view": frame_counts[frame_idx]["3"],
            "tracks_4view": frame_counts[frame_idx]["4"],
            "object_surface_distance_median_mm": float(np.median(a)),
            "object_surface_distance_p90_mm": float(np.percentile(a, 90)),
            "object_surface_fraction_le_50mm": float(np.mean(a <= 50.0)),
        })
    frame_csv = output_dir / "roi_surface_validation_frame_summary.csv"
    with frame_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(per_frame_rows[0].keys()) if per_frame_rows else ["adapter_frame_index", "source_frame_index", "track_count"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_frame_rows)

    view_counts = Counter(row["num_views"] for row in track_rows)
    old_region_counts = Counter(row["nearest_annotation_region"] for row in track_rows)
    new_region_counts = Counter(exact_region)
    by_region: dict[str, Any] = {}
    for region in ("left_hand", "right_hand", "object_surface"):
        ids = np.asarray([i for i, value in enumerate(exact_region) if value == region], dtype=np.int64)
        if region == "left_hand":
            values = np.asarray([float(track_rows[i]["distance_left_hand_skeleton_mm"]) for i in ids])
        elif region == "right_hand":
            values = np.asarray([float(track_rows[i]["distance_right_hand_skeleton_mm"]) for i in ids])
        else:
            values = mesh_distance[ids]
        by_region[region] = {"count": int(len(ids)), "distance_summary_mm": describe(values)}

    old_vs_new = Counter()
    for old, new in zip((row["nearest_annotation_region"] for row in track_rows), exact_region):
        old_vs_new[f"{old} -> {new}"] += 1

    summary = {
        "status": "PASS",
        "scope": "Exact point-to-triangle surface distance audit for the ROI-guided cloud; annotation proximity is diagnostic, not independent ground truth",
        "scene": "ISH822/aria_inspecting_3ab0",
        "inputs": {
            "tracks_csv": str(tracks_path),
            "mesh_npz": str(mesh_path),
            "coordinate_frame": "SHOW3D back-mounted rig-world",
            "units": "millimeters",
        },
        "mesh": {
            "vertices": int(len(vertices_local)),
            "faces_total": int(len(faces)),
            "nondegenerate_faces_used": int(len(valid_face_indices)),
            "degenerate_faces_excluded": int(len(faces) - len(valid_face_indices)),
        },
        "totals": {
            "track_count": int(len(track_rows)),
            "frame_count": int(len(grouped)),
            "view_support_counts": {str(k): int(v) for k, v in sorted(view_counts.items())},
            "view_support_fractions": {str(k): float(v / len(track_rows)) for k, v in sorted(view_counts.items())},
            "object_nearest_vertex_distance_mm": describe(np.asarray([float(r["distance_object_nearest_vertex_mm"]) for r in track_rows])),
            "object_nearest_triangle_surface_distance_mm": describe(mesh_distance),
            "left_hand_skeleton_distance_mm": describe(np.asarray([float(r["distance_left_hand_skeleton_mm"]) for r in track_rows])),
            "right_hand_skeleton_distance_mm": describe(np.asarray([float(r["distance_right_hand_skeleton_mm"]) for r in track_rows])),
            "vertex_distance_minus_surface_distance_mm": describe(np.asarray([float(r["distance_object_nearest_vertex_mm"]) for r in track_rows]) - mesh_distance),
        },
        "nearest_region_by_exact_surface_or_skeleton_distance": {
            "counts": {k: int(v) for k, v in new_region_counts.items()},
            "distance_summaries": by_region,
            "old_vertex_based_to_new_surface_based_transitions": {k: int(v) for k, v in old_vs_new.items()},
            "previous_nearest_annotation_region_counts": {k: int(v) for k, v in old_region_counts.items()},
        },
        "per_frame": {
            "track_count_min": int(min(r["track_count"] for r in per_frame_rows)),
            "track_count_median": float(np.median([r["track_count"] for r in per_frame_rows])),
            "track_count_max": int(max(r["track_count"] for r in per_frame_rows)),
            "frames_with_zero_3plus_tracks": int(sum(1 for c in frame_counts.values() if c["3"] + c["4"] == 0)),
        },
        "outputs": {
            "point_csv": point_csv.name,
            "frame_summary_csv": frame_csv.name,
        },
        "interpretation_warning": (
            "Distances to the hand skeleton are distances to skeleton segments, not hand surfaces. "
            "Distances to the object are exact Euclidean distances to the posed triangle mesh, "
            "not signed distances and not proof of semantic membership, contact, or visibility. "
            "The ROI itself was generated from the annotations."
        ),
    }
    report_path = output_dir / "roi_surface_validation_report.json"
    with report_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
        stream.write("\n")

    print("\n=== ROI SURFACE VALIDATION COMPLETE ===")
    print("Report:", report_path)
    print("Tracks:", point_csv)
    print("Per-frame summary:", frame_csv)
    print("Track count:", len(track_rows))
    print("Median object surface distance (mm):", summary["totals"]["object_nearest_triangle_surface_distance_mm"].get("median_mm"))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ROI SURFACE VALIDATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
