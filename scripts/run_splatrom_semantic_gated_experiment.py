from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


VARIANT = {
    "hand_line_thickness_px": 32,
    "hand_joint_radius_px": 16,
    "object_mask_dilation_px": 8,
}
CLASS_NAMES = ("left_hand", "right_hand", "object")
CLASS_BITS = {"left_hand": 1, "right_hand": 2, "object": 4}


def fail(message: str) -> None:
    raise RuntimeError(message)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        fail(f"Required CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(values: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0,
            "median": None,
            "p90": None,
            "p95": None,
            "mean": None,
            "fraction_le_50mm": None,
        }
    return {
        "count": int(arr.size),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "mean": float(np.mean(arr)),
        "fraction_le_50mm": float(np.mean(arr <= 50.0)),
    }


def summarize_pixels(values: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0, "median_px": None, "p90_px": None, "p95_px": None,
                "mean_px": None, "fraction_le_2px": None, "fraction_le_4px": None}
    return {
        "count": int(arr.size),
        "median_px": float(np.median(arr)),
        "p90_px": float(np.percentile(arr, 90)),
        "p95_px": float(np.percentile(arr, 95)),
        "mean_px": float(np.mean(arr)),
        "fraction_le_2px": float(np.mean(arr <= 2.0)),
        "fraction_le_4px": float(np.mean(arr <= 4.0)),
    }


def load_module(path: Path, name: str) -> Any:
    if not path.is_file():
        fail(f"Required script not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        fail(f"Cannot load module from: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_patched_builder_source(source: str) -> str:
    """Patch the tracked semantic builder in memory; keep the repository source untouched."""
    replacements = (
        ("HAND_LINE_THICKNESS = 48", "HAND_LINE_THICKNESS = 32"),
        ("HAND_JOINT_RADIUS = 24", "HAND_JOINT_RADIUS = 16"),
        ("OBJECT_DILATION_PX = 12", "OBJECT_DILATION_PX = 8"),
    )
    patched = source
    for old, new in replacements:
        if patched.count(old) != 1:
            fail(f"Builder source anchor is not unique: {old!r}")
        patched = patched.replace(old, new, 1)

    start_marker = "        dsu = DisjointSet()\n        pair_reports = []\n        edge_count = 0\n"
    end_marker = "\n\n        track_groups = dsu.groups()"
    if patched.count(start_marker) != 1 or patched.count(end_marker) != 1:
        fail("Could not locate the unique pairwise matching block in the semantic builder")
    start = patched.index(start_marker)
    end = patched.index(end_marker, start)
    new_matching = '''        dsu = DisjointSet()
        pair_reports = []
        edge_count = 0
        for i in range(len(VIEWS)):
            for j in range(i + 1, len(VIEWS)):
                f1, f2 = feature_data[i], feature_data[j]
                pair_class_reports = {}
                pair_edges = 0
                pair_eligible = 0
                pair_forward = 0
                for region_name, bit in REGION_BITS:
                    # Only keypoints that belong to exactly one projected ROI class
                    # enter the descriptor search. Multi-mask and out-of-ROI points
                    # are intentionally excluded from semantic-gated matching.
                    ids1 = np.flatnonzero(f1["region_codes"] == bit)
                    ids2 = np.flatnonzero(f2["region_codes"] == bit)
                    p1, p2 = f1["points"][ids1], f2["points"][ids2]
                    d1 = f1["descriptors"][ids1]
                    d2 = f2["descriptors"][ids2]
                    F = fundamental_from_cameras(camera_map[VIEWS[i]], camera_map[VIEWS[j]])
                    G = sampson_matrix(F, p1, p2)
                    eligible = int(np.count_nonzero(G <= SAMPSON_THRESHOLD_PX))
                    mutual, forward_ratio_count = mutual_ratio_matches(d1, d2, G)
                    for local_i, local_j in mutual:
                        node_a = (i, int(ids1[local_i]))
                        node_b = (j, int(ids2[local_j]))
                        dsu.union(node_a, node_b)
                        edge_count += 1
                    pair_edges += len(mutual)
                    pair_eligible += eligible
                    pair_forward += forward_ratio_count
                    pair_class_reports[region_name] = {
                        "exclusive_keypoints_cam1": int(len(ids1)),
                        "exclusive_keypoints_cam2": int(len(ids2)),
                        "geometry_eligible_pairs_le_2px": eligible,
                        "forward_ratio_matches": int(forward_ratio_count),
                        "mutual_ratio_matches": int(len(mutual)),
                    }
                pair_reports.append({
                    "pair": f"{VIEWS[i]}-{VIEWS[j]}",
                    "roi_keypoints_cam1_union": int(len(f1["roi_ids"])),
                    "roi_keypoints_cam2_union": int(len(f2["roi_ids"])),
                    "semantic_exclusive_keypoints_cam1": int(sum(v["exclusive_keypoints_cam1"] for v in pair_class_reports.values())),
                    "semantic_exclusive_keypoints_cam2": int(sum(v["exclusive_keypoints_cam2"] for v in pair_class_reports.values())),
                    "geometry_eligible_pairs_le_2px": int(pair_eligible),
                    "forward_ratio_matches": int(pair_forward),
                    "mutual_ratio_matches": int(pair_edges),
                    "matching_by_class": pair_class_reports,
                })'''
    patched = patched[:start] + new_matching + patched[end:]

    old_observations = '''            observations = []
            for ci, kp_idx in sorted(group):
                observations.append((ci, kp_idx, feature_data[ci]["points"][kp_idx]))
            tri = triangulate_track(observations, cameras)'''
    new_observations = '''            observations = []
            for ci, kp_idx in sorted(group):
                observations.append((ci, kp_idx, feature_data[ci]["points"][kp_idx]))
            semantic_codes = [int(feature_data[ci]["region_codes"][kp_idx]) for ci, kp_idx in sorted(group)]
            if len(set(semantic_codes)) != 1 or semantic_codes[0] not in (1, 2, 4):
                rejected["semantic_class_inconsistency"] += 1
                continue
            semantic_class = {1: "left_hand", 2: "right_hand", 4: "object"}[semantic_codes[0]]
            tri = triangulate_track(observations, cameras)'''
    if patched.count(old_observations) != 1:
        fail("Could not locate the unique triangulation-observation block")
    patched = patched.replace(old_observations, new_observations, 1)

    old_append = "accepted.append((X, rgb, t, view_count, tri, distances, observations, nearest_label))"
    if patched.count(old_append) != 1:
        fail("Could not locate accepted-track tuple append")
    patched = patched.replace(
        old_append,
        "accepted.append((X, rgb, t, view_count, tri, distances, observations, nearest_label, semantic_class))",
        1,
    )

    old_unpack = "for point_id, (X, rgb, t, view_count, tri, distances, observations, nearest_label) in enumerate(accepted):"
    new_unpack = "for point_id, (X, rgb, t, view_count, tri, distances, observations, nearest_label, semantic_class) in enumerate(accepted):"
    if patched.count(old_unpack) != 1:
        fail("Could not locate accepted-track CSV export loop")
    patched = patched.replace(old_unpack, new_unpack, 1)

    old_csv_field = '''                "nearest_annotation_region": nearest_label,
                "observation_regions_json": json.dumps(['''
    new_csv_field = '''                "nearest_annotation_region": nearest_label,
                "semantic_class": semantic_class,
                "observation_regions_json": json.dumps(['''
    if patched.count(old_csv_field) != 1:
        fail("Could not locate semantic track CSV fields")
    patched = patched.replace(old_csv_field, new_csv_field, 1)

    old_frame_report = '''        frame_reports.append({
            "adapter_frame_index": frame_idx, "source_frame_index": ref["source_frame_index"],'''
    new_frame_report = '''        accepted_class_counts = Counter(x[8] for x in accepted)
        frame_reports.append({
            "adapter_frame_index": frame_idx, "source_frame_index": ref["source_frame_index"],'''
    if patched.count(old_frame_report) != 1:
        fail("Could not locate per-frame report block")
    patched = patched.replace(old_frame_report, new_frame_report, 1)

    old_frame_fields = '''            "accepted_2plus": len(accepted_2plus), "accepted_3plus": len(accepted_3plus),
            "rejected_track_counts": dict(rejected),'''
    new_frame_fields = '''            "accepted_2plus": len(accepted_2plus), "accepted_3plus": len(accepted_3plus),
            "semantic_track_counts": {name: int(accepted_class_counts[name]) for name in ("left_hand", "right_hand", "object")},
            "exclusive_roi_keypoints_per_camera": {
                VIEWS[ci]: {
                    name: int(np.count_nonzero(feature_data[ci]["region_codes"] == bit))
                    for name, bit in REGION_BITS
                }
                for ci in range(len(VIEWS))
            },
            "ambiguous_roi_keypoints_per_camera": {
                VIEWS[ci]: int(np.count_nonzero((feature_data[ci]["region_codes"] != 0) &
                                                  (feature_data[ci]["region_codes"] & (feature_data[ci]["region_codes"] - 1) != 0)))
                for ci in range(len(VIEWS))
            },
            "rejected_track_counts": dict(rejected),'''
    if patched.count(old_frame_fields) != 1:
        fail("Could not locate per-frame report fields")
    patched = patched.replace(old_frame_fields, new_frame_fields, 1)

    old_summary_fields = '''        fields = ["adapter_frame_index", "source_frame_index", "roi_keypoints_total", "pairwise_mutual_edges",
                  "graph_tracks", "tracks_2view", "tracks_3view", "tracks_4view", "accepted_tracks",
                  "accepted_2plus", "accepted_3plus"]'''
    new_summary_fields = '''        fields = ["adapter_frame_index", "source_frame_index", "roi_keypoints_total", "pairwise_mutual_edges",
                  "graph_tracks", "tracks_2view", "tracks_3view", "tracks_4view", "accepted_tracks",
                  "accepted_2plus", "accepted_3plus", "left_hand_tracks", "right_hand_tracks", "object_tracks"]'''
    if patched.count(old_summary_fields) != 1:
        fail("Could not locate frame-summary field list")
    patched = patched.replace(old_summary_fields, new_summary_fields, 1)

    old_summary_row = '''                             "accepted_tracks": fr["accepted_tracks_after_depth_reprojection_parallax"],
                             "accepted_2plus": fr["accepted_2plus"], "accepted_3plus": fr["accepted_3plus"]})'''
    new_summary_row = '''                             "accepted_tracks": fr["accepted_tracks_after_depth_reprojection_parallax"],
                             "accepted_2plus": fr["accepted_2plus"], "accepted_3plus": fr["accepted_3plus"],
                             "left_hand_tracks": fr["semantic_track_counts"]["left_hand"],
                             "right_hand_tracks": fr["semantic_track_counts"]["right_hand"],
                             "object_tracks": fr["semantic_track_counts"]["object"]})'''
    if patched.count(old_summary_row) != 1:
        fail("Could not locate frame-summary row export")
    patched = patched.replace(old_summary_row, new_summary_row, 1)

    # Create separate class-specific point clouds. This is additive; the combined
    # 2+ and 3+ files remain available for backward inspection.
    old_cloud_append = '''        all_2plus.extend([(x[0] * 1e-3, x[1], x[2]) for x in accepted_2plus])
        all_3plus.extend([(x[0] * 1e-3, x[1], x[2]) for x in accepted_3plus])'''
    new_cloud_append = '''        all_2plus.extend([(x[0] * 1e-3, x[1], x[2]) for x in accepted_2plus])
        all_3plus.extend([(x[0] * 1e-3, x[1], x[2]) for x in accepted_3plus])
        for semantic_name in ("left_hand", "right_hand", "object"):
            class_2plus = [x for x in accepted_2plus if x[8] == semantic_name]
            class_3plus = [x for x in accepted_3plus if x[8] == semantic_name]
            for support_name, class_points in (("2plus", class_2plus), ("3plus", class_3plus)):
                xyz = np.asarray([x[0] * 1e-3 for x in class_points], dtype=np.float64).reshape(-1, 3)
                rgb_values = np.asarray([x[1] for x in class_points], dtype=np.uint8).reshape(-1, 3)
                time_values = np.asarray([x[2] for x in class_points], dtype=np.float64)
                semantic_clouds[semantic_name][support_name].extend(
                    (xyz[k], rgb_values[k], float(time_values[k])) for k in range(len(class_points))
                )'''
    if patched.count(old_cloud_append) != 1:
        fail("Could not locate combined PLY accumulation block")
    patched = patched.replace(old_cloud_append, new_cloud_append, 1)

    old_cloud_init = '''    all_2plus: list[tuple[np.ndarray, np.ndarray, float]] = []
    all_3plus: list[tuple[np.ndarray, np.ndarray, float]] = []'''
    new_cloud_init = '''    all_2plus: list[tuple[np.ndarray, np.ndarray, float]] = []
    all_3plus: list[tuple[np.ndarray, np.ndarray, float]] = []
    semantic_clouds: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray, float]]]] = {
        name: {"2plus": [], "3plus": []} for name in ("left_hand", "right_hand", "object")
    }'''
    if patched.count(old_cloud_init) != 1:
        fail("Could not locate cloud accumulator initialization")
    patched = patched.replace(old_cloud_init, new_cloud_init, 1)

    old_ply_write = '''    write_ascii_ply(output / "roi_multiview_cloud_2plus.ply", p2, c2, t2)
    write_ascii_ply(output / "roi_multiview_cloud_3plus.ply", p3, c3, t3)

    report = {'''
    new_ply_write = '''    write_ascii_ply(output / "roi_multiview_cloud_2plus.ply", p2, c2, t2)
    write_ascii_ply(output / "roi_multiview_cloud_3plus.ply", p3, c3, t3)
    semantic_cloud_outputs = {}
    for semantic_name, support_clouds in semantic_clouds.items():
        semantic_cloud_outputs[semantic_name] = {}
        for support_name, entries in support_clouds.items():
            xyz = np.asarray([x[0] for x in entries], dtype=np.float64).reshape(-1, 3)
            rgb_values = np.asarray([x[1] for x in entries], dtype=np.uint8).reshape(-1, 3)
            time_values = np.asarray([x[2] for x in entries], dtype=np.float64)
            filename = f"roi_multiview_cloud_{semantic_name}_{support_name}.ply"
            write_ascii_ply(output / filename, xyz, rgb_values, time_values)
            semantic_cloud_outputs[semantic_name][support_name] = filename

    semantic_counts = Counter(row["semantic_class"] for row in track_rows)
    semantic_support = {
        name: {
            str(k): int(sum(1 for row in track_rows if row["semantic_class"] == name and int(row["num_views"]) == k))
            for k in (2, 3, 4)
        }
        for name in ("left_hand", "right_hand", "object")
    }
    report = {'''
    if patched.count(old_ply_write) != 1:
        fail("Could not locate PLY export/report boundary")
    patched = patched.replace(old_ply_write, new_ply_write, 1)

    old_parameters = '''                       "matching": "strict mutual ratio matches only, after calibrated epipolar gating",
                        "semantic_export": "per-camera keypoint coordinates and left_hand/right_hand/object projected-mask membership; no semantic gate is applied to matching",'''
    new_parameters = '''                       "matching": "strict mutual ratio matches after calibrated epipolar gating, independently within each semantic class",
                       "semantic_gate": "only keypoints with exactly one projected ROI membership are matched; descriptor candidates are restricted to the same class",
                       "ambiguous_keypoints": "keypoints inside overlapping projected masks are excluded before descriptor matching",'''
    if patched.count(old_parameters) != 1:
        fail("Could not locate builder report matching parameters")
    patched = patched.replace(old_parameters, new_parameters, 1)

    old_report_totals = '''        "totals": {"accepted_tracks_2plus": len(all_2plus), "accepted_tracks_3plus": len(all_3plus),
                   "accepted_3plus_fraction_of_2plus": float(len(all_3plus) / len(all_2plus)) if all_2plus else None},
        "outputs": {"cloud_2plus_ply": "roi_multiview_cloud_2plus.ply", "cloud_3plus_ply": "roi_multiview_cloud_3plus.ply",
                    "track_csv": "roi_multiview_tracks.csv", "frame_summary_csv": "roi_multiview_frame_summary.csv"},'''
    new_report_totals = '''        "totals": {"accepted_tracks_2plus": len(all_2plus), "accepted_tracks_3plus": len(all_3plus),
                   "accepted_3plus_fraction_of_2plus": float(len(all_3plus) / len(all_2plus)) if all_2plus else None,
                   "accepted_tracks_by_semantic_class": {name: int(semantic_counts[name]) for name in ("left_hand", "right_hand", "object")},
                   "accepted_tracks_by_semantic_class_and_view_support": semantic_support},
        "semantic_gating": {
            "strict_single_class_tracks": int(len(track_rows)),
            "cross_class_tracks_after_union_find": 0,
            "all_observations_exclusive_and_same_class": True,
            "class_specific_clouds": semantic_cloud_outputs,
        },
        "outputs": {"cloud_2plus_ply": "roi_multiview_cloud_2plus.ply", "cloud_3plus_ply": "roi_multiview_cloud_3plus.ply",
                    "track_csv": "roi_multiview_tracks.csv", "frame_summary_csv": "roi_multiview_frame_summary.csv",
                    "class_clouds": semantic_cloud_outputs},'''
    if patched.count(old_report_totals) != 1:
        fail("Could not locate builder report totals/outputs")
    patched = patched.replace(old_report_totals, new_report_totals, 1)

    old_limitations = '''            "Tracks are deduplicated within each frame by camera-keypoint graph connectivity; tracks with multiple keypoints from one camera are rejected.",
            "2+ and 3+ PLY files are separate; use 3+ as the conservative multi-view candidate cloud for quality assessment.",'''
    new_limitations = '''            "Tracks are deduplicated within each frame by camera-keypoint graph connectivity; tracks with multiple keypoints from one camera are rejected.",
            "Semantic gating excludes multi-mask keypoints and allows descriptor matches only between the same exclusive projected class.",
            "This is annotation-guided class-conditioned matching, not a model that predicts semantic classes from images without annotations.",
            "2+ and 3+ PLY files are separate; use 3+ as the conservative multi-view candidate cloud for quality assessment.",'''
    if patched.count(old_limitations) != 1:
        fail("Could not locate limitation text")
    patched = patched.replace(old_limitations, new_limitations, 1)

    return patched


def compute_surface_distances(
    tracks: list[dict[str, str]], package: Path, surface_module: Any
) -> np.ndarray:
    mesh_path = package / "geometry" / "object_mesh.npz"
    objects_path = package / "annotations" / "objects.jsonl"
    if not mesh_path.is_file() or not objects_path.is_file():
        fail(f"Missing object mesh/pose inputs under {package}")

    with np.load(mesh_path) as mesh:
        vertices_local = surface_module.finite_array(mesh["vertices_object_frame_mm"], None, "object mesh vertices")
        faces = np.asarray(mesh["faces"], dtype=np.int64)
    triangles_all = vertices_local[faces]
    cross = np.cross(triangles_all[:, 1] - triangles_all[:, 0], triangles_all[:, 2] - triangles_all[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    valid_faces = np.flatnonzero(np.isfinite(twice_area) & (twice_area > 1e-8))
    if len(valid_faces) == 0:
        fail("Object mesh contains no nondegenerate triangles")

    object_poses = surface_module.index_by_sample(surface_module.load_jsonl(objects_path), "objects")
    groups: dict[str, list[int]] = defaultdict(list)
    points = np.asarray([[float(r["x_mm"]), float(r["y_mm"]), float(r["z_mm"])] for r in tracks], dtype=np.float64)
    if points.shape != (len(tracks), 3) or not np.isfinite(points).all():
        fail("Track coordinates contain NaN or infinity")
    for index, row in enumerate(tracks):
        sid = row["sample_id"]
        if sid not in object_poses:
            fail(f"Object pose missing for {sid}")
        groups[sid].append(index)

    distances = np.empty(len(tracks), dtype=np.float64)
    for frame_pos, (sid, indices) in enumerate(sorted(groups.items()), 1):
        pose = object_poses[sid]
        rotation = surface_module.finite_array(pose["rotation_object_to_world"], (3, 3), f"{sid} rotation")
        translation = surface_module.finite_array(pose["translation_world_mm"], (3,), f"{sid} translation")
        vertices_world = vertices_local @ rotation.T + translation.reshape(1, 3)
        triangles_world = vertices_world[faces[valid_faces]]
        d, _ = surface_module.point_to_mesh(points[indices], triangles_world)
        distances[np.asarray(indices, dtype=np.int64)] = d
        if frame_pos % 50 == 0 or frame_pos == len(groups):
            print(f"  exact mesh distances: {frame_pos}/{len(groups)} frames")
    return distances


def audit_semantic_tracks(tracks: list[dict[str, str]]) -> dict[str, Any]:
    failures = []
    class_counts = Counter()
    class_support: dict[str, Counter[str]] = defaultdict(Counter)
    for row in tracks:
        cls = row.get("semantic_class", "")
        if cls not in CLASS_NAMES:
            failures.append(f"unknown semantic_class={cls!r}")
            continue
        try:
            observations = json.loads(row["observation_regions_json"])
        except Exception as exc:
            failures.append(f"invalid observations JSON for frame {row.get('adapter_frame_index')}: {exc}")
            continue
        expected_cameras = row["camera_names"].split(";") if row["camera_names"] else []
        labels = [o.get("roi_regions", []) for o in observations]
        observed_cameras = [o.get("camera", "") for o in observations]
        if len(observations) != int(row["num_views"]) or observed_cameras != expected_cameras:
            failures.append(f"observation/camera mismatch in frame {row.get('adapter_frame_index')}")
            continue
        if any(x != [cls] for x in labels):
            failures.append(f"non-exclusive or cross-class observation in frame {row.get('adapter_frame_index')}")
        class_counts[cls] += 1
        class_support[cls][row["num_views"]] += 1
    if failures:
        fail("Semantic-gate invariant failed: " + "; ".join(failures[:8]))
    return {
        "passed": True,
        "tracks_checked": len(tracks),
        "all_observations_single_class": True,
        "all_observations_match_track_class": True,
        "track_counts_by_class": {name: int(class_counts[name]) for name in CLASS_NAMES},
        "support_by_class": {
            name: {str(k): int(class_support[name][str(k)]) for k in (2, 3, 4)}
            for name in CLASS_NAMES
        },
    }


def baseline_medium_summary(root: Path) -> dict[str, Any] | None:
    base = root / "diagnostics" / "roi_mask_ablation_v1" / "medium_32_16_8"
    tracks_path = base / "cloud" / "roi_multiview_tracks.csv"
    consensus_path = base / "consensus" / "roi_semantic_consensus_tracks.csv"
    if not tracks_path.is_file() or not consensus_path.is_file():
        return None
    tracks = read_csv(tracks_path)
    consensus = read_csv(consensus_path)
    if len(tracks) != len(consensus):
        fail("Baseline Medium builder and consensus row counts do not match")
    support = Counter(row["num_views"] for row in tracks)
    class_counts = Counter()
    consensus_counts = Counter(row["roi_semantic_consensus"] for row in consensus)
    for row in consensus:
        if row.get("roi_semantic_consensus") == "strict_single_class_consensus":
            class_counts[row.get("shared_roi_regions", "")] += 1
    return {
        "track_count": len(tracks),
        "tracks_2view": int(support["2"]),
        "tracks_3view": int(support["3"]),
        "tracks_4view": int(support["4"]),
        "tracks_3plus": int(support["3"] + support["4"]),
        "strict_single_class_consensus": int(consensus_counts["strict_single_class_consensus"]),
        "shared_region_nonexclusive": int(consensus_counts["shared_region_nonexclusive"]),
        "cross_region_conflict": int(consensus_counts["cross_region_conflict"]),
        "strict_tracks_by_class": {name: int(class_counts[name]) for name in CLASS_NAMES},
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run medium-width, class-gated SplatROM multi-view matching and compare against the Medium ROI-union baseline."
    )
    parser.add_argument("--frames", default="all", help="'all' or comma-separated adapter-frame indices")
    parser.add_argument("--max-features", type=int, default=6000)
    parser.add_argument("--out", type=Path, default=None, help="New output root under diagnostics; must not already exist")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    scripts = root / "scripts"
    package = root / "data" / "processed" / "splatrom_v1"
    scene = root.parent / "4C4D" / "data" / "SplatROM" / "ISH822_aria_inspecting_3ab0"
    source_builder = scripts / "build_splatrom_roi_multiview_cloud_semantic.py"
    surface_script = scripts / "audit_splatrom_roi_surface_distances.py"
    for path in (source_builder, surface_script, package / "geometry" / "object_mesh.npz",
                 package / "annotations" / "objects.jsonl", scene / "frame_mapping.csv"):
        if not path.is_file():
            fail(f"Required input is missing: {path}")

    output_root = (args.out or (root / "diagnostics" / "semantic_gated_medium_v1")).resolve()
    if output_root.exists():
        fail(f"Output already exists; refusing to overwrite: {output_root}")
    if args.max_features < 100:
        fail("--max-features must be >=100")

    builder_source = source_builder.read_text(encoding="utf-8")
    patched_source = build_patched_builder_source(builder_source)
    compile(patched_source, str(source_builder), "exec")

    # Load the original, unchanged exact-surface-distance implementation as a utility module.
    surface_module = load_module(surface_script, "splatrom_surface_distance_utils")

    output_created = False
    try:
        output_root.mkdir(parents=True, exist_ok=False)
        output_created = True
        cloud_dir = output_root / "cloud"
        namespace: dict[str, Any] = {
            "__file__": str(source_builder),
            "__name__": "splatrom_semantic_gated_builder_runtime",
        }
        exec(compile(patched_source, str(source_builder), "exec"), namespace)
        original_argv = sys.argv[:]
        try:
            sys.argv = [
                str(source_builder),
                "--scene", str(scene),
                "--package", str(package),
                "--frames", args.frames,
                "--max-features", str(args.max_features),
                "--out", str(cloud_dir),
            ]
            print("\n=== SEMANTIC-GATED MULTIVIEW BUILDER ===")
            print("Mask variant: Medium (32/16/8 px)")
            print("Matching: same exclusive projected class only; ambiguous keypoints excluded")
            result = namespace["main"]()
            if result not in (None, 0):
                fail(f"Semantic-gated builder returned {result}")
        finally:
            sys.argv = original_argv

        tracks_path = cloud_dir / "roi_multiview_tracks.csv"
        frame_path = cloud_dir / "roi_multiview_frame_summary.csv"
        builder_report_path = cloud_dir / "roi_multiview_cloud_report.json"
        tracks = read_csv(tracks_path)
        if not tracks:
            fail("Semantic-gated builder produced no tracks")
        semantic_audit = audit_semantic_tracks(tracks)
        semantic_report = json.loads(builder_report_path.read_text(encoding="utf-8"))
        surface_distances = compute_surface_distances(tracks, package, surface_module)

        class_counts = Counter(row["semantic_class"] for row in tracks)
        support_by_class: dict[str, Counter[str]] = defaultdict(Counter)
        class_distance: dict[str, list[float]] = defaultdict(list)
        reprojection_median: dict[str, list[float]] = defaultdict(list)
        reprojection_max: dict[str, list[float]] = defaultdict(list)
        per_frame: dict[int, Counter[str]] = defaultdict(Counter)
        for i, row in enumerate(tracks):
            cls = row["semantic_class"]
            support_by_class[cls][row["num_views"]] += 1
            reprojection_median[cls].append(float(row["median_reprojection_px"]))
            reprojection_max[cls].append(float(row["max_reprojection_px"]))
            per_frame[int(row["adapter_frame_index"])][cls] += 1
            if cls == "left_hand":
                class_distance[cls].append(float(row["distance_left_hand_skeleton_mm"]))
            elif cls == "right_hand":
                class_distance[cls].append(float(row["distance_right_hand_skeleton_mm"]))
            else:
                class_distance[cls].append(float(surface_distances[i]))

        class_summaries = {}
        for cls in CLASS_NAMES:
            class_summaries[cls] = {
                "track_count": int(class_counts[cls]),
                "view_support_counts": {str(k): int(support_by_class[cls][str(k)]) for k in (2, 3, 4)},
                "tracks_3plus": int(support_by_class[cls]["3"] + support_by_class[cls]["4"]),
                "class_specific_distance_mm": summarize(class_distance[cls]),
                "median_reprojection_px": summarize_pixels(reprojection_median[cls]),
                "max_reprojection_px": summarize_pixels(reprojection_max[cls]),
            }

        all_support = Counter(row["num_views"] for row in tracks)
        cloud_frames = read_csv(frame_path)
        zero_track_frames = [int(row["adapter_frame_index"]) for row in cloud_frames if int(row["accepted_tracks"]) == 0]
        zero_class_frames = {
            cls: [int(row["adapter_frame_index"]) for row in cloud_frames if int(row[f"{cls}_tracks"]) == 0]
            for cls in CLASS_NAMES
        }

        baseline = baseline_medium_summary(root)

        pair_accumulator: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        builder_frame_reports = semantic_report.get("frame_reports", [])
        for frame_report in builder_frame_reports:
            for pair_report in frame_report.get("pairwise_matching", []):
                pair_name = str(pair_report.get("pair", ""))
                for class_name, class_report in pair_report.get("matching_by_class", {}).items():
                    acc = pair_accumulator[pair_name][class_name]
                    for metric in ("exclusive_keypoints_cam1", "exclusive_keypoints_cam2",
                                   "geometry_eligible_pairs_le_2px", "forward_ratio_matches", "mutual_ratio_matches"):
                        acc[metric] += int(class_report.get(metric, 0))
        pair_summary = {
            pair_name: {
                class_name: {metric: int(value) for metric, value in metrics.items()}
                for class_name, metrics in class_map.items()
            }
            for pair_name, class_map in pair_accumulator.items()
        }

        report = {
            "status": "PASS",
            "scope": (
                "Annotation-guided semantic-gated multiview matching on SplatROM. Descriptor candidates are matched only "
                "within the same exclusive projected ROI class. This tests class-conditioned matching, not annotation-free "
                "semantic recognition or independent semantic ground truth."
            ),
            "scene": "ISH822/aria_inspecting_3ab0",
            "frames_argument": args.frames,
            "frame_count": len(cloud_frames),
            "mask_variant": VARIANT,
            "fixed_parameters": {
                "sift_features": args.max_features,
                "ratio_test": 0.75,
                "calibrated_sampson_threshold_px": 2.0,
                "max_reprojection_px": 4.0,
                "median_reprojection_px": 2.0,
                "minimum_parallax_deg": 1.0,
                "matching": "strict mutual ratio matches independently within left_hand, right_hand, and object descriptor groups",
                "ambiguous_points": "excluded when a keypoint belongs to more than one projected ROI mask",
                "triangulation": "multi-view DLT with positive depth in every observation",
            },
            "semantic_gate_audit": semantic_audit,
            "totals": {
                "track_count": len(tracks),
                "tracks_2view": int(all_support["2"]),
                "tracks_3view": int(all_support["3"]),
                "tracks_4view": int(all_support["4"]),
                "tracks_3plus": int(all_support["3"] + all_support["4"]),
                "zero_track_frames": zero_track_frames,
                "zero_track_frames_count": len(zero_track_frames),
                "zero_frames_by_semantic_class": zero_class_frames,
                "overall_surface_distance_mm": summarize(surface_distances),
                "overall_median_reprojection_px": summarize_pixels([float(row["median_reprojection_px"]) for row in tracks]),
                "overall_max_reprojection_px": summarize_pixels([float(row["max_reprojection_px"]) for row in tracks]),
            },
            "by_semantic_class": class_summaries,
            "pairwise_class_matching_totals": pair_summary,
            "baseline_medium_roi_union": baseline,
            "comparison_notes": [
                "Baseline Medium is annotation-union matching followed by a post-hoc 2D mask-consensus audit.",
                "The semantic-gated run excludes overlapping-mask keypoints before matching, so track counts are not expected to be equal.",
                "100% semantic-gate invariant compliance is guaranteed by the matching rule and is not an independently measured semantic accuracy.",
                "Hand distances are to annotated 21-landmark skeleton segments; object distances are exact unsigned distances to the posed triangle mesh.",
                "No Gaussian optimization, CUDA rasterization, or 4C4D training is performed.",
            ],
            "builder_report": "cloud/roi_multiview_cloud_report.json",
            "tracks_csv": "cloud/roi_multiview_tracks.csv",
            "frame_summary_csv": "cloud/roi_multiview_frame_summary.csv",
        }
        report_path = output_root / "semantic_gated_experiment_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        comparison_rows = []
        if baseline is not None:
            comparison_rows.extend([
                {"method": "medium_roi_union_baseline", "measure": "all_tracks", "value": baseline["track_count"], "unit": "tracks"},
                {"method": "medium_roi_union_baseline", "measure": "strict_single_class_tracks", "value": baseline["strict_single_class_consensus"], "unit": "tracks"},
                {"method": "medium_roi_union_baseline", "measure": "ambiguous_tracks", "value": baseline["shared_region_nonexclusive"], "unit": "tracks"},
                {"method": "medium_roi_union_baseline", "measure": "cross_region_conflict_tracks", "value": baseline["cross_region_conflict"], "unit": "tracks"},
                {"method": "medium_roi_union_baseline", "measure": "strict_object_tracks", "value": baseline["strict_tracks_by_class"]["object"], "unit": "tracks"},
                {"method": "medium_roi_union_baseline", "measure": "tracks_3plus", "value": baseline["tracks_3plus"], "unit": "tracks"},
            ])
        comparison_rows.extend([
            {"method": "semantic_gated_medium", "measure": "all_tracks", "value": len(tracks), "unit": "tracks"},
            {"method": "semantic_gated_medium", "measure": "strict_single_class_tracks_by_construction", "value": len(tracks), "unit": "tracks"},
            {"method": "semantic_gated_medium", "measure": "ambiguous_tracks_by_construction", "value": 0, "unit": "tracks"},
            {"method": "semantic_gated_medium", "measure": "cross_region_conflict_tracks_by_construction", "value": 0, "unit": "tracks"},
            {"method": "semantic_gated_medium", "measure": "left_hand_tracks", "value": class_counts["left_hand"], "unit": "tracks"},
            {"method": "semantic_gated_medium", "measure": "right_hand_tracks", "value": class_counts["right_hand"], "unit": "tracks"},
            {"method": "semantic_gated_medium", "measure": "object_tracks", "value": class_counts["object"], "unit": "tracks"},
            {"method": "semantic_gated_medium", "measure": "tracks_3plus", "value": int(all_support["3"] + all_support["4"]), "unit": "tracks"},
        ])
        write_csv(output_root / "semantic_gated_comparison.csv", comparison_rows,
                  ["method", "measure", "value", "unit"])

        print("\n=== SEMANTIC-GATED EXPERIMENT COMPLETE ===")
        print("Output:", output_root)
        print("Tracks:", len(tracks), "| support 2/3/4:", all_support["2"], all_support["3"], all_support["4"])
        for cls in CLASS_NAMES:
            item = class_summaries[cls]
            print(f"{cls}: {item['track_count']} tracks | 3+={item['tracks_3plus']} | median class distance={item['class_specific_distance_mm']['median']}")
        print("Semantic gate invariant:", semantic_audit["passed"])
        print("Report:", report_path)
        return 0
    except BaseException:
        if output_created and output_root.exists():
            shutil.rmtree(output_root, ignore_errors=True)
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"SEMANTIC-GATED EXPERIMENT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
