from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

CAMERA_NAMES = ("cam00", "cam01", "cam02", "cam03")
EXPECTED_FRAMES = 297
DEFAULT_THRESHOLDS_MM = (10.0, 20.0, 50.0, 100.0)


def fail(message: str) -> None:
    raise RuntimeError(message)


def read_json(path: Path) -> Any:
    if not path.is_file():
        fail(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        fail(f"Required JSONL file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"Invalid JSON at {path}:{line_no}: {exc}")
            if not isinstance(value, dict):
                fail(f"Expected a JSON object at {path}:{line_no}")
            rows.append(value)
    return rows


def finite_array(value: Any, shape: tuple[int, ...] | None, label: str) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except Exception as exc:
        fail(f"{label}: cannot convert to float array ({exc})")
    if shape is not None and arr.shape != shape:
        fail(f"{label}: expected shape {shape}, got {arr.shape}")
    if not np.isfinite(arr).all():
        fail(f"{label}: contains NaN or infinity")
    return arr


def index_by_sample(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = str(row.get("sample_id", ""))
        if not sid:
            fail(f"{label}: record missing sample_id")
        if sid in out:
            fail(f"{label}: duplicate sample_id {sid}")
        out[sid] = row
    return out


def read_frame_mapping(path: Path) -> dict[int, dict[str, Any]]:
    if not path.is_file():
        fail(f"Adapter frame mapping not found: {path}")
    by_frame: dict[int, dict[str, Any]] = {}
    cameras_by_frame: dict[int, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            idx = int(row["adapter_frame_index"])
            sid = str(row["sample_id"])
            source_idx = int(row["source_frame_index"])
            camera = str(row["camera"])
            if idx not in by_frame:
                by_frame[idx] = {
                    "sample_id": sid,
                    "source_frame_index": source_idx,
                    "time_4c4d": float(row["time_4c4d"]),
                }
            else:
                prior = by_frame[idx]
                if prior["sample_id"] != sid or prior["source_frame_index"] != source_idx:
                    fail(f"Frame mapping disagreement for adapter frame {idx}")
                if not math.isclose(prior["time_4c4d"], float(row["time_4c4d"]), abs_tol=1e-9):
                    fail(f"Frame mapping timestamp disagreement for frame {idx}")
            cameras_by_frame[idx].add(camera)
    if sorted(by_frame) != list(range(EXPECTED_FRAMES)):
        fail(f"Expected adapter frame mapping 0..{EXPECTED_FRAMES-1}; found {len(by_frame)} frames")
    for idx, cameras in cameras_by_frame.items():
        if cameras != set(("rig0", "rig1", "rig2", "rig3")):
            fail(f"Frame {idx}: expected four source views in mapping, found {sorted(cameras)}")
    return by_frame


def load_cloud(ply_path: Path, csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        from plyfile import PlyData
    except Exception as exc:
        fail("plyfile is required in this Python environment. Install it in SplatROM .venv: "
             "python -m pip install plyfile==0.8.1. " + str(exc))
    if not ply_path.is_file():
        fail(f"Time-aware PLY not found: {ply_path}")
    if not csv_path.is_file():
        fail(f"Point metrics CSV not found: {csv_path}")

    ply = PlyData.read(str(ply_path))
    try:
        vertices = ply["vertex"]
    except Exception as exc:
        fail(f"PLY has no readable vertex element: {exc}")
    required = ("x", "y", "z", "red", "green", "blue", "time")
    missing = [name for name in required if name not in vertices]
    if missing:
        fail(f"PLY is missing required vertex properties: {missing}")
    xyz_m = np.column_stack([vertices[k] for k in ("x", "y", "z")]).astype(np.float64)
    times = np.asarray(vertices["time"], dtype=np.float64)
    rgb = np.column_stack([vertices[k] for k in ("red", "green", "blue")]).astype(np.float64)
    if xyz_m.ndim != 2 or xyz_m.shape[1] != 3 or times.shape != (len(xyz_m),):
        fail("Unexpected PLY point/time array shapes")
    if not np.isfinite(xyz_m).all() or not np.isfinite(times).all() or not np.isfinite(rgb).all():
        fail("PLY contains non-finite point, color, or time values")

    csv_rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            csv_rows.append(row)
    if len(csv_rows) != len(xyz_m):
        fail(f"PLY/CSV row count mismatch: {len(xyz_m)} vs {len(csv_rows)}")
    csv_xyz = np.asarray([[float(r["x_m"]), float(r["y_m"]), float(r["z_m"])] for r in csv_rows], dtype=np.float64)
    csv_time = np.asarray([float(r["timestamp_4c4d"]) for r in csv_rows], dtype=np.float64)
    csv_index = np.asarray([int(r["frame_index"]) for r in csv_rows], dtype=np.int32)
    csv_views = np.asarray([int(r["num_views"]) for r in csv_rows], dtype=np.int32)
    # The cloud writer declares PLY coordinates as 32-bit floats and writes
    # each coordinate with exactly eight digits after the decimal point.
    # The companion CSV keeps the original Python float (normally float64).
    # Comparing the parsed PLY values directly with the full-precision CSV
    # values can therefore reject a valid file due solely to serialization.
    # Reproduce the writer's decimal formatting and PLY float32 conversion
    # before checking row correspondence.
    csv_xyz_as_written = np.fromiter(
        (float(f"{value:.8f}") for value in csv_xyz.reshape(-1)),
        dtype=np.float32,
        count=csv_xyz.size,
    ).reshape(csv_xyz.shape)
    ply_xyz_float32 = xyz_m.astype(np.float32, copy=False)
    coord_mismatch_rows = np.flatnonzero(
        np.any(ply_xyz_float32 != csv_xyz_as_written, axis=1)
    )
    if coord_mismatch_rows.size:
        max_abs = float(np.max(np.abs(ply_xyz_float32.astype(np.float64) - csv_xyz_as_written.astype(np.float64))))
        first = int(coord_mismatch_rows[0])
        fail(
            "PLY and point CSV coordinates still do not match after accounting "
            "for the PLY writer's 8-decimal/float32 serialization; "
            f"mismatching rows={coord_mismatch_rows.size}/{len(xyz_m)}, "
            f"max_abs_diff_m={max_abs:.9g}, first_row={first}, "
            f"PLY={ply_xyz_float32[first].tolist()}, "
            f"CSV_as_PLY={csv_xyz_as_written[first].tolist()}. "
            "This indicates a genuine row-order or file-pair mismatch, not normal float precision."
        )
    timestamp_error = np.abs(times - csv_time)
    if not np.all(timestamp_error <= 2e-6):
        first = int(np.flatnonzero(timestamp_error > 2e-6)[0])
        fail(
            "PLY and point CSV timestamps do not match in row order after "
            "float32 serialization tolerance; "
            f"max_abs_diff_s={float(timestamp_error.max()):.9g}, first_row={first}, "
            f"PLY={float(times[first]):.9g}, CSV={float(csv_time[first]):.9g}"
        )
    if not np.isin(csv_views, [2, 3, 4]).all():
        fail("Unexpected num_views value in point CSV")
    if not set(np.unique(csv_index)).issubset(set(range(EXPECTED_FRAMES))):
        fail("Point CSV contains frame indices outside 0..296")
    return xyz_m * 1000.0, times, csv_index, csv_views


def nearest_distances(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Exact Euclidean nearest-neighbour distances using a small 3D GEMM."""
    q = np.asarray(query, dtype=np.float64).reshape(-1, 3)
    r = np.asarray(reference, dtype=np.float64).reshape(-1, 3)
    if len(q) == 0:
        return np.empty((0,), dtype=np.float64)
    if len(r) == 0:
        return np.full((len(q),), np.inf, dtype=np.float64)
    q2 = np.sum(q * q, axis=1, keepdims=True)
    r2 = np.sum(r * r, axis=1, keepdims=True).T
    d2 = q2 + r2 - 2.0 * (q @ r.T)
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(np.min(d2, axis=1))


def summarize_distances(values: list[np.ndarray] | np.ndarray, thresholds: tuple[float, ...]) -> dict[str, Any]:
    if isinstance(values, list):
        arrays = [v.reshape(-1) for v in values if v.size]
        data = np.concatenate(arrays) if arrays else np.empty((0,), dtype=np.float64)
    else:
        data = np.asarray(values, dtype=np.float64).reshape(-1)
    if data.size == 0:
        return {"count": 0, "distance_mm": None, "fraction_within_threshold_mm": {str(int(t)): None for t in thresholds}}
    return {
        "count": int(data.size),
        "distance_mm": {
            "mean": float(np.mean(data)),
            "median": float(np.median(data)),
            "p90": float(np.percentile(data, 90)),
            "p95": float(np.percentile(data, 95)),
            "max": float(np.max(data)),
        },
        "fraction_within_threshold_mm": {
            str(int(t)): float(np.mean(data <= t)) for t in thresholds
        },
    }


def frame_median(values: np.ndarray) -> float | None:
    return float(np.median(values)) if values.size else None


def frame_p90(values: np.ndarray) -> float | None:
    return float(np.percentile(values, 90)) if values.size else None


def frame_fraction(values: np.ndarray, threshold: float) -> float | None:
    return float(np.mean(values <= threshold)) if values.size else None


def main() -> int:
    script_root = Path(__file__).resolve().parents[1]
    default_scene = script_root.parent / "4C4D" / "data" / "SplatROM" / "ISH822_aria_inspecting_3ab0"
    default_package = script_root / "data" / "processed" / "splatrom_v1"

    parser = argparse.ArgumentParser(
        description="Audit proximity of the SplatROM time-aware sparse cloud to SHOW3D hand/object annotations."
    )
    parser.add_argument("--project-root", type=Path, default=script_root)
    parser.add_argument("--scene", type=Path, default=default_scene)
    parser.add_argument("--package", type=Path, default=default_package)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--thresholds-mm", type=str, default="10,20,50,100")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    scene = args.scene.resolve()
    package = args.package.resolve()
    out_dir = (args.out.resolve() if args.out else scene / "diagnostics" / "annotation_coverage_v1")
    if out_dir.exists():
        fail(f"Output directory already exists; refusing to overwrite: {out_dir}")
    thresholds = tuple(float(v.strip()) for v in args.thresholds_mm.split(",") if v.strip())
    if not thresholds or any((not math.isfinite(t) or t <= 0) for t in thresholds):
        fail("--thresholds-mm must contain positive numeric values")
    thresholds = tuple(sorted(set(thresholds)))

    mapping = read_frame_mapping(scene / "frame_mapping.csv")
    manifest_rows = read_jsonl(package / "manifest.jsonl")
    hand_rows = read_jsonl(package / "annotations" / "hands.jsonl")
    object_rows = read_jsonl(package / "annotations" / "objects.jsonl")
    interaction_rows = read_jsonl(package / "annotations" / "interactions.jsonl")
    manifest = index_by_sample(manifest_rows, "manifest")
    hands = index_by_sample(hand_rows, "hands")
    objects = index_by_sample(object_rows, "objects")
    interactions = index_by_sample(interaction_rows, "interactions")
    expected_ids = {row["sample_id"] for row in mapping.values()}
    for name, table in (("manifest", manifest), ("hands", hands), ("objects", objects), ("interactions", interactions)):
        if set(table) != expected_ids:
            fail(f"{name} sample_id set does not match adapter frame mapping")

    for idx, ref in mapping.items():
        sid = ref["sample_id"]
        source_index = ref["source_frame_index"]
        if int(manifest[sid]["source_frame_index"]) != source_index:
            fail(f"Manifest/source-index mismatch at adapter frame {idx}: {sid}")
        for name, table in (("hands", hands), ("objects", objects), ("interactions", interactions)):
            if int(table[sid]["frame_index"]) != source_index:
                fail(f"{name} source-frame index mismatch at adapter frame {idx}: {sid}")

    mesh_doc = np.load(package / "geometry" / "object_mesh.npz")
    mesh_local_mm = finite_array(mesh_doc["vertices_object_frame_mm"], None, "object mesh vertices")
    if mesh_local_mm.ndim != 2 or mesh_local_mm.shape[1] != 3 or len(mesh_local_mm) < 4:
        fail(f"Unexpected object mesh shape: {mesh_local_mm.shape}")
    cameras_meta = read_json(package / "cameras" / "cameras.json")
    if cameras_meta.get("coordinate_frame") != "show3d_rig_world" or cameras_meta.get("units") != "millimeters":
        fail("Package camera metadata is not in SHOW3D rig-world millimeters")

    cloud_ply = scene / "diagnostics" / "time_aware_cloud_full_v1" / "time_aware_cloud_pilot.ply"
    cloud_csv = scene / "diagnostics" / "time_aware_cloud_full_v1" / "time_aware_cloud_pilot.csv"
    points_mm, point_times, point_indices, point_views = load_cloud(cloud_ply, cloud_csv)

    frame_point_rows: dict[int, np.ndarray] = {}
    for idx in range(EXPECTED_FRAMES):
        frame_point_rows[idx] = np.flatnonzero(point_indices == idx)
        if frame_point_rows[idx].size == 0:
            fail(f"No point-cloud samples for adapter frame {idx}")
        expected_time = idx / (EXPECTED_FRAMES / 10.0)
        observed = point_times[frame_point_rows[idx]]
        if not np.allclose(observed, expected_time, rtol=0.0, atol=2e-6):
            fail(f"PLY times do not map to adapter frame {idx}")

    # Distance samples pooled across frames; thresholds are exploratory proximity bands,
    # not claims of anatomical contact or reconstruction accuracy.
    dist_hand = {"left": [], "right": []}
    dist_interaction = {"left": [], "right": []}
    dist_cloud_to_object: list[np.ndarray] = []
    dist_object_to_cloud: list[np.ndarray] = []
    dist_interaction_target_to_mesh: list[np.ndarray] = []
    frame_rows: list[dict[str, Any]] = []
    support_totals = Counter()
    n_cloud_total = 0
    hand_confidence_values = {"left": [], "right": []}
    object_confidence_values: list[float] = []

    print(f"Scene: {scene}")
    print(f"Package: {package}")
    print(f"Object mesh vertices: {len(mesh_local_mm)}")
    print(f"Time-aware point cloud: {len(points_mm)} points")

    for idx in range(EXPECTED_FRAMES):
        ref = mapping[idx]
        sid = ref["sample_id"]
        pidx = frame_point_rows[idx]
        cloud = points_mm[pidx]
        views = point_views[pidx]
        if not np.isfinite(cloud).all():
            fail(f"Non-finite cloud points in frame {idx}")
        n_cloud_total += len(cloud)
        support_totals.update(views.tolist())

        hand = hands[sid]
        obj = objects[sid]
        interaction = interactions[sid]
        object_confidence = float(obj["confidence"])
        if not math.isfinite(object_confidence):
            fail(f"Non-finite object confidence at frame {idx}")
        object_confidence_values.append(object_confidence)
        R = finite_array(obj["rotation_object_to_world"], (3, 3), f"frame {idx} object R")
        t = finite_array(obj["translation_world_mm"], (3,), f"frame {idx} object t")
        object_world = mesh_local_mm @ R.T + t.reshape(1, 3)

        # Full mesh-vertex distances are computed exactly in a single frame-wise matrix.
        q2 = np.sum(cloud * cloud, axis=1, keepdims=True)
        r2 = np.sum(object_world * object_world, axis=1, keepdims=True).T
        d2 = q2 + r2 - 2.0 * (cloud @ object_world.T)
        np.maximum(d2, 0.0, out=d2)
        cloud_to_obj = np.sqrt(np.min(d2, axis=1))
        obj_to_cloud = np.sqrt(np.min(d2, axis=0))
        dist_cloud_to_object.append(cloud_to_obj)
        dist_object_to_cloud.append(obj_to_cloud)

        frame: dict[str, Any] = {
            "adapter_frame_index": idx,
            "source_frame_index": ref["source_frame_index"],
            "sample_id": sid,
            "time_4c4d": ref["time_4c4d"],
            "cloud_points": int(len(cloud)),
            "cloud_num_views": {
                str(k): int(np.sum(views == k)) for k in (2, 3, 4)
            },
            "object_confidence": object_confidence,
            "object_cloud_to_mesh_vertex_median_mm": frame_median(cloud_to_obj),
            "object_cloud_to_mesh_vertex_p90_mm": frame_p90(cloud_to_obj),
            "object_cloud_fraction_within_thresholds": {
                str(int(th)): frame_fraction(cloud_to_obj, th) for th in thresholds
            },
            "object_mesh_vertex_to_cloud_median_mm": frame_median(obj_to_cloud),
            "object_mesh_vertex_to_cloud_p90_mm": frame_p90(obj_to_cloud),
            "object_mesh_vertex_fraction_within_thresholds": {
                str(int(th)): frame_fraction(obj_to_cloud, th) for th in thresholds
            },
        }

        for side in ("left", "right"):
            hand_side = hand[side]
            conf = float(hand_side["confidence"])
            hand_confidence_values[side].append(conf)
            landmarks = finite_array(hand_side["landmarks_world_mm"], (21, 3), f"frame {idx} {side} landmarks")
            landmark_dist = nearest_distances(landmarks, cloud)
            dist_hand[side].append(landmark_dist)
            frame[f"{side}_hand_landmark_median_nearest_cloud_mm"] = frame_median(landmark_dist)
            frame[f"{side}_hand_landmark_p90_nearest_cloud_mm"] = frame_p90(landmark_dist)
            frame[f"{side}_hand_landmark_fraction_within_thresholds"] = {
                str(int(th)): frame_fraction(landmark_dist, th) for th in thresholds
            }

            vectors_value = interaction[f"{side}_to_object"]
            if not isinstance(vectors_value, list) or len(vectors_value) != 21:
                fail(f"frame {idx} {side} Interaction Field must contain 21 items")
            valid_targets = []
            for j, vector in enumerate(vectors_value):
                if vector is None:
                    continue
                vector_mm = finite_array(vector, (3,), f"frame {idx} {side} interaction vector {j}")
                valid_targets.append(landmarks[j] + vector_mm)
            targets = np.asarray(valid_targets, dtype=np.float64).reshape(-1, 3)
            target_dist = nearest_distances(targets, cloud)
            target_mesh_dist = nearest_distances(targets, object_world)
            dist_interaction[side].append(target_dist)
            dist_interaction_target_to_mesh.append(target_mesh_dist)
            frame[f"{side}_interaction_targets"] = int(len(targets))
            frame[f"{side}_interaction_target_median_nearest_cloud_mm"] = frame_median(target_dist)
            frame[f"{side}_interaction_target_p90_nearest_cloud_mm"] = frame_p90(target_dist)
            frame[f"{side}_interaction_target_fraction_within_thresholds"] = {
                str(int(th)): frame_fraction(target_dist, th) for th in thresholds
            }
            frame[f"{side}_interaction_target_median_nearest_mesh_vertex_mm"] = frame_median(target_mesh_dist)

        frame_rows.append(frame)
        if (idx + 1) % 25 == 0 or idx + 1 == EXPECTED_FRAMES:
            print(f"  audited {idx + 1}/{EXPECTED_FRAMES} timestamps")

    summary = {
        "frame_count": EXPECTED_FRAMES,
        "point_count": int(len(points_mm)),
        "point_count_per_frame": {
            "min": int(min(len(v) for v in frame_point_rows.values())),
            "max": int(max(len(v) for v in frame_point_rows.values())),
            "mean": float(np.mean([len(v) for v in frame_point_rows.values()])),
            "median": float(np.median([len(v) for v in frame_point_rows.values()])),
        },
        "point_support_by_number_of_views": {
            str(k): {"count": int(support_totals[k]), "fraction": float(support_totals[k] / n_cloud_total)}
            for k in (2, 3, 4)
        },
        "hand_landmark_to_cloud_proximity": {
            side: summarize_distances(dist_hand[side], thresholds) for side in ("left", "right")
        },
        "interaction_target_to_cloud_proximity": {
            side: summarize_distances(dist_interaction[side], thresholds) for side in ("left", "right")
        },
        "object_cloud_point_to_mesh_vertex_proximity": summarize_distances(dist_cloud_to_object, thresholds),
        "object_mesh_vertex_to_cloud_proximity": summarize_distances(dist_object_to_cloud, thresholds),
        "interaction_target_to_object_mesh_vertex_consistency": summarize_distances(dist_interaction_target_to_mesh, thresholds),
        "confidence": {
            "left_hand_mean": float(np.mean(hand_confidence_values["left"])),
            "right_hand_mean": float(np.mean(hand_confidence_values["right"])),
            "object_mean": float(np.mean(object_confidence_values)),
        },
    }

    report = {
        "status": "PASS",
        "test_type": "time_aware_sparse_cloud_vs_SHOW3D_annotation_spatial_proximity_audit",
        "scene": str(scene),
        "package": str(package),
        "point_cloud_ply": str(cloud_ply),
        "point_metrics_csv": str(cloud_csv),
        "coordinate_handling": {
            "cloud_source_units": "meters",
            "annotation_and_mesh_units": "millimeters",
            "conversion": "cloud xyz multiplied by 1000 before comparison",
            "common_coordinate_frame": "show3d_rig_world; moving back-mounted-rig frame",
            "frame_join": "adapter_frame_index -> frame_mapping.csv sample_id -> package annotations",
        },
        "thresholds_mm": list(thresholds),
        "object_mesh_vertex_count": int(len(mesh_local_mm)),
        "summary": summary,
        "limitations": [
            "These are spatial proximity and coverage diagnostics, not independent 3D accuracy measurements.",
            "Hand annotations are skeletal landmarks, not hand-surface meshes; landmark proximity does not prove that a nearby cloud point belongs to the hand.",
            "The sparse cloud is made from SIFT feature tracks; points may belong to the hand, object, or background.",
            "Object coverage uses distances to mesh vertices, not exact point-to-triangle surface distances, and vertex sampling is not area-weighted.",
            "Interaction Field vectors are nearest-object-vertex displacement annotations, not binary contact labels.",
            "SHOW3D rig-world moves with the participant; this audit remains participant-centric and is not room-fixed world reconstruction.",
            "Reprojection residuals used to triangulate the cloud are internal consistency checks, not independent ground truth.",
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=False)
    report_path = out_dir / "annotation_coverage_report.json"
    frame_csv_path = out_dir / "annotation_coverage_per_frame.csv"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if frame_rows:
        columns = list(frame_rows[0].keys())
        with frame_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(frame_rows)

    print(json.dumps({"status": report["status"], "frames": EXPECTED_FRAMES, "points": len(points_mm), "summary": summary}, indent=2))
    print(f"\nREPORT: {report_path}")
    print(f"PER_FRAME: {frame_csv_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        import sys
        print(f"ANNOTATION COVERAGE AUDIT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
