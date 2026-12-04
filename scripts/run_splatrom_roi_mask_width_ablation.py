from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


VARIANTS: dict[str, dict[str, int]] = {
    "baseline_48_24_12": {
        "hand_line_thickness_px": 48,
        "hand_joint_radius_px": 24,
        "object_mask_dilation_px": 12,
    },
    "medium_32_16_8": {
        "hand_line_thickness_px": 32,
        "hand_joint_radius_px": 16,
        "object_mask_dilation_px": 8,
    },
    "tight_20_10_4": {
        "hand_line_thickness_px": 20,
        "hand_joint_radius_px": 10,
        "object_mask_dilation_px": 4,
    },
}


def fail(message: str) -> None:
    raise RuntimeError(message)


def import_script(path: Path, module_name: str):
    if not path.is_file():
        fail(f"Required project script is missing: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        fail(f"Could not create an import spec for: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        fail(f"Expected CSV was not created: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(values: list[float]) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0, "median": None, "p90": None, "mean": None, "fraction_le_50mm": None}
    return {
        "count": int(arr.size),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "mean": float(np.mean(arr)),
        "fraction_le_50mm": float(np.mean(arr <= 50.0)),
    }


def exact_surface_distances(
    tracks: list[dict[str, str]],
    package_dir: Path,
    surface_module: Any,
) -> np.ndarray:
    """Compute exact point-to-triangle distances in mm for every reconstructed track."""
    mesh_path = package_dir / "geometry" / "object_mesh.npz"
    objects_path = package_dir / "annotations" / "objects.jsonl"
    if not mesh_path.is_file() or not objects_path.is_file():
        fail(f"Missing mesh/pose input under: {package_dir}")

    with np.load(mesh_path) as mesh:
        vertices_local = surface_module.finite_array(
            mesh["vertices_object_frame_mm"], None, "object mesh vertices"
        )
        faces = np.asarray(mesh["faces"], dtype=np.int64)
    triangles_all = vertices_local[faces]
    cross = np.cross(
        triangles_all[:, 1] - triangles_all[:, 0],
        triangles_all[:, 2] - triangles_all[:, 0],
    )
    twice_area = np.linalg.norm(cross, axis=1)
    valid_face_indices = np.flatnonzero(np.isfinite(twice_area) & (twice_area > 1e-8))
    if valid_face_indices.size == 0:
        fail("Object mesh has no nondegenerate triangles")

    objects = surface_module.index_by_sample(
        surface_module.load_jsonl(objects_path), "objects"
    )
    groups: dict[str, list[int]] = defaultdict(list)
    points = np.asarray(
        [[float(r["x_mm"]), float(r["y_mm"]), float(r["z_mm"])] for r in tracks],
        dtype=np.float64,
    )
    if points.shape != (len(tracks), 3) or not np.isfinite(points).all():
        fail("Track XYZ contains invalid values")
    for i, row in enumerate(tracks):
        sid = row["sample_id"]
        if sid not in objects:
            fail(f"Object pose is missing for sample_id: {sid}")
        groups[sid].append(i)

    distances = np.empty(len(tracks), dtype=np.float64)
    for frame_pos, (sid, indices) in enumerate(groups.items(), 1):
        obj = objects[sid]
        R = surface_module.finite_array(
            obj["rotation_object_to_world"], (3, 3), f"{sid} object rotation"
        )
        t = surface_module.finite_array(
            obj["translation_world_mm"], (3,), f"{sid} object translation"
        )
        vertices_world = vertices_local @ R.T + t.reshape(1, 3)
        triangles_world = vertices_world[faces[valid_face_indices]]
        block_distances, _ = surface_module.point_to_mesh(points[indices], triangles_world)
        distances[np.asarray(indices, dtype=np.int64)] = block_distances
        if frame_pos % 50 == 0 or frame_pos == len(groups):
            print(f"    exact surface distances: {frame_pos}/{len(groups)} timestamps")
    return distances


def invoke_builder(
    builder: Any,
    variant: dict[str, int],
    scene: Path,
    package: Path,
    frames: str,
    max_features: int,
    out_dir: Path,
) -> None:
    builder.HAND_LINE_THICKNESS = variant["hand_line_thickness_px"]
    builder.HAND_JOINT_RADIUS = variant["hand_joint_radius_px"]
    builder.OBJECT_DILATION_PX = variant["object_mask_dilation_px"]
    argv = [
        str(builder.__file__),
        "--scene", str(scene),
        "--package", str(package),
        "--frames", frames,
        "--max-features", str(max_features),
        "--out", str(out_dir),
    ]
    previous = sys.argv
    try:
        sys.argv = argv
        result = builder.main()
    finally:
        sys.argv = previous
    if result != 0:
        fail(f"Semantic multi-view builder returned nonzero status: {result}")


def invoke_consensus(audit: Any, tracks_path: Path, out_dir: Path) -> dict[str, Any]:
    previous = sys.argv
    try:
        sys.argv = [str(audit.__file__), "--tracks", str(tracks_path), "--out", str(out_dir)]
        result = audit.main()
    finally:
        sys.argv = previous
    if result != 0:
        fail(f"Semantic consensus audit returned nonzero status: {result}")
    report_path = out_dir / "roi_semantic_consensus_report.json"
    if not report_path.is_file():
        fail(f"Consensus report was not created: {report_path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def run_variant(
    name: str,
    parameters: dict[str, int],
    root: Path,
    scene: Path,
    package: Path,
    frames: str,
    max_features: int,
    output_root: Path,
    builder: Any,
    consensus_audit: Any,
    surface_module: Any,
) -> dict[str, Any]:
    print(f"\n{'=' * 72}\nVARIANT: {name} | {parameters}\n{'=' * 72}")
    variant_dir = output_root / name
    builder_dir = variant_dir / "cloud"
    consensus_dir = variant_dir / "consensus"
    if variant_dir.exists():
        fail(f"Variant output already exists; refusing to overwrite: {variant_dir}")

    invoke_builder(builder, parameters, scene, package, frames, max_features, builder_dir)
    tracks_path = builder_dir / "roi_multiview_tracks.csv"
    tracks = read_csv(tracks_path)
    if not tracks:
        fail(f"Variant {name} produced zero tracks; semantic audit cannot proceed")

    consensus = invoke_consensus(consensus_audit, tracks_path, consensus_dir)
    consensus_tracks = read_csv(consensus_dir / "roi_semantic_consensus_tracks.csv")
    if len(consensus_tracks) != len(tracks):
        fail(f"{name}: consensus rows do not match builder track rows")

    print("  Computing exact point-to-triangle distances ...")
    surface_distances = exact_surface_distances(tracks, package, surface_module)
    reproj_median = [float(r["median_reprojection_px"]) for r in tracks]
    reproj_max = [float(r["max_reprojection_px"]) for r in tracks]
    support = {str(k): 0 for k in (2, 3, 4)}
    for row in tracks:
        support[str(int(row["num_views"]))] += 1

    strict_object_ids = [
        i for i, row in enumerate(consensus_tracks)
        if row.get("roi_semantic_consensus") == "strict_single_class_consensus"
        and row.get("shared_roi_regions") == "object"
    ]
    strict_object_surface = [float(surface_distances[i]) for i in strict_object_ids]

    builder_report_path = builder_dir / "roi_multiview_cloud_report.json"
    builder_report = json.loads(builder_report_path.read_text(encoding="utf-8"))
    roi_keypoints_total = sum(
        int(sum(frame["roi_keypoints_per_camera"].values()))
        for frame in builder_report["frame_reports"]
    )
    per_frame_rows = read_csv(builder_dir / "roi_multiview_frame_summary.csv")
    zero_track_frames = sum(int(r["accepted_tracks"]) == 0 for r in per_frame_rows)

    counts = consensus["track_classification_counts"]
    fractions = consensus["track_classification_fractions"]
    pair_report = consensus["camera_pair_consistency"]
    total_pair_observations = sum(int(v["observation_pairs"]) for v in pair_report.values())
    compatible_pair_observations = sum(int(v["region_compatible_pairs"]) for v in pair_report.values())

    result: dict[str, Any] = {
        "variant": name,
        **parameters,
        "track_count": len(tracks),
        "tracks_2view": support["2"],
        "tracks_3view": support["3"],
        "tracks_4view": support["4"],
        "tracks_3plus_count": support["3"] + support["4"],
        "tracks_3plus_fraction": float((support["3"] + support["4"]) / len(tracks)),
        "zero_track_frames": int(zero_track_frames),
        "roi_keypoints_total_all_cameras_all_frames": int(roi_keypoints_total),
        "strict_single_class_consensus_count": int(counts["strict_single_class_consensus"]),
        "strict_single_class_consensus_fraction": float(fractions["strict_single_class_consensus"]),
        "shared_region_nonexclusive_count": int(counts["shared_region_nonexclusive"]),
        "shared_region_nonexclusive_fraction": float(fractions["shared_region_nonexclusive"]),
        "cross_region_conflict_count": int(counts["cross_region_conflict"]),
        "cross_region_conflict_fraction": float(fractions["cross_region_conflict"]),
        "strict_object_consensus_count": len(strict_object_ids),
        "strict_object_surface_distance_mm": summarize(strict_object_surface),
        "all_track_surface_distance_mm": summarize(surface_distances.tolist()),
        "per_track_median_reprojection_px": summarize(reproj_median),
        "per_track_max_reprojection_px": summarize(reproj_max),
        "camera_pair_compatibility_fraction": (
            float(compatible_pair_observations / total_pair_observations)
            if total_pair_observations else None
        ),
        "camera_pair_consistency": pair_report,
        "semantic_consensus_counts_by_view_support": consensus["by_view_support"],
        "builder_output": str(builder_dir),
        "consensus_output": str(consensus_dir),
    }
    print(
        f"  SUMMARY {name}: tracks={len(tracks)}, strict={counts['strict_single_class_consensus']}, "
        f"ambiguous={counts['shared_region_nonexclusive']}, conflict={counts['cross_region_conflict']}, "
        f"surface_median={result['all_track_surface_distance_mm']['median']:.2f} mm"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run a controlled 3-level SplatROM ROI mask-width ablation. "
            "SIFT, epipolar gating, descriptor matching, and triangulation settings remain fixed."
        )
    )
    parser.add_argument("--scene", type=Path, default=None)
    parser.add_argument("--package", type=Path, default=None)
    parser.add_argument("--frames", default="all", help="'all' or comma-separated adapter-frame indices")
    parser.add_argument("--max-features", type=int, default=6000)
    parser.add_argument("--variants", default=",".join(VARIANTS), help="Comma-separated variant names; default runs all three")
    parser.add_argument("--out", type=Path, default=None, help="New output directory; must not already exist")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    scripts = root / "scripts"
    scene = (args.scene or (root.parent / "4C4D" / "data" / "SplatROM" / "ISH822_aria_inspecting_3ab0")).resolve()
    package = (args.package or (root / "data" / "processed" / "splatrom_v1")).resolve()
    output_root = (args.out or (root / "diagnostics" / "roi_mask_ablation_v1")).resolve()

    selected = [x.strip() for x in args.variants.split(",") if x.strip()]
    if not selected or len(set(selected)) != len(selected):
        fail("--variants must contain one or more unique variant names")
    unknown = set(selected) - set(VARIANTS)
    if unknown:
        fail(f"Unknown variants: {sorted(unknown)}; valid variants: {sorted(VARIANTS)}")
    if args.max_features < 100:
        fail("--max-features must be at least 100")
    if args.frames.strip().lower() != "all":
        try:
            frame_indices = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
        except ValueError:
            fail("--frames must be 'all' or comma-separated integer adapter-frame indices")
        if (not frame_indices or len(set(frame_indices)) != len(frame_indices)
                or any(x < 0 or x >= 297 for x in frame_indices)):
            fail("--frames must contain unique adapter-frame indices in [0,296]")
    if output_root.exists():
        fail(f"Output root already exists; refusing to overwrite: {output_root}\nChoose a new --out path.")
    if not (scene / "frame_mapping.csv").is_file():
        fail(f"Missing frame mapping: {scene / 'frame_mapping.csv'}")
    if not (package / "geometry" / "object_mesh.npz").is_file():
        fail(f"Missing object mesh under: {package}")

    builder = import_script(
        scripts / "build_splatrom_roi_multiview_cloud_semantic.py", "splatrom_semantic_builder_ablation"
    )
    consensus_audit = import_script(
        scripts / "audit_splatrom_roi_semantic_consensus.py", "splatrom_semantic_consensus_ablation"
    )
    surface_module = import_script(
        scripts / "audit_splatrom_roi_surface_distances.py", "splatrom_surface_distance_ablation"
    )

    output_root.mkdir(parents=True, exist_ok=False)
    results = []
    for name in selected:
        results.append(
            run_variant(
                name=name,
                parameters=VARIANTS[name],
                root=root,
                scene=scene,
                package=package,
                frames=args.frames,
                max_features=args.max_features,
                output_root=output_root,
                builder=builder,
                consensus_audit=consensus_audit,
                surface_module=surface_module,
            )
        )

    json_path = output_root / "mask_ablation_comparison.json"
    csv_path = output_root / "mask_ablation_comparison.csv"
    report = {
        "status": "PASS",
        "scope": (
            "Controlled ROI mask-width ablation. Each run rebuilds ROI-guided tracks from the same images, "
            "calibration, annotations, and feature/matching/triangulation settings. The ROI masks remain "
            "annotation-derived; semantic agreement is not independent ground truth."
        ),
        "scene": "ISH822/aria_inspecting_3ab0",
        "frames_argument": args.frames,
        "max_sift_features": args.max_features,
        "fixed_parameters": {
            "ratio_test": 0.75,
            "calibrated_sampson_threshold_px": 2.0,
            "max_reprojection_px": 4.0,
            "median_reprojection_px": 2.0,
            "minimum_parallax_deg": 1.0,
            "matching": "strict mutual ratio matches after calibrated epipolar gating",
            "triangulation": "multi-view DLT with positive depth in all observations",
        },
        "variants": results,
        "interpretation_warnings": [
            "The 2D ROI masks are projected from existing hand skeleton and object mesh annotations.",
            "Strict mask consensus means every observation falls in exactly one same projected ROI class; it does not prove physical identity of a matched feature.",
            "Shared-region nonexclusive tracks are ambiguous because one or more keypoints fall in overlapping projected masks.",
            "Cross-region conflict tracks have no shared projected ROI class across their observations.",
            "Point-to-triangle distances are unsigned geometric distances to the posed object mesh, not contact labels or proof of visibility.",
            "No Gaussian optimization, CUDA rasterization, or 4C4D training is performed.",
        ],
    }
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fields = [
        "variant", "hand_line_thickness_px", "hand_joint_radius_px", "object_mask_dilation_px",
        "track_count", "tracks_2view", "tracks_3view", "tracks_4view", "tracks_3plus_count", "tracks_3plus_fraction",
        "zero_track_frames", "roi_keypoints_total_all_cameras_all_frames",
        "strict_single_class_consensus_count", "strict_single_class_consensus_fraction",
        "shared_region_nonexclusive_count", "shared_region_nonexclusive_fraction",
        "cross_region_conflict_count", "cross_region_conflict_fraction",
        "strict_object_consensus_count", "strict_object_surface_median_mm",
        "strict_object_surface_p90_mm", "strict_object_surface_fraction_le_50mm",
        "all_surface_median_mm", "all_surface_p90_mm", "all_surface_fraction_le_50mm",
        "median_reprojection_median_px", "p90_reprojection_median_px",
        "median_reprojection_max_px", "p90_reprojection_max_px",
        "camera_pair_compatibility_fraction",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in results:
            strict_obj = item["strict_object_surface_distance_mm"]
            all_surface = item["all_track_surface_distance_mm"]
            reproj_med = item["per_track_median_reprojection_px"]
            reproj_max = item["per_track_max_reprojection_px"]
            writer.writerow({
                "variant": item["variant"],
                "hand_line_thickness_px": item["hand_line_thickness_px"],
                "hand_joint_radius_px": item["hand_joint_radius_px"],
                "object_mask_dilation_px": item["object_mask_dilation_px"],
                "track_count": item["track_count"],
                "tracks_2view": item["tracks_2view"],
                "tracks_3view": item["tracks_3view"],
                "tracks_4view": item["tracks_4view"],
                "tracks_3plus_count": item["tracks_3plus_count"],
                "tracks_3plus_fraction": item["tracks_3plus_fraction"],
                "zero_track_frames": item["zero_track_frames"],
                "roi_keypoints_total_all_cameras_all_frames": item["roi_keypoints_total_all_cameras_all_frames"],
                "strict_single_class_consensus_count": item["strict_single_class_consensus_count"],
                "strict_single_class_consensus_fraction": item["strict_single_class_consensus_fraction"],
                "shared_region_nonexclusive_count": item["shared_region_nonexclusive_count"],
                "shared_region_nonexclusive_fraction": item["shared_region_nonexclusive_fraction"],
                "cross_region_conflict_count": item["cross_region_conflict_count"],
                "cross_region_conflict_fraction": item["cross_region_conflict_fraction"],
                "strict_object_consensus_count": item["strict_object_consensus_count"],
                "strict_object_surface_median_mm": strict_obj["median"],
                "strict_object_surface_p90_mm": strict_obj["p90"],
                "strict_object_surface_fraction_le_50mm": strict_obj["fraction_le_50mm"],
                "all_surface_median_mm": all_surface["median"],
                "all_surface_p90_mm": all_surface["p90"],
                "all_surface_fraction_le_50mm": all_surface["fraction_le_50mm"],
                "median_reprojection_median_px": reproj_med["median"],
                "p90_reprojection_median_px": reproj_med["p90"],
                "median_reprojection_max_px": reproj_max["median"],
                "p90_reprojection_max_px": reproj_max["p90"],
                "camera_pair_compatibility_fraction": item["camera_pair_compatibility_fraction"],
            })

    print("\n=== MASK WIDTH ABLATION COMPLETE ===")
    print("Comparison JSON:", json_path)
    print("Comparison CSV:", csv_path)
    for item in results:
        print(
            f"{item['variant']}: tracks={item['track_count']} | "
            f"strict={item['strict_single_class_consensus_fraction']:.3f} | "
            f"conflict={item['cross_region_conflict_fraction']:.3f} | "
            f"surface median={item['all_track_surface_distance_mm']['median']:.2f} mm"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ROI MASK WIDTH ABLATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
