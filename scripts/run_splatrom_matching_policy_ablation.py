from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def fail(message: str) -> None:
    raise RuntimeError(message)


def import_script(path: Path, module_name: str) -> Any:
    if not path.is_file():
        fail(f"Required project script is missing: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        fail(f"Could not create an import spec for: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_builder_from_source(source: str, builder_path: Path, module_name: str) -> Any:
    namespace: dict[str, Any] = {
        "__file__": str(builder_path),
        "__name__": module_name,
        "__package__": None,
    }
    code = compile(source, str(builder_path), "exec")
    exec(code, namespace)
    # A SimpleNamespace lets the existing builder main() and its globals behave normally.
    from types import SimpleNamespace
    module = SimpleNamespace(**namespace)
    return module


def patch_medium_masks(source: str) -> str:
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
    return patched


def instrument_keypoint_counts(source: str) -> str:
    """Add comparable union/exclusive/ambiguous feature counts to every policy."""
    if '"exclusive_roi_keypoints_per_camera"' in source:
        return source
    old = '''        frame_reports.append({
            "adapter_frame_index": frame_idx, "source_frame_index": ref["source_frame_index"],'''
    new = '''        frame_reports.append({
            "adapter_frame_index": frame_idx, "source_frame_index": ref["source_frame_index"],
            "exclusive_roi_keypoints_per_camera": {
                VIEWS[ci]: int(np.count_nonzero(
                    (feature_data[ci]["region_codes"] > 0) &
                    ((feature_data[ci]["region_codes"] &
                      (feature_data[ci]["region_codes"] - 1)) == 0)
                )) for ci in range(len(VIEWS))
            },
            "ambiguous_roi_keypoints_per_camera": {
                VIEWS[ci]: int(np.count_nonzero(
                    (feature_data[ci]["region_codes"] != 0) &
                    ((feature_data[ci]["region_codes"] &
                      (feature_data[ci]["region_codes"] - 1)) != 0)
                )) for ci in range(len(VIEWS))
            },'''
    if source.count(old) != 1:
        fail("Could not locate unique frame-report block for keypoint instrumentation")
    return source.replace(old, new, 1)


def patch_exclusive_pooled_matching(source: str) -> str:
    """Match only exclusive ROI points, but pool all semantic classes together."""
    start_marker = "        dsu = DisjointSet()\n        pair_reports = []\n        edge_count = 0\n"
    end_marker = "\n\n        track_groups = dsu.groups()"
    if source.count(start_marker) != 1 or source.count(end_marker) != 1:
        fail("Could not locate the unique pairwise matching block for exclusive-only policy")
    start = source.index(start_marker)
    end = source.index(end_marker, start)
    replacement = '''        dsu = DisjointSet()
        pair_reports = []
        edge_count = 0
        for i in range(len(VIEWS)):
            for j in range(i + 1, len(VIEWS)):
                f1, f2 = feature_data[i], feature_data[j]
                # Keep only keypoints belonging to exactly one projected ROI region.
                # Crucially, descriptors from left hand, right hand, and object remain
                # pooled together, so cross-class matches are still permitted here.
                codes1 = f1["region_codes"]
                codes2 = f2["region_codes"]
                ids1 = np.flatnonzero((codes1 > 0) & ((codes1 & (codes1 - 1)) == 0))
                ids2 = np.flatnonzero((codes2 > 0) & ((codes2 & (codes2 - 1)) == 0))
                p1, p2 = f1["points"][ids1], f2["points"][ids2]
                d1, d2 = f1["descriptors"][ids1], f2["descriptors"][ids2]
                F = fundamental_from_cameras(camera_map[VIEWS[i]], camera_map[VIEWS[j]])
                G = sampson_matrix(F, p1, p2)
                eligible = int(np.count_nonzero(G <= SAMPSON_THRESHOLD_PX))
                mutual, forward_ratio_count = mutual_ratio_matches(d1, d2, G)
                for local_i, local_j in mutual:
                    node_a = (i, int(ids1[local_i]))
                    node_b = (j, int(ids2[local_j]))
                    dsu.union(node_a, node_b)
                    edge_count += 1
                pair_reports.append({
                    "pair": f"{VIEWS[i]}-{VIEWS[j]}",
                    "roi_keypoints_cam1": int(len(f1["roi_ids"])),
                    "roi_keypoints_cam2": int(len(f2["roi_ids"])),
                    "exclusive_keypoints_cam1": int(len(ids1)),
                    "exclusive_keypoints_cam2": int(len(ids2)),
                    "geometry_eligible_pairs_le_2px": eligible,
                    "forward_ratio_matches": int(forward_ratio_count),
                    "mutual_ratio_matches": int(len(mutual)),
                })'''
    return source[:start] + replacement + source[end:]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        fail(f"Expected CSV was not created: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def call_main(module: Any, argv: list[str]) -> int:
    previous = sys.argv
    try:
        sys.argv = argv
        return int(module.main())
    finally:
        sys.argv = previous


def summarize(values: list[float], threshold: float = 50.0) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0, "median": None, "p90": None, "mean": None, "fraction_le_threshold": None}
    return {
        "count": int(arr.size),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "mean": float(np.mean(arr)),
        "fraction_le_threshold": float(np.mean(arr <= threshold)),
    }


def build_variant_source(
    policy: str,
    base_source: str,
    gate_runner: Any,
) -> str:
    if policy == "roi_union":
        source = patch_medium_masks(base_source)
        return instrument_keypoint_counts(source)
    if policy == "exclusive_pooled":
        source = patch_medium_masks(base_source)
        source = patch_exclusive_pooled_matching(source)
        return instrument_keypoint_counts(source)
    if policy == "semantic_class_gated":
        # Reuse the tested semantic-gating patch from the preceding experiment.
        # It already applies Medium masks, exclusive keypoints, same-class matching,
        # track-class checks, per-class clouds, and the per-frame feature audit.
        return gate_runner.build_patched_builder_source(base_source)
    fail(f"Unknown policy: {policy}")


def run_builder(
    policy: str,
    source: str,
    builder_path: Path,
    scene: Path,
    package: Path,
    frames: str,
    max_features: int,
    cloud_dir: Path,
) -> dict[str, Any]:
    if cloud_dir.exists():
        fail(f"Variant cloud output already exists: {cloud_dir}")
    builder = load_builder_from_source(source, builder_path, f"splatrom_policy_{policy}")
    argv = [
        str(builder_path), "--scene", str(scene), "--package", str(package),
        "--frames", frames, "--max-features", str(max_features), "--out", str(cloud_dir),
    ]
    result = call_main(builder, argv)
    if result != 0:
        fail(f"Builder for {policy} returned nonzero status: {result}")
    report_path = cloud_dir / "roi_multiview_cloud_report.json"
    if not report_path.is_file():
        fail(f"Missing builder report: {report_path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def run_consensus_audit(audit_module: Any, tracks_path: Path, output_dir: Path) -> dict[str, Any]:
    argv = [str(audit_module.__file__), "--tracks", str(tracks_path), "--out", str(output_dir)]
    result = call_main(audit_module, argv)
    if result != 0:
        fail(f"Semantic consensus audit returned nonzero status for {tracks_path}")
    report_path = output_dir / "roi_semantic_consensus_report.json"
    if not report_path.is_file():
        fail(f"Missing semantic consensus report: {report_path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def aggregate_feature_counts(builder_report: dict[str, Any]) -> dict[str, int]:
    frames = builder_report.get("frame_reports", [])
    union_total = 0
    exclusive_total = 0
    ambiguous_total = 0
    for frame in frames:
        union_total += sum(int(v) for v in frame.get("roi_keypoints_per_camera", {}).values())
        exclusive_total += sum(int(v) for v in frame.get("exclusive_roi_keypoints_per_camera", {}).values())
        ambiguous_total += sum(int(v) for v in frame.get("ambiguous_roi_keypoints_per_camera", {}).values())
    return {
        "roi_union_keypoints_all_views_all_frames": union_total,
        "exclusive_keypoints_all_views_all_frames": exclusive_total,
        "ambiguous_keypoints_all_views_all_frames": ambiguous_total,
    }


def run_policy(
    policy: str,
    builder_source: str,
    root: Path,
    builder_path: Path,
    scene: Path,
    package: Path,
    frames: str,
    max_features: int,
    output_root: Path,
    audit_module: Any,
    gate_runner: Any,
    surface_module: Any,
) -> dict[str, Any]:
    print(f"\n{'=' * 78}\nPOLICY: {policy}\n{'=' * 78}")
    variant_dir = output_root / policy
    cloud_dir = variant_dir / "cloud"
    consensus_dir = variant_dir / "consensus"
    variant_dir.mkdir(parents=True, exist_ok=False)

    builder_report = run_builder(
        policy, builder_source, builder_path, scene, package, frames, max_features, cloud_dir
    )
    tracks_path = cloud_dir / "roi_multiview_tracks.csv"
    tracks = read_csv(tracks_path)
    if not tracks:
        fail(f"Policy {policy} produced no accepted tracks; cannot run semantic audit")
    consensus_report = run_consensus_audit(audit_module, tracks_path, consensus_dir)
    consensus_tracks = read_csv(consensus_dir / "roi_semantic_consensus_tracks.csv")
    if len(consensus_tracks) != len(tracks):
        fail(f"{policy}: consensus audit row count differs from the builder track count")

    print(f"  Computing exact point-to-triangle distances for {len(tracks)} tracks ...")
    surface_distances = gate_runner.exact_surface_distances(tracks, package, surface_module)

    support = Counter(str(int(row["num_views"])) for row in tracks)
    frame_rows = read_csv(cloud_dir / "roi_multiview_frame_summary.csv")
    accepted_per_frame = [int(row["accepted_tracks"]) for row in frame_rows]
    accepted_3plus_per_frame = [int(row["accepted_3plus"]) for row in frame_rows]
    zero_frames = sum(value == 0 for value in accepted_per_frame)
    nonzero = [value for value in accepted_per_frame if value > 0]

    strict_object_indices = [
        i for i, row in enumerate(consensus_tracks)
        if row.get("roi_semantic_consensus") == "strict_single_class_consensus"
        and row.get("shared_roi_regions") == "object"
    ]
    strict_object_distances = [float(surface_distances[i]) for i in strict_object_indices]
    reprojection_median = [float(row["median_reprojection_px"]) for row in tracks]
    reprojection_max = [float(row["max_reprojection_px"]) for row in tracks]

    counts = consensus_report["track_classification_counts"]
    fractions = consensus_report["track_classification_fractions"]
    features = aggregate_feature_counts(builder_report)
    frames_in_report = builder_report.get("frame_reports", [])
    edge_total = sum(int(frame.get("pairwise_mutual_edges", 0)) for frame in frames_in_report)
    frames_with_3plus = sum(value > 0 for value in accepted_3plus_per_frame)

    class_track_counts = Counter()
    if "semantic_class" in tracks[0]:
        class_track_counts.update(row.get("semantic_class", "unknown") for row in tracks)

    result: dict[str, Any] = {
        "policy": policy,
        "track_count": len(tracks),
        "tracks_2view": int(support.get("2", 0)),
        "tracks_3view": int(support.get("3", 0)),
        "tracks_4view": int(support.get("4", 0)),
        "tracks_3plus": int(support.get("3", 0) + support.get("4", 0)),
        "tracks_3plus_fraction": float((support.get("3", 0) + support.get("4", 0)) / len(tracks)),
        "zero_track_frames": int(zero_frames),
        "frames_with_tracks": int(len(frame_rows) - zero_frames),
        "frames_with_3plus_tracks": int(frames_with_3plus),
        "mean_tracks_per_frame": float(np.mean(accepted_per_frame)) if accepted_per_frame else None,
        "median_tracks_per_frame": float(np.median(accepted_per_frame)) if accepted_per_frame else None,
        "mean_tracks_on_nonzero_frames": float(np.mean(nonzero)) if nonzero else None,
        "max_tracks_in_frame": int(max(accepted_per_frame)) if accepted_per_frame else 0,
        **features,
        "exclusive_keypoint_fraction_of_union": (
            float(features["exclusive_keypoints_all_views_all_frames"] /
                  features["roi_union_keypoints_all_views_all_frames"])
            if features["roi_union_keypoints_all_views_all_frames"] else None
        ),
        "pairwise_mutual_edges_all_frames": int(edge_total),
        "strict_single_class_count": int(counts["strict_single_class_consensus"]),
        "strict_single_class_fraction": float(fractions["strict_single_class_consensus"]),
        "ambiguous_count": int(counts["shared_region_nonexclusive"]),
        "ambiguous_fraction": float(fractions["shared_region_nonexclusive"]),
        "cross_region_conflict_count": int(counts["cross_region_conflict"]),
        "cross_region_conflict_fraction": float(fractions["cross_region_conflict"]),
        "strict_object_count": int(len(strict_object_indices)),
        "strict_object_surface_distance_mm": summarize(strict_object_distances),
        "all_track_surface_distance_mm": summarize(surface_distances.tolist()),
        "median_reprojection_px": summarize(reprojection_median, threshold=2.0),
        "max_reprojection_px": summarize(reprojection_max, threshold=4.0),
        "camera_pair_compatibility": consensus_report.get("camera_pair_consistency", {}),
        "semantic_gated_class_counts_by_construction": dict(class_track_counts),
        "cloud_output": str(cloud_dir.relative_to(root)),
        "consensus_output": str(consensus_dir.relative_to(root)),
    }
    print(
        f"  RESULT {policy}: tracks={len(tracks)} | 3+={result['tracks_3plus']} | "
        f"strict={result['strict_single_class_count']} | ambiguous={result['ambiguous_count']} | "
        f"conflict={result['cross_region_conflict_count']} | "
        f"zero_frames={zero_frames}/{len(frame_rows)}"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Controlled three-policy SplatROM matching ablation: ROI union, exclusive pooled, "
            "and exclusive semantic-class-gated matching. All geometry and mask settings are fixed."
        )
    )
    parser.add_argument("--scene", type=Path, default=None)
    parser.add_argument("--package", type=Path, default=None)
    parser.add_argument("--frames", default="all", help="'all' or comma-separated adapter-frame indices")
    parser.add_argument("--max-features", type=int, default=6000)
    parser.add_argument("--out", type=Path, default=None, help="New output directory; must not already exist")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    scripts = root / "scripts"
    scene = (args.scene or (root.parent / "4C4D" / "data" / "SplatROM" / "ISH822_aria_inspecting_3ab0")).resolve()
    package = (args.package or (root / "data" / "processed" / "splatrom_v1")).resolve()
    output_root = (args.out or (root / "diagnostics" / "matching_policy_ablation_v1")).resolve()
    builder_path = scripts / "build_splatrom_roi_multiview_cloud_semantic.py"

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
        fail(f"Output root already exists; refusing to overwrite: {output_root}")
    if not (scene / "frame_mapping.csv").is_file():
        fail(f"Missing scene frame mapping: {scene / 'frame_mapping.csv'}")
    if not (package / "geometry" / "object_mesh.npz").is_file():
        fail(f"Missing object mesh under: {package}")
    if not builder_path.is_file():
        fail(f"Missing semantic multiview builder: {builder_path}")

    audit_module = import_script(
        scripts / "audit_splatrom_roi_semantic_consensus.py", "splatrom_policy_semantic_consensus"
    )
    surface_module = import_script(
        scripts / "audit_splatrom_roi_surface_distances.py", "splatrom_policy_surface_distance"
    )
    gate_runner = import_script(
        scripts / "run_splatrom_semantic_gated_experiment.py", "splatrom_policy_gate_runner"
    )
    base_source = builder_path.read_text(encoding="utf-8")
    policies = ("roi_union", "exclusive_pooled", "semantic_class_gated")
    policy_sources = {
        policy: build_variant_source(policy, base_source, gate_runner)
        for policy in policies
    }
    # Fail early if any transformation accidentally leaves the baseline's original matching block.
    for policy, source in policy_sources.items():
        if policy == "exclusive_pooled" and '"exclusive_keypoints_cam1"' not in source:
            fail("Exclusive-pooled patch validation failed")
        if policy == "semantic_class_gated" and '"semantic_class": semantic_class' not in source:
            fail("Semantic-gated patch validation failed")
        if '"exclusive_roi_keypoints_per_camera"' not in source:
            fail(f"Feature-count instrumentation missing for policy {policy}")

    output_root.mkdir(parents=True, exist_ok=False)
    results = []
    try:
        for policy in policies:
            results.append(run_policy(
                policy=policy,
                builder_source=policy_sources[policy],
                root=root,
                builder_path=builder_path,
                scene=scene,
                package=package,
                frames=args.frames,
                max_features=args.max_features,
                output_root=output_root,
                audit_module=audit_module,
                gate_runner=gate_runner,
                surface_module=surface_module,
            ))

        report = {
            "status": "PASS",
            "experiment": "three_policy_matching_ablation",
            "scene": "ISH822/aria_inspecting_3ab0",
            "frames_argument": args.frames,
            "mask_variant": {
                "hand_line_thickness_px": 32,
                "hand_joint_radius_px": 16,
                "object_mask_dilation_px": 8,
            },
            "fixed_parameters": {
                "max_sift_features": args.max_features,
                "ratio_test": 0.75,
                "calibrated_sampson_threshold_px": 2.0,
                "median_reprojection_threshold_px": 2.0,
                "max_reprojection_threshold_px": 4.0,
                "minimum_parallax_deg": 1.0,
                "triangulation": "multi-view DLT; positive depth in every observation",
                "feature_detector": "same SIFT implementation and max-feature setting in all policies",
            },
            "policies": [
                {
                    "name": "roi_union",
                    "definition": "All keypoints inside the union of projected hand/object masks are matched together; ambiguous keypoints are retained and cross-class matches are allowed.",
                },
                {
                    "name": "exclusive_pooled",
                    "definition": "Only keypoints inside exactly one projected ROI class are retained; descriptor matching remains pooled across left hand, right hand, and object, so cross-class matches remain possible.",
                },
                {
                    "name": "semantic_class_gated",
                    "definition": "Only exclusive keypoints are retained and descriptor matching is performed independently within each ROI class; accepted tracks are checked to have one identical class across all observations.",
                },
            ],
            "results": results,
            "interpretation_warnings": [
                "All projected ROI classes are derived from existing hand skeleton and object mesh annotations, not independent image segmentation ground truth.",
                "A zero ambiguity/conflict count under semantic_class_gated is enforced by the matching rule and must not be reported as independently measured semantic accuracy.",
                "Differences between policies reflect both candidate-keypoint selection and descriptor-pool restrictions; SIFT, masks, calibration, epipolar thresholds, triangulation, and acceptance thresholds are fixed.",
                "The three runs are deterministic re-executions over the same frames and image/calibration inputs; SIFT is recomputed separately for each policy.",
                "Point-to-triangle distances are unsigned geometric distances to the posed object mesh and are not contact labels or proof of surface visibility.",
                "No Gaussian optimization, CUDA rasterization, temporal feature identity tracking, or 4C4D training is performed.",
            ],
        }
        json_path = output_root / "matching_policy_ablation_report.json"
        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        csv_fields = [
            "policy", "track_count", "tracks_2view", "tracks_3view", "tracks_4view", "tracks_3plus",
            "tracks_3plus_fraction", "zero_track_frames", "frames_with_tracks", "frames_with_3plus_tracks",
            "mean_tracks_per_frame", "median_tracks_per_frame", "mean_tracks_on_nonzero_frames",
            "max_tracks_in_frame", "roi_union_keypoints_all_views_all_frames",
            "exclusive_keypoints_all_views_all_frames", "ambiguous_keypoints_all_views_all_frames",
            "exclusive_keypoint_fraction_of_union", "pairwise_mutual_edges_all_frames",
            "strict_single_class_count", "strict_single_class_fraction", "ambiguous_count", "ambiguous_fraction",
            "cross_region_conflict_count", "cross_region_conflict_fraction", "strict_object_count",
            "strict_object_surface_median_mm", "strict_object_surface_p90_mm",
            "strict_object_surface_fraction_le_50mm", "all_track_surface_median_mm",
            "all_track_surface_p90_mm", "all_track_surface_fraction_le_50mm",
            "median_reprojection_median_px", "median_reprojection_p90_px",
            "max_reprojection_median_px", "max_reprojection_p90_px",
        ]
        csv_path = output_root / "matching_policy_ablation_comparison.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=csv_fields)
            writer.writeheader()
            for item in results:
                strict_obj = item["strict_object_surface_distance_mm"]
                all_surface = item["all_track_surface_distance_mm"]
                median_reproj = item["median_reprojection_px"]
                max_reproj = item["max_reprojection_px"]
                writer.writerow({
                    "policy": item["policy"],
                    **{k: item[k] for k in csv_fields if k in item},
                    "strict_object_surface_median_mm": strict_obj["median"],
                    "strict_object_surface_p90_mm": strict_obj["p90"],
                    "strict_object_surface_fraction_le_50mm": strict_obj["fraction_le_threshold"],
                    "all_track_surface_median_mm": all_surface["median"],
                    "all_track_surface_p90_mm": all_surface["p90"],
                    "all_track_surface_fraction_le_50mm": all_surface["fraction_le_threshold"],
                    "median_reprojection_median_px": median_reproj["median"],
                    "median_reprojection_p90_px": median_reproj["p90"],
                    "max_reprojection_median_px": max_reproj["median"],
                    "max_reprojection_p90_px": max_reproj["p90"],
                })

        print("\n=== THREE-POLICY MATCHING ABLATION COMPLETE ===")
        print("Report:", json_path)
        print("Comparison:", csv_path)
        for item in results:
            print(
                f"{item['policy']}: tracks={item['track_count']} | 3+={item['tracks_3plus']} | "
                f"strict={item['strict_single_class_count']} | ambiguous={item['ambiguous_count']} | "
                f"conflict={item['cross_region_conflict_count']} | zero_frames={item['zero_track_frames']}"
            )
        return 0
    except BaseException:
        # A failed run should not leave an output root that blocks a clean retry.
        shutil.rmtree(output_root, ignore_errors=True)
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"MATCHING POLICY ABLATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
