from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REGIONS = ("left_hand", "right_hand", "object")


def fail(message: str) -> None:
    raise RuntimeError(message)


def read_tracks(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        fail(f"Track CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "adapter_frame_index", "source_frame_index", "sample_id", "num_views",
            "camera_names", "frame_track_index", "observation_regions_json",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            fail(f"Track CSV is missing required columns: {sorted(missing)}")
        return list(reader)


def analyse_track(row: dict[str, str]) -> dict[str, Any]:
    try:
        observations = json.loads(row["observation_regions_json"])
    except json.JSONDecodeError as exc:
        fail(f"Invalid observation_regions_json for {row.get('sample_id')} track {row.get('frame_track_index')}: {exc}")
    if not isinstance(observations, list) or len(observations) < 2:
        fail(f"Expected >=2 observations for {row.get('sample_id')} track {row.get('frame_track_index')}")

    expected_views = int(row["num_views"])
    declared_cameras = row["camera_names"].split(";") if row["camera_names"] else []
    observed_cameras = [str(x.get("camera", "")) for x in observations]
    if len(observations) != expected_views or observed_cameras != declared_cameras:
        fail(
            f"Observation/camera mismatch for {row.get('sample_id')} track {row.get('frame_track_index')}: "
            f"num_views={expected_views}, camera_names={declared_cameras}, observations={observed_cameras}"
        )

    sets: list[set[str]] = []
    serialised_sets: list[str] = []
    for obs in observations:
        labels = obs.get("roi_regions")
        if not isinstance(labels, list):
            fail("Each observation must contain a roi_regions list")
        label_set = {str(x) for x in labels}
        unknown = label_set - set(REGIONS)
        if unknown:
            fail(f"Unknown projected ROI labels: {sorted(unknown)}")
        if not label_set:
            fail("A matched keypoint has no projected ROI membership despite being selected from the ROI union")
        sets.append(label_set)
        serialised_sets.append("+".join(x for x in REGIONS if x in label_set))

    shared = set.intersection(*sets)
    all_single = all(len(s) == 1 for s in sets)
    if all_single and len(shared) == 1:
        category = "strict_single_class_consensus"
    elif shared:
        category = "shared_region_nonexclusive"
    else:
        category = "cross_region_conflict"

    return {
        "observation_count": len(observations),
        "observation_sets": sets,
        "observation_sets_text": ";".join(serialised_sets),
        "shared_regions": [x for x in REGIONS if x in shared],
        "classification": category,
        "observations": observations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit cross-view consistency of SplatROM projected hand/object ROI memberships."
    )
    parser.add_argument("--tracks", type=Path, required=True, help="Track CSV from the semantic-export builder")
    parser.add_argument("--out", type=Path, required=True, help="New output directory under diagnostics/")
    args = parser.parse_args()

    tracks_path = args.tracks.resolve()
    out_dir = args.out.resolve()
    if out_dir.exists():
        fail(f"Output already exists; refusing to overwrite: {out_dir}")

    rows = read_tracks(tracks_path)
    if not rows:
        fail("Track CSV contains no rows")

    track_results: list[dict[str, Any]] = []
    class_counts = Counter()
    support_counts: dict[str, Counter[str]] = defaultdict(Counter)
    pair_counts: dict[str, Counter[str]] = defaultdict(Counter)
    pair_observations: dict[str, Counter[str]] = defaultdict(Counter)
    frame_counts: dict[int, Counter[str]] = defaultdict(Counter)
    overlap_observations = Counter()

    for row in rows:
        result = analyse_track(row)
        track_results.append(result)
        cls = result["classification"]
        nviews = row["num_views"]
        class_counts[cls] += 1
        support_counts[nviews][cls] += 1
        frame_idx = int(row["adapter_frame_index"])
        frame_counts[frame_idx][cls] += 1

        for labels in result["observation_sets"]:
            if len(labels) == 1:
                overlap_observations["single_region"] += 1
            else:
                overlap_observations["overlapping_regions"] += 1

        observations = result["observations"]
        sets = result["observation_sets"]
        for i in range(len(observations)):
            for j in range(i + 1, len(observations)):
                ca = str(observations[i]["camera"])
                cb = str(observations[j]["camera"])
                pair = f"{ca}-{cb}"
                pair_class = "compatible" if (sets[i] & sets[j]) else "conflict"
                pair_counts[pair][pair_class] += 1
                pair_observations[pair]["pairs_total"] += 1
                for label in REGIONS:
                    if label in sets[i] and label in sets[j]:
                        pair_observations[pair][f"shared_{label}"] += 1

    out_dir.mkdir(parents=True, exist_ok=False)

    enriched_path = out_dir / "roi_semantic_consensus_tracks.csv"
    with enriched_path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(rows[0].keys()) + [
            "roi_semantic_consensus", "shared_roi_regions", "observation_region_sets",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row, result in zip(rows, track_results):
            enriched = dict(row)
            enriched["roi_semantic_consensus"] = result["classification"]
            enriched["shared_roi_regions"] = "+".join(result["shared_regions"])
            enriched["observation_region_sets"] = result["observation_sets_text"]
            writer.writerow(enriched)

    per_frame_path = out_dir / "roi_semantic_consensus_frame_summary.csv"
    frame_rows = []
    for frame_idx in sorted(frame_counts):
        c = frame_counts[frame_idx]
        frame_rows.append({
            "adapter_frame_index": frame_idx,
            "track_count": sum(c.values()),
            "strict_single_class_consensus": c["strict_single_class_consensus"],
            "shared_region_nonexclusive": c["shared_region_nonexclusive"],
            "cross_region_conflict": c["cross_region_conflict"],
        })
    with per_frame_path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(frame_rows[0].keys())
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(frame_rows)

    pair_report = {}
    for pair in sorted(pair_counts):
        c = pair_counts[pair]
        total = c["compatible"] + c["conflict"]
        pair_report[pair] = {
            "observation_pairs": int(total),
            "region_compatible_pairs": int(c["compatible"]),
            "cross_region_conflict_pairs": int(c["conflict"]),
            "compatibility_fraction": float(c["compatible"] / total) if total else None,
            "shared_region_memberships": {k: int(v) for k, v in pair_observations[pair].items() if k != "pairs_total"},
        }

    support_report = {}
    for nviews, c in sorted(support_counts.items(), key=lambda x: int(x[0])):
        total = sum(c.values())
        support_report[nviews] = {
            "track_count": int(total),
            "classification_counts": {k: int(c[k]) for k in (
                "strict_single_class_consensus", "shared_region_nonexclusive", "cross_region_conflict"
            )},
            "strict_consensus_fraction": float(c["strict_single_class_consensus"] / total) if total else None,
            "conflict_fraction": float(c["cross_region_conflict"] / total) if total else None,
        }

    report = {
        "status": "PASS",
        "scope": (
            "Cross-view consistency of per-camera projected left-hand, right-hand, and object ROI masks "
            "at SIFT observations; this is annotation-derived 2D mask agreement, not independent semantic ground truth."
        ),
        "input_tracks_csv": str(tracks_path),
        "track_count": int(len(rows)),
        "frame_count": int(len(frame_counts)),
        "classification_definitions": {
            "strict_single_class_consensus": "Every camera observation belongs to exactly one same ROI region.",
            "shared_region_nonexclusive": "All camera observations share at least one ROI region, but at least one observation is overlapping/ambiguous.",
            "cross_region_conflict": "No ROI region is shared by all observations in the track.",
        },
        "track_classification_counts": {k: int(class_counts[k]) for k in (
            "strict_single_class_consensus", "shared_region_nonexclusive", "cross_region_conflict"
        )},
        "track_classification_fractions": {
            k: float(class_counts[k] / len(rows)) for k in (
                "strict_single_class_consensus", "shared_region_nonexclusive", "cross_region_conflict"
            )
        },
        "by_view_support": support_report,
        "per_observation_mask_membership": {k: int(v) for k, v in overlap_observations.items()},
        "camera_pair_consistency": pair_report,
        "warnings": [
            "The builder selects keypoints from the union of projected hand and object masks; it does not apply semantic class gating during matching.",
            "Projected mask membership is derived from the existing hand skeleton and object mesh annotations; it is not an independent image-space segmentation label.",
            "A shared mask label means only that the observed keypoints lie in a common projected ROI region; it does not prove they are the same physical surface or semantic feature.",
        ],
        "outputs": {
            "track_csv": enriched_path.name,
            "frame_summary_csv": per_frame_path.name,
        },
    }
    report_path = out_dir / "roi_semantic_consensus_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== ROI SEMANTIC CONSENSUS AUDIT COMPLETE ===")
    print("Report:", report_path)
    print("Tracks:", enriched_path)
    print("Frames:", per_frame_path)
    print("Tracks:", len(rows))
    print("Classification:", report["track_classification_counts"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ROI SEMANTIC CONSENSUS AUDIT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
