from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

VIEWS = ("rig0", "rig1", "rig2", "rig3")
CAM_NAMES = tuple(f"cam{i:02d}" for i in range(4))
HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
SIFT_FEATURES = 6000
RATIO_TEST = 0.75
RANSAC_THRESHOLD_PX = 1.5
SAMPSON_THRESHOLD_PX = 2.0
HAND_LINE_THICKNESS = 48
HAND_JOINT_RADIUS = 24
OBJECT_DILATION_PX = 12


def fail(message: str) -> None:
    raise RuntimeError(message)


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        fail(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        fail(f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        fail(f"Required file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"Invalid JSON at {path}:{line_no}: {exc}")
            if not isinstance(row, dict):
                fail(f"Expected JSON object at {path}:{line_no}")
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
        fail("Unexpected camera transform or intrinsic-matrix shape")
    xyz = points @ Tcw[:3, :3].T + Tcw[:3, 3]
    z = xyz[:, 2]
    uvh = xyz @ K.T
    uv = uvh[:, :2] / np.maximum(uvh[:, 2:3], 1e-12)
    valid = np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 1e-6)
    return uv, z, valid


def make_hand_mask(joints_uv: np.ndarray, valid: np.ndarray, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for a, b in HAND_EDGES:
        if valid[a] and valid[b]:
            p0 = tuple(np.rint(joints_uv[a]).astype(int))
            p1 = tuple(np.rint(joints_uv[b]).astype(int))
            cv2.line(mask, p0, p1, 255, HAND_LINE_THICKNESS, cv2.LINE_AA)
    for index in np.flatnonzero(valid):
        point = tuple(np.rint(joints_uv[index]).astype(int))
        cv2.circle(mask, point, HAND_JOINT_RADIUS, 255, -1, cv2.LINE_AA)
    return mask


def make_object_mask(mesh_uv: np.ndarray, mesh_front: np.ndarray, faces: np.ndarray,
                     width: int, height: int) -> tuple[np.ndarray, int]:
    mask = np.zeros((height, width), dtype=np.uint8)
    drawn = 0
    for tri in faces:
        if not bool(np.all(mesh_front[tri])):
            continue
        tri_uv = mesh_uv[tri]
        if not np.isfinite(tri_uv).all():
            continue
        # All mesh vertices should project into the image for this scene; this guard
        # prevents pathological triangles from causing enormous raster operations.
        if (tri_uv[:, 0].max() < -width or tri_uv[:, 0].min() > 2 * width or
                tri_uv[:, 1].max() < -height or tri_uv[:, 1].min() > 2 * height):
            continue
        polygon = np.rint(tri_uv).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillConvexPoly(mask, polygon, 255, lineType=cv2.LINE_8)
        drawn += 1
    if OBJECT_DILATION_PX > 0 and np.any(mask):
        k = OBJECT_DILATION_PX * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel, iterations=1)
    return mask, drawn


def skew(t: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(t, dtype=np.float64).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def sampson_errors(F: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    x1 = np.column_stack([p1, np.ones(len(p1), dtype=np.float64)])
    x2 = np.column_stack([p2, np.ones(len(p2), dtype=np.float64)])
    Fx1 = (F @ x1.T).T
    Ftx2 = (F.T @ x2.T).T
    numerator = np.sum(x2 * Fx1, axis=1) ** 2
    denominator = (Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 +
                   Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2)
    return np.sqrt(numerator / np.maximum(denominator, 1e-12))


def relative_fundamental(cam1: dict[str, Any], cam2: dict[str, Any]) -> np.ndarray:
    T1 = np.asarray(cam1["T_camera_from_world"], dtype=np.float64)
    T2 = np.asarray(cam2["T_camera_from_world"], dtype=np.float64)
    K1 = np.asarray(cam1["K"], dtype=np.float64)
    K2 = np.asarray(cam2["K"], dtype=np.float64)
    R1, t1 = T1[:3, :3], T1[:3, 3]
    R2, t2 = T2[:3, :3], T2[:3, 3]
    R21 = R2 @ R1.T
    t21 = t2 - R21 @ t1
    E = skew(t21) @ R21
    return np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)


def mask_membership(mask: np.ndarray, keypoints: list[cv2.KeyPoint]) -> np.ndarray:
    if not keypoints:
        return np.zeros(0, dtype=bool)
    xy = np.rint(np.asarray([kp.pt for kp in keypoints], dtype=np.float64)).astype(int)
    h, w = mask.shape
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    result = np.zeros(len(keypoints), dtype=bool)
    ids = np.flatnonzero(inside)
    if len(ids):
        result[ids] = mask[xy[ids, 1], xy[ids, 0]] > 0
    return result


def overlay_preview(image_bgr: np.ndarray, left: np.ndarray, right: np.ndarray,
                    obj: np.ndarray, output: Path, title: str) -> None:
    image = image_bgr.copy()
    # BGR tint colours: left=blue, right=red, object=green.
    tint = np.zeros_like(image)
    tint[left > 0] = (255, 80, 30)
    tint[right > 0] = (30, 30, 255)
    tint[obj > 0] = (30, 220, 30)
    active = (left > 0) | (right > 0) | (obj > 0)
    image[active] = cv2.addWeighted(image, 0.55, tint, 0.45, 0)[active]
    cv2.putText(image, title, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(output), image)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    default_scene = root.parent / "4C4D" / "data" / "SplatROM" / "ISH822_aria_inspecting_3ab0"
    default_package = root / "data" / "processed" / "splatrom_v1"
    parser = argparse.ArgumentParser(
        description="Audit SIFT detectability and calibrated cross-view matches inside projected hand/object ROIs."
    )
    parser.add_argument("--scene", type=Path, default=default_scene)
    parser.add_argument("--package", type=Path, default=default_package)
    parser.add_argument("--frames", type=str, default="25,222", help="Adapter frame indices")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-features", type=int, default=SIFT_FEATURES)
    args = parser.parse_args()

    frames = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    if not frames or len(set(frames)) != len(frames) or any(i < 0 or i >= 297 for i in frames):
        fail("--frames must contain unique adapter frame indices in [0,296]")
    if args.max_features < 100:
        fail("--max-features must be at least 100")

    scene = args.scene.resolve()
    package = args.package.resolve()
    # Keep generated experiment artifacts inside the SplatROM Git repository by default.
    # This path is intentionally outside data/processed (which is gitignored).
    output = args.out.resolve() if args.out else root / "diagnostics" / "roi_feature_audit_v1"
    if output.exists():
        fail(f"Output already exists; refusing to overwrite: {output}")

    mapping: dict[int, dict[str, Any]] = {}
    mapping_path = scene / "frame_mapping.csv"
    with mapping_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            idx = int(row["adapter_frame_index"])
            val = {"sample_id": str(row["sample_id"]), "source_frame_index": int(row["source_frame_index"]),
                   "time_4c4d": float(row["time_4c4d"])}
            if idx in mapping and mapping[idx] != val:
                fail(f"Conflicting frame mapping for adapter frame {idx}")
            mapping[idx] = val
    for idx in frames:
        if idx not in mapping:
            fail(f"Missing adapter frame {idx} in frame_mapping.csv")

    manifest = index_by_sample(read_jsonl(package / "manifest.jsonl"), "manifest")
    hands = index_by_sample(read_jsonl(package / "annotations" / "hands.jsonl"), "hands")
    objects = index_by_sample(read_jsonl(package / "annotations" / "objects.jsonl"), "objects")
    camera_doc = read_json(package / "cameras" / "cameras.json")
    camera_map = camera_doc.get("cameras", {})
    if set(camera_map) != set(VIEWS):
        fail(f"Expected camera records for {VIEWS}")

    mesh_data = np.load(package / "geometry" / "object_mesh.npz")
    vertices_local = np.asarray(mesh_data["vertices_object_frame_mm"], dtype=np.float64)
    faces = np.asarray(mesh_data["faces"], dtype=np.int64)
    if vertices_local.ndim != 2 or vertices_local.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        fail("Invalid object mesh array shapes")

    sift = cv2.SIFT_create(nfeatures=args.max_features)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    output.mkdir(parents=True, exist_ok=False)
    previews_dir = output / "roi_previews"
    previews_dir.mkdir()

    report: dict[str, Any] = {
        "status": "PASS",
        "scope": "ROI feature detectability and pairwise calibrated matching; not a 3D reconstruction accuracy test",
        "adapter_frames": frames,
        "parameters": {
            "sift_features": args.max_features,
            "ratio_test": RATIO_TEST,
            "ransac_threshold_px": RANSAC_THRESHOLD_PX,
            "calibrated_sampson_threshold_px": SAMPSON_THRESHOLD_PX,
            "hand_line_thickness_px": HAND_LINE_THICKNESS,
            "hand_joint_radius_px": HAND_JOINT_RADIUS,
            "object_mask_dilation_px": OBJECT_DILATION_PX,
            "roi_definitions": "Projected 3D hand skeleton tubes and posed object mesh silhouette; ROI masks are diagnostic only.",
        },
        "frames": [],
    }
    csv_rows: list[dict[str, Any]] = []

    for frame_idx in frames:
        ref = mapping[frame_idx]
        sid = ref["sample_id"]
        if sid not in manifest or sid not in hands or sid not in objects:
            fail(f"Missing package records for {sid}")
        object_row = objects[sid]
        R = np.asarray(object_row["rotation_object_to_world"], dtype=np.float64)
        t = np.asarray(object_row["translation_world_mm"], dtype=np.float64).reshape(1, 3)
        object_world = vertices_local @ R.T + t
        frame_hand = hands[sid]
        view_data: dict[str, dict[str, Any]] = {}
        feature_data: dict[str, dict[str, Any]] = {}
        frame_result: dict[str, Any] = {
            "adapter_frame_index": frame_idx,
            "source_frame_index": ref["source_frame_index"],
            "sample_id": sid,
            "time_4c4d": ref["time_4c4d"],
            "per_camera": {},
            "pairwise_matches": [],
        }

        for view in VIEWS:
            image_path = scene / "images" / f"{CAM_NAMES[VIEWS.index(view)]}_{frame_idx:04d}.png"
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                fail(f"Could not read image: {image_path}")
            height, width = image.shape[:2]
            cam = camera_map[view]
            if (width, height) != (int(cam["width"]), int(cam["height"])):
                fail(f"{view}: image resolution does not match camera metadata")

            left_world = np.asarray(frame_hand["left"]["landmarks_world_mm"], dtype=np.float64)
            right_world = np.asarray(frame_hand["right"]["landmarks_world_mm"], dtype=np.float64)
            left_uv, _, left_front = project(left_world, cam)
            right_uv, _, right_front = project(right_world, cam)
            left_mask = make_hand_mask(left_uv, left_front, width, height)
            right_mask = make_hand_mask(right_uv, right_front, width, height)
            mesh_uv, _, mesh_front = project(object_world, cam)
            object_mask, triangles_drawn = make_object_mask(mesh_uv, mesh_front, faces, width, height)
            interaction_mask = cv2.bitwise_or(cv2.bitwise_or(left_mask, right_mask), object_mask)

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            if descriptors is None:
                keypoints = []
                descriptors = np.empty((0, 128), dtype=np.float32)
            member_left = mask_membership(left_mask, keypoints)
            member_right = mask_membership(right_mask, keypoints)
            member_object = mask_membership(object_mask, keypoints)
            member_roi = mask_membership(interaction_mask, keypoints)
            counts = {
                "sift_keypoints_total": len(keypoints),
                "sift_keypoints_in_left_hand_roi": int(member_left.sum()),
                "sift_keypoints_in_right_hand_roi": int(member_right.sum()),
                "sift_keypoints_in_object_roi": int(member_object.sum()),
                "sift_keypoints_in_any_interaction_roi": int(member_roi.sum()),
                "left_hand_roi_pixels": int(np.count_nonzero(left_mask)),
                "right_hand_roi_pixels": int(np.count_nonzero(right_mask)),
                "object_roi_pixels": int(np.count_nonzero(object_mask)),
                "object_triangles_projected": int(triangles_drawn),
            }
            view_data[view] = {"image": image, "masks": (left_mask, right_mask, object_mask, interaction_mask)}
            feature_data[view] = {
                "keypoints": keypoints,
                "descriptors": descriptors,
                "left": member_left,
                "right": member_right,
                "object": member_object,
                "roi": member_roi,
            }
            frame_result["per_camera"][view] = counts
            for metric, value in counts.items():
                csv_rows.append({"adapter_frame_index": frame_idx, "source_frame_index": ref["source_frame_index"],
                                 "view": view, "pair": "", "metric": metric, "value": value})
            preview_path = previews_dir / f"roi_{view}_{frame_idx:04d}.png"
            overlay_preview(image, left_mask, right_mask, object_mask, preview_path,
                            f"{view} | adapter {frame_idx} | blue=left red=right green=object")

        # Pairwise matching. The categories require both endpoints to lie in the
        # corresponding projected ROI; this is intentionally stricter than global matching.
        for i in range(len(VIEWS)):
            for j in range(i + 1, len(VIEWS)):
                view1, view2 = VIEWS[i], VIEWS[j]
                f1, f2 = feature_data[view1], feature_data[view2]
                d1, d2 = f1["descriptors"], f2["descriptors"]
                pair_result: dict[str, Any] = {"pair": f"{view1}-{view2}", "query_keypoints": len(f1["keypoints"]),
                                               "train_keypoints": len(f2["keypoints"]), "raw_ratio_matches": 0,
                                               "ransac_inliers": 0, "calibrated_matches": 0,
                                               "calibrated_matches_both_in_any_interaction_roi": 0,
                                               "calibrated_matches_both_in_left_hand_roi": 0,
                                               "calibrated_matches_both_in_right_hand_roi": 0,
                                               "calibrated_matches_both_in_object_roi": 0,
                                               "median_calibrated_sampson_px": None}
                if len(d1) >= 2 and len(d2) >= 2:
                    knn = matcher.knnMatch(d1, d2, k=2)
                    good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < RATIO_TEST * n.distance]
                    pair_result["raw_ratio_matches"] = int(len(good))
                    if len(good) >= 8:
                        p1 = np.asarray([f1["keypoints"][m.queryIdx].pt for m in good], dtype=np.float64)
                        p2 = np.asarray([f2["keypoints"][m.trainIdx].pt for m in good], dtype=np.float64)
                        F_est, ransac_mask = cv2.findFundamentalMat(
                            p1, p2, cv2.FM_RANSAC, RANSAC_THRESHOLD_PX, 0.999, 10000
                        )
                        F_cal = relative_fundamental(camera_map[view1], camera_map[view2])
                        sampson = sampson_errors(F_cal, p1, p2)
                        if ransac_mask is None:
                            ransac_keep = np.zeros(len(good), dtype=bool)
                        else:
                            ransac_keep = ransac_mask.reshape(-1).astype(bool)
                        calibrated_keep = ransac_keep & (sampson <= SAMPSON_THRESHOLD_PX)
                        accepted_ids = np.flatnonzero(calibrated_keep)
                        pair_result["ransac_inliers"] = int(ransac_keep.sum())
                        pair_result["calibrated_matches"] = int(calibrated_keep.sum())
                        if len(accepted_ids):
                            qids = np.asarray([good[k].queryIdx for k in accepted_ids], dtype=np.int64)
                            tids = np.asarray([good[k].trainIdx for k in accepted_ids], dtype=np.int64)
                            for key, label in (("left", "left_hand"), ("right", "right_hand"), ("object", "object"), ("roi", "any_interaction_roi")):
                                both = f1[key][qids] & f2[key][tids]
                                out_key = "calibrated_matches_both_in_" + label + "_roi"
                                if key == "roi":
                                    out_key = "calibrated_matches_both_in_any_interaction_roi"
                                pair_result[out_key] = int(both.sum())
                            pair_result["median_calibrated_sampson_px"] = float(np.median(sampson[calibrated_keep]))
                frame_result["pairwise_matches"].append(pair_result)
                for metric, value in pair_result.items():
                    if metric == "pair":
                        continue
                    csv_rows.append({"adapter_frame_index": frame_idx, "source_frame_index": ref["source_frame_index"],
                                     "view": "", "pair": pair_result["pair"], "metric": metric,
                                     "value": "" if value is None else value})

        frame_result["preview_files"] = [f"roi_previews/roi_{v}_{frame_idx:04d}.png" for v in VIEWS]
        report["frames"].append(frame_result)
        print(f"Audited adapter frame {frame_idx} / source {ref['source_frame_index']}")

    report_path = output / "roi_feature_match_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_path = output / "roi_feature_match_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["adapter_frame_index", "source_frame_index", "view", "pair", "metric", "value"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print("\n=== ROI FEATURE MATCH AUDIT COMPLETE ===")
    print("Report:", report_path)
    print("CSV:", csv_path)
    print("ROI previews:", previews_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        import sys
        print(f"ROI FEATURE MATCH AUDIT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
