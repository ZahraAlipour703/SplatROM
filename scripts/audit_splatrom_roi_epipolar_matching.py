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
SAMPSON_THRESHOLD_PX = 2.0
RANSAC_THRESHOLD_PX = 1.5
HAND_LINE_THICKNESS = 48
HAND_JOINT_RADIUS = 24
OBJECT_DILATION_PX = 12
ROI_NAMES = ("left_hand", "right_hand", "object", "interaction")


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
    rows = []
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
    result = {}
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
                     width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for tri in faces:
        if not bool(np.all(mesh_front[tri])):
            continue
        tri_uv = mesh_uv[tri]
        if not np.isfinite(tri_uv).all():
            continue
        if (tri_uv[:, 0].max() < -width or tri_uv[:, 0].min() > 2 * width or
                tri_uv[:, 1].max() < -height or tri_uv[:, 1].min() > 2 * height):
            continue
        polygon = np.rint(tri_uv).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillConvexPoly(mask, polygon, 255, lineType=cv2.LINE_8)
    if OBJECT_DILATION_PX > 0 and np.any(mask):
        k = OBJECT_DILATION_PX * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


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


def skew(t: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(t, dtype=np.float64).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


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


def sampson_matrix(F: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Pairwise Sampson distances: rows are p1, columns are p2."""
    if len(p1) == 0 or len(p2) == 0:
        return np.empty((len(p1), len(p2)), dtype=np.float64)
    x1 = np.column_stack([p1, np.ones(len(p1), dtype=np.float64)])
    x2 = np.column_stack([p2, np.ones(len(p2), dtype=np.float64)])
    Fx1 = (F @ x1.T).T
    Ftx2 = (F.T @ x2.T).T
    numerator = x1 @ F.T @ x2.T
    line2_norm = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2
    line1_norm = Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    denominator = line2_norm[:, None] + line1_norm[None, :]
    return np.sqrt((numerator ** 2) / np.maximum(denominator, 1e-12))

def sampson_paired(F: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Sampson distance for already paired correspondences (memory efficient)."""
    if len(p1) != len(p2):
        fail("Paired Sampson inputs must have the same number of points")
    if len(p1) == 0:
        return np.empty(0, dtype=np.float64)
    x1 = np.column_stack([p1, np.ones(len(p1), dtype=np.float64)])
    x2 = np.column_stack([p2, np.ones(len(p2), dtype=np.float64)])
    Fx1 = (F @ x1.T).T
    Ftx2 = (F.T @ x2.T).T
    numerator = np.sum(x2 * Fx1, axis=1) ** 2
    denominator = (Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 +
                   Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2)
    return np.sqrt(numerator / np.maximum(denominator, 1e-12))


def ratio_matches_with_geometry(desc1: np.ndarray, desc2: np.ndarray,
                                geom: np.ndarray) -> tuple[list[tuple[int, int, float, float]], list[tuple[int, int, float, float]]]:
    """Return one-way ratio matches and their mutual-nearest subset."""
    if len(desc1) == 0 or len(desc2) < 2:
        return [], []
    # ROI subsets are small (normally tens to low hundreds of descriptors).
    d1 = desc1.astype(np.float32, copy=False)
    d2 = desc2.astype(np.float32, copy=False)
    distances = np.linalg.norm(d1[:, None, :] - d2[None, :, :], axis=2)
    allowed = geom <= SAMPSON_THRESHOLD_PX
    matches: list[tuple[int, int, float, float]] = []
    best_src_for_dst: dict[int, tuple[float, int]] = {}
    for i in range(len(d1)):
        candidates = np.flatnonzero(allowed[i])
        if len(candidates) < 2:
            continue
        order = candidates[np.argsort(distances[i, candidates])[:2]]
        j0, j1 = int(order[0]), int(order[1])
        d0, d1v = float(distances[i, j0]), float(distances[i, j1])
        if d1v <= 1e-12 or d0 >= RATIO_TEST * d1v:
            continue
        matches.append((i, j0, d0, d0 / d1v))
        previous = best_src_for_dst.get(j0)
        if previous is None or d0 < previous[0]:
            best_src_for_dst[j0] = (d0, i)
    mutual = [m for m in matches if best_src_for_dst.get(m[1], (None, None))[1] == m[0]]
    return matches, mutual


def point_segment_distances(points: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """Minimum distance from each 3D point to the 21-joint skeleton edges."""
    if len(points) == 0:
        return np.empty(0, dtype=np.float64)
    best = np.full(len(points), np.inf, dtype=np.float64)
    for a, b in HAND_EDGES:
        start, end = joints[a], joints[b]
        direction = end - start
        denom = float(np.dot(direction, direction))
        if denom <= 1e-12:
            dist = np.linalg.norm(points - start[None, :], axis=1)
        else:
            u = np.clip(((points - start[None, :]) @ direction) / denom, 0.0, 1.0)
            closest = start[None, :] + u[:, None] * direction[None, :]
            dist = np.linalg.norm(points - closest, axis=1)
        best = np.minimum(best, dist)
    return best


def triangulate_matches(P1: np.ndarray, P2: np.ndarray, p1: np.ndarray, p2: np.ndarray,
                        cam1: dict[str, Any], cam2: dict[str, Any]) -> dict[str, Any]:
    if len(p1) == 0:
        return {"count": 0}
    Xh = cv2.triangulatePoints(P1, P2, p1.T.astype(np.float64), p2.T.astype(np.float64)).T
    valid_h = np.abs(Xh[:, 3]) > 1e-10
    X = np.full((len(Xh), 3), np.nan, dtype=np.float64)
    X[valid_h] = Xh[valid_h, :3] / Xh[valid_h, 3:4]
    T1 = np.asarray(cam1["T_camera_from_world"], dtype=np.float64)
    T2 = np.asarray(cam2["T_camera_from_world"], dtype=np.float64)
    c1 = X @ T1[:3, :3].T + T1[:3, 3]
    c2 = X @ T2[:3, :3].T + T2[:3, 3]
    valid = valid_h & np.isfinite(X).all(axis=1) & (c1[:, 2] > 0) & (c2[:, 2] > 0)
    if not np.any(valid):
        return {"count": int(len(p1)), "positive_depth_count": 0}
    Xv, a, b = X[valid], p1[valid], p2[valid]
    q1 = (P1 @ np.column_stack([Xv, np.ones(len(Xv))]).T).T
    q2 = (P2 @ np.column_stack([Xv, np.ones(len(Xv))]).T).T
    uv1 = q1[:, :2] / q1[:, 2:3]
    uv2 = q2[:, :2] / q2[:, 2:3]
    e1 = np.linalg.norm(uv1 - a, axis=1)
    e2 = np.linalg.norm(uv2 - b, axis=1)
    R1 = T1[:3, :3]
    R2 = T2[:3, :3]
    C1 = -R1.T @ T1[:3, 3]
    C2 = -R2.T @ T2[:3, 3]
    v1 = Xv - C1[None, :]
    v2 = Xv - C2[None, :]
    v1 /= np.maximum(np.linalg.norm(v1, axis=1, keepdims=True), 1e-12)
    v2 /= np.maximum(np.linalg.norm(v2, axis=1, keepdims=True), 1e-12)
    angles = np.degrees(np.arccos(np.clip(np.sum(v1 * v2, axis=1), -1.0, 1.0)))
    return {
        "count": int(len(p1)),
        "positive_depth_count": int(valid.sum()),
        "median_reprojection_px_cam1": float(np.median(e1)),
        "median_reprojection_px_cam2": float(np.median(e2)),
        "p90_max_reprojection_px": float(np.percentile(np.maximum(e1, e2), 90)),
        "median_parallax_deg": float(np.median(angles)),
        "p10_parallax_deg": float(np.percentile(angles, 10)),
        "points_world_mm": Xv.tolist(),
        "matched_uv_cam1": a.tolist(),
        "matched_uv_cam2": b.tolist(),
    }


def summarize_distances(values: np.ndarray) -> dict[str, Any]:
    if len(values) == 0:
        return {"count": 0}
    return {"count": int(len(values)), "median_mm": float(np.median(values)),
            "p90_mm": float(np.percentile(values, 90)), "max_mm": float(np.max(values)),
            "fraction_le_50mm": float(np.mean(values <= 50.0)),
            "fraction_le_100mm": float(np.mean(values <= 100.0))}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    default_scene = root.parent / "4C4D" / "data" / "SplatROM" / "ISH822_aria_inspecting_3ab0"
    default_package = root / "data" / "processed" / "splatrom_v1"
    parser = argparse.ArgumentParser(description="Decompose calibrated ROI matching and triangulate ROI-restricted SIFT correspondences.")
    parser.add_argument("--scene", type=Path, default=default_scene)
    parser.add_argument("--package", type=Path, default=default_package)
    parser.add_argument("--frames", type=str, default="25,222", help="Adapter frame indices")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-features", type=int, default=SIFT_FEATURES)
    args = parser.parse_args()
    frames = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    if not frames or len(set(frames)) != len(frames) or any(x < 0 or x >= 297 for x in frames):
        fail("--frames must contain unique adapter frame indices in [0,296]")

    scene, package = args.scene.resolve(), args.package.resolve()
    output = args.out.resolve() if args.out else root / "diagnostics" / "roi_epipolar_matching_v1"
    if output.exists():
        fail(f"Output already exists; refusing to overwrite: {output}")
    mapping = {}
    with (scene / "frame_mapping.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            idx = int(row["adapter_frame_index"])
            mapping[idx] = {"sample_id": row["sample_id"], "source_frame_index": int(row["source_frame_index"]),
                            "time_4c4d": float(row["time_4c4d"])}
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
    sift = cv2.SIFT_create(nfeatures=args.max_features)
    output.mkdir(parents=True, exist_ok=False)

    report: dict[str, Any] = {
        "status": "PASS",
        "scope": "ROI-restricted descriptor matching under known camera epipolar geometry; triangulation is diagnostic, not independent ground truth",
        "frames": [],
        "parameters": {"max_features": args.max_features, "ratio_test": RATIO_TEST,
                        "calibrated_sampson_threshold_px": SAMPSON_THRESHOLD_PX,
                        "ransac_threshold_px": RANSAC_THRESHOLD_PX,
                        "matching_policy": "ROI-only descriptors; candidate pairs gated by calibrated Sampson distance; ratio test and mutual-nearest subset reported separately"},
    }
    csv_rows = []

    for frame_idx in frames:
        if frame_idx not in mapping:
            fail(f"Missing adapter frame {frame_idx} in frame_mapping.csv")
        ref = mapping[frame_idx]
        sid = ref["sample_id"]
        if sid not in manifest or sid not in hands or sid not in objects:
            fail(f"Missing annotation/manifest records for {sid}")
        hand_row = hands[sid]
        obj_row = objects[sid]
        Robj = np.asarray(obj_row["rotation_object_to_world"], dtype=np.float64)
        tobj = np.asarray(obj_row["translation_world_mm"], dtype=np.float64).reshape(1, 3)
        object_world = vertices_local @ Robj.T + tobj
        camera_features: dict[str, dict[str, Any]] = {}
        frame_report: dict[str, Any] = {"adapter_frame_index": frame_idx, "source_frame_index": ref["source_frame_index"],
                                        "sample_id": sid, "per_camera": {}, "pairwise_roi_results": []}

        for view in VIEWS:
            cam_index = VIEWS.index(view)
            image_path = scene / "images" / f"{CAM_NAMES[cam_index]}_{frame_idx:04d}.png"
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                fail(f"Could not read image: {image_path}")
            h, w = image.shape[:2]
            cam = camera_map[view]
            if (w, h) != (int(cam["width"]), int(cam["height"])):
                fail(f"{view}: image size differs from camera metadata")
            left_world = np.asarray(hand_row["left"]["landmarks_world_mm"], dtype=np.float64)
            right_world = np.asarray(hand_row["right"]["landmarks_world_mm"], dtype=np.float64)
            left_uv, _, left_front = project(left_world, cam)
            right_uv, _, right_front = project(right_world, cam)
            mesh_uv, _, mesh_front = project(object_world, cam)
            masks = {
                "left_hand": make_hand_mask(left_uv, left_front, w, h),
                "right_hand": make_hand_mask(right_uv, right_front, w, h),
                "object": make_object_mask(mesh_uv, mesh_front, faces, w, h),
            }
            masks["interaction"] = cv2.bitwise_or(cv2.bitwise_or(masks["left_hand"], masks["right_hand"]), masks["object"])
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            if descriptors is None:
                keypoints, descriptors = [], np.empty((0, 128), dtype=np.float32)
            members = {name: mask_membership(mask, keypoints) for name, mask in masks.items()}
            points = np.asarray([kp.pt for kp in keypoints], dtype=np.float64).reshape(-1, 2)
            camera_features[view] = {"keypoints": keypoints, "descriptors": descriptors, "points": points, "members": members}
            frame_report["per_camera"][view] = {
                "sift_total": len(keypoints),
                "roi_keypoints": {name: int(flag.sum()) for name, flag in members.items()},
            }

        for i in range(len(VIEWS)):
            for j in range(i + 1, len(VIEWS)):
                view1, view2 = VIEWS[i], VIEWS[j]
                f1, f2 = camera_features[view1], camera_features[view2]
                cam1, cam2 = camera_map[view1], camera_map[view2]
                Fcal = relative_fundamental(cam1, cam2)
                P1 = np.asarray(cam1["K"], dtype=np.float64) @ np.asarray(cam1["T_camera_from_world"], dtype=np.float64)[:3, :]
                P2 = np.asarray(cam2["K"], dtype=np.float64) @ np.asarray(cam2["T_camera_from_world"], dtype=np.float64)[:3, :]

                # Global baseline: decompose the old global ratio/RANSAC/calibrated pipeline.
                global_row = {"pair": f"{view1}-{view2}"}
                if len(f1["descriptors"]) >= 2 and len(f2["descriptors"]) >= 2:
                    matcher = cv2.BFMatcher(cv2.NORM_L2)
                    knn = matcher.knnMatch(f1["descriptors"], f2["descriptors"], k=2)
                    good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < RATIO_TEST * n.distance]
                    if len(good) >= 8:
                        p1g = np.asarray([f1["keypoints"][m.queryIdx].pt for m in good], dtype=np.float64)
                        p2g = np.asarray([f2["keypoints"][m.trainIdx].pt for m in good], dtype=np.float64)
                        _, rm = cv2.findFundamentalMat(p1g, p2g, cv2.FM_RANSAC, RANSAC_THRESHOLD_PX, 0.999, 10000)
                        ransac_keep = np.zeros(len(good), dtype=bool) if rm is None else rm.reshape(-1).astype(bool)
                        # Per-pair Sampson distances, diagonal entries for corresponding global ratio matches.
                        g_sampson = sampson_paired(Fcal, p1g, p2g)
                        cal_keep = g_sampson <= SAMPSON_THRESHOLD_PX
                        roi_union1 = f1["members"]["interaction"][[m.queryIdx for m in good]]
                        roi_union2 = f2["members"]["interaction"][[m.trainIdx for m in good]]
                        both_roi = roi_union1 & roi_union2
                        global_row.update({"global_ratio_matches": len(good), "global_ransac_inliers": int(ransac_keep.sum()),
                                           "global_sampson_pass": int(cal_keep.sum()),
                                           "global_ransac_and_sampson": int((ransac_keep & cal_keep).sum()),
                                           "raw_ratio_both_interaction_roi": int(both_roi.sum()),
                                           "raw_roi_also_ransac": int((both_roi & ransac_keep).sum()),
                                           "raw_roi_also_sampson": int((both_roi & cal_keep).sum()),
                                           "raw_roi_both_filters": int((both_roi & ransac_keep & cal_keep).sum())})
                    else:
                        global_row.update({"global_ratio_matches": len(good)})
                else:
                    global_row.update({"global_ratio_matches": 0})

                for roi_name in ROI_NAMES:
                    ids1 = np.flatnonzero(f1["members"][roi_name])
                    ids2 = np.flatnonzero(f2["members"][roi_name])
                    p1 = f1["points"][ids1]
                    p2 = f2["points"][ids2]
                    d1 = f1["descriptors"][ids1]
                    d2 = f2["descriptors"][ids2]
                    G = sampson_matrix(Fcal, p1, p2)
                    ratio, mutual = ratio_matches_with_geometry(d1, d2, G)
                    chosen = mutual if len(mutual) >= 4 else ratio
                    q_local = np.asarray([m[0] for m in chosen], dtype=np.int64)
                    t_local = np.asarray([m[1] for m in chosen], dtype=np.int64)
                    matched_p1 = p1[q_local] if len(chosen) else np.empty((0, 2), dtype=np.float64)
                    matched_p2 = p2[t_local] if len(chosen) else np.empty((0, 2), dtype=np.float64)
                    tri = triangulate_matches(P1, P2, matched_p1, matched_p2, cam1, cam2)
                    if "points_world_mm" in tri:
                        X = np.asarray(tri.pop("points_world_mm"), dtype=np.float64)
                        tri.pop("matched_uv_cam1", None)
                        tri.pop("matched_uv_cam2", None)
                        if roi_name in ("left_hand", "right_hand"):
                            joints = np.asarray(hand_row[roi_name.split("_")[0]]["landmarks_world_mm"], dtype=np.float64)
                            tri["triangulated_to_hand_skeleton_segment_distance"] = summarize_distances(point_segment_distances(X, joints))
                        elif roi_name == "object":
                            dmin = np.empty(len(X), dtype=np.float64)
                            for k, point in enumerate(X):
                                dmin[k] = np.linalg.norm(object_world - point[None, :], axis=1).min()
                            tri["triangulated_to_object_nearest_vertex_distance"] = summarize_distances(dmin)
                    result = {
                        "pair": f"{view1}-{view2}", "roi": roi_name,
                        "roi_keypoints_cam1": int(len(ids1)), "roi_keypoints_cam2": int(len(ids2)),
                        "geometry_eligible_pairs_le_2px": int(np.count_nonzero(G <= SAMPSON_THRESHOLD_PX)),
                        "ratio_matches_after_epipolar_gate": int(len(ratio)),
                        "mutual_ratio_matches": int(len(mutual)),
                        "used_for_triangulation": "mutual" if len(mutual) >= 4 else "one_way_ratio",
                        "median_sampson_px_of_ratio_matches": float(np.median([G[m[0], m[1]] for m in ratio])) if ratio else None,
                        "triangulation": tri,
                    }
                    frame_report["pairwise_roi_results"].append({**global_row, **result})
                    csv_rows.append({"adapter_frame_index": frame_idx, "source_frame_index": ref["source_frame_index"],
                                     "pair": result["pair"], "roi": roi_name,
                                     "keypoints_cam1": len(ids1), "keypoints_cam2": len(ids2),
                                     "geometry_eligible_pairs": result["geometry_eligible_pairs_le_2px"],
                                     "ratio_matches": result["ratio_matches_after_epipolar_gate"],
                                     "mutual_ratio_matches": result["mutual_ratio_matches"],
                                     "global_ratio_matches": global_row.get("global_ratio_matches", 0),
                                     "global_ransac_inliers": global_row.get("global_ransac_inliers", ""),
                                     "raw_global_matches_both_interaction_roi": global_row.get("raw_ratio_both_interaction_roi", ""),
                                     "raw_roi_both_global_filters": global_row.get("raw_roi_both_filters", ""),
                                     "triangulated_positive_depth": tri.get("positive_depth_count", 0),
                                     "median_parallax_deg": tri.get("median_parallax_deg", ""),
                                     "p90_max_reprojection_px": tri.get("p90_max_reprojection_px", "")})
        report["frames"].append(frame_report)
        print(f"Audited adapter frame {frame_idx} / source {ref['source_frame_index']}")

    report_path = output / "roi_epipolar_matching_report.json"
    with report_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    csv_path = output / "roi_epipolar_matching_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["adapter_frame_index", "source_frame_index", "pair", "roi", "keypoints_cam1", "keypoints_cam2",
                  "geometry_eligible_pairs", "ratio_matches", "mutual_ratio_matches", "global_ratio_matches",
                  "global_ransac_inliers", "raw_global_matches_both_interaction_roi", "raw_roi_both_global_filters",
                  "triangulated_positive_depth", "median_parallax_deg", "p90_max_reprojection_px"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    print("\n=== ROI EPIPOLAR MATCHING AUDIT COMPLETE ===")
    print("Report:", report_path)
    print("Summary:", csv_path)
    print("Output:", output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        import sys
        print(f"ROI EPIPOLAR MATCHING AUDIT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
