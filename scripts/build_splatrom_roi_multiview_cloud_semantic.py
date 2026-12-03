from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SUBJECT = "ISH822"
SCENE_NAME = "aria_inspecting_3ab0"
VIEWS = ("rig0", "rig1", "rig2", "rig3")
CAM_NAMES = ("cam00", "cam01", "cam02", "cam03")
N_FRAMES = 297
ROI_NAME = "interaction"
REGION_BITS = (("left_hand", 1), ("right_hand", 2), ("object", 4))
HAND_LINE_THICKNESS = 48
HAND_JOINT_RADIUS = 24
OBJECT_DILATION_PX = 12
RATIO_TEST = 0.75
SAMPSON_THRESHOLD_PX = 2.0
MAX_REPROJECTION_PX = 4.0
MEDIAN_REPROJECTION_PX = 2.0
MIN_PARALLAX_DEG = 1.0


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
        fail(f"Required JSONL file not found: {path}")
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
                fail(f"Expected object at {path}:{line_no}")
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


def project(points_world_mm: np.ndarray, camera: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points_world_mm, dtype=np.float64).reshape(-1, 3)
    Tcw = np.asarray(camera["T_camera_from_world"], dtype=np.float64)
    K = np.asarray(camera["K"], dtype=np.float64)
    if Tcw.shape != (4, 4) or K.shape != (3, 3):
        fail("Unexpected camera transform or intrinsic matrix shape")
    xyz = points @ Tcw[:3, :3].T + Tcw[:3, 3]
    z = xyz[:, 2]
    uvh = xyz @ K.T
    uv = uvh[:, :2] / np.maximum(uvh[:, 2:3], 1e-12)
    valid = np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 1e-6)
    return uv, z, valid


def make_hand_mask(joints_uv: np.ndarray, valid: np.ndarray, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
        (15, 16), (0, 17), (17, 18), (18, 19), (19, 20),
    )
    for a, b in edges:
        if valid[a] and valid[b]:
            p0 = tuple(np.rint(joints_uv[a]).astype(int))
            p1 = tuple(np.rint(joints_uv[b]).astype(int))
            cv2.line(mask, p0, p1, 255, HAND_LINE_THICKNESS, cv2.LINE_AA)
    for idx in np.flatnonzero(valid):
        p = tuple(np.rint(joints_uv[idx]).astype(int))
        cv2.circle(mask, p, HAND_JOINT_RADIUS, 255, -1, cv2.LINE_AA)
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


def skew(t: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(t, dtype=np.float64).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def fundamental_from_cameras(cam1: dict[str, Any], cam2: dict[str, Any]) -> np.ndarray:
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
    if len(p1) == 0 or len(p2) == 0:
        return np.empty((len(p1), len(p2)), dtype=np.float64)
    x1 = np.column_stack([p1, np.ones(len(p1), dtype=np.float64)])
    x2 = np.column_stack([p2, np.ones(len(p2), dtype=np.float64)])
    Fx1 = (F @ x1.T).T
    Ftx2 = (F.T @ x2.T).T
    numerator = x1 @ F.T @ x2.T
    l2 = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2
    l1 = Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return np.sqrt((numerator ** 2) / np.maximum(l2[:, None] + l1[None, :], 1e-12))


def mutual_ratio_matches(desc1: np.ndarray, desc2: np.ndarray, geometry: np.ndarray) -> tuple[list[tuple[int, int]], int]:
    """Strict bidirectional ratio matches among epipolar-eligible descriptor pairs."""
    if len(desc1) < 2 or len(desc2) < 2:
        return [], 0
    d1 = desc1.astype(np.float32, copy=False)
    d2 = desc2.astype(np.float32, copy=False)
    distances = np.linalg.norm(d1[:, None, :] - d2[None, :, :], axis=2)
    allowed = geometry <= SAMPSON_THRESHOLD_PX

    forward: dict[int, int] = {}
    forward_ratio_count = 0
    for i in range(len(d1)):
        candidates = np.flatnonzero(allowed[i])
        if len(candidates) < 2:
            continue
        order = candidates[np.argsort(distances[i, candidates])[:2]]
        j0, j1 = int(order[0]), int(order[1])
        best, second = float(distances[i, j0]), float(distances[i, j1])
        if second > 1e-12 and best < RATIO_TEST * second:
            forward[i] = j0
            forward_ratio_count += 1

    reverse: dict[int, int] = {}
    for j in range(len(d2)):
        candidates = np.flatnonzero(allowed[:, j])
        if len(candidates) < 2:
            continue
        order = candidates[np.argsort(distances[candidates, j])[:2]]
        i0, i1 = int(order[0]), int(order[1])
        best, second = float(distances[i0, j]), float(distances[i1, j])
        if second > 1e-12 and best < RATIO_TEST * second:
            reverse[j] = i0

    mutual = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
    return mutual, forward_ratio_count


class DisjointSet:
    def __init__(self) -> None:
        self.parent: dict[tuple[int, int], tuple[int, int]] = {}
        self.rank: dict[tuple[int, int], int] = {}

    def find(self, x: tuple[int, int]) -> tuple[int, int]:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: tuple[int, int], b: tuple[int, int]) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def groups(self) -> list[list[tuple[int, int]]]:
        out: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for node in self.parent:
            out[self.find(node)].append(node)
        return list(out.values())


def triangulate_track(observations: list[tuple[int, int, np.ndarray]],
                      cameras: list[dict[str, Any]]) -> dict[str, Any] | None:
    """DLT triangulation with all observations; returns None on invalid geometry."""
    if len(observations) < 2:
        return None
    rows = []
    for cam_idx, _kp_idx, xy in observations:
        P = cameras[cam_idx]["P"]
        x, y = float(xy[0]), float(xy[1])
        rows.append(x * P[2] - P[0])
        rows.append(y * P[2] - P[1])
    A = np.asarray(rows, dtype=np.float64)
    try:
        _u, _s, vt = np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    Xh = vt[-1]
    if abs(float(Xh[3])) < 1e-12:
        return None
    X = Xh[:3] / Xh[3]
    if not np.isfinite(X).all():
        return None

    reproj: list[float] = []
    rays: list[np.ndarray] = []
    for cam_idx, _kp_idx, xy in observations:
        cam = cameras[cam_idx]
        Tcw = cam["Tcw"]
        xyz_cam = Tcw[:3, :3] @ X + Tcw[:3, 3]
        if not np.isfinite(xyz_cam).all() or xyz_cam[2] <= 0:
            return {"positive_depth": False, "xyz_mm": X, "reprojection_px": [], "parallax_deg": 0.0}
        q = cam["P"] @ np.append(X, 1.0)
        if q[2] <= 1e-12:
            return {"positive_depth": False, "xyz_mm": X, "reprojection_px": [], "parallax_deg": 0.0}
        uv = q[:2] / q[2]
        reproj.append(float(np.linalg.norm(uv - xy)))
        ray = X - cam["C"]
        ray_norm = float(np.linalg.norm(ray))
        if ray_norm <= 1e-12:
            return None
        rays.append(ray / ray_norm)

    angles: list[float] = []
    for i in range(len(rays)):
        for k in range(i + 1, len(rays)):
            angles.append(float(np.degrees(np.arccos(np.clip(np.dot(rays[i], rays[k]), -1.0, 1.0)))))
    return {
        "positive_depth": True,
        "xyz_mm": X,
        "reprojection_px": reproj,
        "median_reprojection_px": float(np.median(reproj)),
        "max_reprojection_px": float(np.max(reproj)),
        "parallax_deg": float(max(angles) if angles else 0.0),
    }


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
            d = float(np.linalg.norm(point - start))
        else:
            u = float(np.clip(np.dot(point - start, direction) / denom, 0.0, 1.0))
            closest = start + u * direction
            d = float(np.linalg.norm(point - closest))
        best = min(best, d)
    return best


def sample_rgb(image: np.ndarray, xy: np.ndarray, radius: int = 1) -> np.ndarray:
    x, y = np.rint(xy).astype(int)
    h, w = image.shape[:2]
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    patch = image[y0:y1, x0:x1]
    if patch.size == 0:
        return np.array([128, 128, 128], dtype=np.uint8)
    return np.clip(np.rint(patch.reshape(-1, 3).mean(axis=0)[::-1]), 0, 255).astype(np.uint8)


def write_ascii_ply(path: Path, points_m: np.ndarray, colors: np.ndarray, times: np.ndarray) -> None:
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write(f"element vertex {len(points_m)}\n")
        stream.write("property float x\nproperty float y\nproperty float z\n")
        stream.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        stream.write("property float time\nend_header\n")
        for xyz, rgb, t in zip(points_m, colors, times):
            stream.write(f"{xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f} {int(rgb[0])} {int(rgb[1])} {int(rgb[2])} {float(t):.8f}\n")


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    default_scene = root.parent / "4C4D" / "data" / "SplatROM" / f"{SUBJECT}_{SCENE_NAME}"
    default_package = root / "data" / "processed" / "splatrom_v1"
    parser = argparse.ArgumentParser(description="Build a conservative ROI-guided multi-view SIFT cloud across the 297-frame SplatROM sequence.")
    parser.add_argument("--scene", type=Path, default=default_scene)
    parser.add_argument("--package", type=Path, default=default_package)
    parser.add_argument("--frames", type=str, default="all", help="'all' or comma-separated adapter frame indices")
    parser.add_argument("--max-features", type=int, default=6000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.max_features < 100:
        fail("--max-features must be at least 100")
    frame_indices = list(range(N_FRAMES)) if args.frames.strip().lower() == "all" else [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    if not frame_indices or len(set(frame_indices)) != len(frame_indices) or any(x < 0 or x >= N_FRAMES for x in frame_indices):
        fail("--frames must be 'all' or unique adapter frame indices in [0,296]")

    scene, package = args.scene.resolve(), args.package.resolve()
    output = args.out.resolve() if args.out else root / "diagnostics" / "roi_multiview_cloud_v1"
    if output.exists():
        fail(f"Output already exists; refusing to overwrite: {output}")
    if not (scene / "frame_mapping.csv").is_file():
        fail(f"Missing frame mapping: {scene / 'frame_mapping.csv'}")

    mapping: dict[int, dict[str, Any]] = {}
    with (scene / "frame_mapping.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            idx = int(row["adapter_frame_index"])
            mapping[idx] = {"sample_id": str(row["sample_id"]), "source_frame_index": int(row["source_frame_index"]),
                            "time_4c4d": float(row["time_4c4d"])}
    for idx in frame_indices:
        if idx not in mapping:
            fail(f"Missing adapter frame {idx} in frame_mapping.csv")

    manifest = index_by_sample(read_jsonl(package / "manifest.jsonl"), "manifest")
    hands = index_by_sample(read_jsonl(package / "annotations" / "hands.jsonl"), "hands")
    objects = index_by_sample(read_jsonl(package / "annotations" / "objects.jsonl"), "objects")
    camera_doc = read_json(package / "cameras" / "cameras.json")
    camera_map = camera_doc.get("cameras", {})
    if set(camera_map) != set(VIEWS):
        fail(f"Expected cameras {VIEWS}, got {tuple(camera_map)}")

    mesh_data = np.load(package / "geometry" / "object_mesh.npz")
    vertices_local = np.asarray(mesh_data["vertices_object_frame_mm"], dtype=np.float64)
    faces = np.asarray(mesh_data["faces"], dtype=np.int64)
    if vertices_local.ndim != 2 or vertices_local.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        fail("Invalid mesh array shapes")

    cameras: list[dict[str, Any]] = []
    for view in VIEWS:
        cam = camera_map[view]
        K = np.asarray(cam["K"], dtype=np.float64)
        Tcw = np.asarray(cam["T_camera_from_world"], dtype=np.float64)
        if K.shape != (3, 3) or Tcw.shape != (4, 4):
            fail(f"{view}: invalid K or T_camera_from_world shape")
        R, t = Tcw[:3, :3], Tcw[:3, 3]
        C = -R.T @ t
        P = K @ Tcw[:3, :]
        cameras.append({"K": K, "Tcw": Tcw, "C": C, "P": P,
                        "width": int(cam["width"]), "height": int(cam["height"])})

    output.mkdir(parents=True, exist_ok=False)
    sift = cv2.SIFT_create(nfeatures=args.max_features)
    matcher_results: list[dict[str, Any]] = []
    track_rows: list[dict[str, Any]] = []
    frame_reports: list[dict[str, Any]] = []
    all_2plus: list[tuple[np.ndarray, np.ndarray, float]] = []
    all_3plus: list[tuple[np.ndarray, np.ndarray, float]] = []

    for frame_pos, frame_idx in enumerate(frame_indices, 1):
        ref = mapping[frame_idx]
        sid = ref["sample_id"]
        if sid not in manifest or sid not in hands or sid not in objects:
            fail(f"Missing package annotations/manifest for {sid}")
        hand_row = hands[sid]
        obj_row = objects[sid]
        Robj = np.asarray(obj_row["rotation_object_to_world"], dtype=np.float64)
        tobj = np.asarray(obj_row["translation_world_mm"], dtype=np.float64).reshape(1, 3)
        object_world = vertices_local @ Robj.T + tobj
        left_world = np.asarray(hand_row["left"]["landmarks_world_mm"], dtype=np.float64)
        right_world = np.asarray(hand_row["right"]["landmarks_world_mm"], dtype=np.float64)

        feature_data: list[dict[str, Any]] = []
        for ci, view in enumerate(VIEWS):
            image_path = scene / "images" / f"{CAM_NAMES[ci]}_{frame_idx:04d}.png"
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                fail(f"Could not read {image_path}")
            h, w = image.shape[:2]
            cam = cameras[ci]
            if (w, h) != (cam["width"], cam["height"]):
                fail(f"{view}: image resolution differs from calibration")

            l_uv, _, l_front = project(left_world, camera_map[view])
            r_uv, _, r_front = project(right_world, camera_map[view])
            o_uv, _, o_front = project(object_world, camera_map[view])
            left_mask = make_hand_mask(l_uv, l_front, w, h)
            right_mask = make_hand_mask(r_uv, r_front, w, h)
            object_mask = make_object_mask(o_uv, o_front, faces, w, h)
            interaction_mask = cv2.bitwise_or(cv2.bitwise_or(left_mask, right_mask), object_mask)

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            if descriptors is None:
                keypoints = []
                descriptors = np.empty((0, 128), dtype=np.float32)
            points_2d = np.asarray([kp.pt for kp in keypoints], dtype=np.float64).reshape(-1, 2)
            xy_int = np.rint(points_2d).astype(int) if len(points_2d) else np.empty((0, 2), dtype=int)
            members = np.zeros(len(keypoints), dtype=bool)
            region_codes = np.zeros(len(keypoints), dtype=np.uint8)
            if len(keypoints):
                inside = (xy_int[:, 0] >= 0) & (xy_int[:, 0] < w) & (xy_int[:, 1] >= 0) & (xy_int[:, 1] < h)
                valid_ids = np.flatnonzero(inside)
                yy, xx = xy_int[valid_ids, 1], xy_int[valid_ids, 0]
                members[valid_ids] = interaction_mask[yy, xx] > 0
                for region_name, bit in REGION_BITS:
                    region_mask = {"left_hand": left_mask, "right_hand": right_mask, "object": object_mask}[region_name]
                    region_codes[valid_ids] |= (region_mask[yy, xx] > 0).astype(np.uint8) * bit
            feature_data.append({"image": image, "keypoints": keypoints, "descriptors": descriptors,
                                 "points": points_2d, "roi_ids": np.flatnonzero(members),
                                 "roi_descriptors": descriptors[members] if len(descriptors) else descriptors,
                                 "region_codes": region_codes})

        dsu = DisjointSet()
        pair_reports = []
        edge_count = 0
        for i in range(len(VIEWS)):
            for j in range(i + 1, len(VIEWS)):
                f1, f2 = feature_data[i], feature_data[j]
                ids1, ids2 = f1["roi_ids"], f2["roi_ids"]
                p1, p2 = f1["points"][ids1], f2["points"][ids2]
                d1, d2 = f1["roi_descriptors"], f2["roi_descriptors"]
                F = fundamental_from_cameras(camera_map[VIEWS[i]], camera_map[VIEWS[j]])
                G = sampson_matrix(F, p1, p2)
                eligible = int(np.count_nonzero(G <= SAMPSON_THRESHOLD_PX))
                mutual, forward_ratio_count = mutual_ratio_matches(d1, d2, G)
                for local_i, local_j in mutual:
                    node_a = (i, int(ids1[local_i]))
                    node_b = (j, int(ids2[local_j]))
                    dsu.union(node_a, node_b)
                    edge_count += 1
                pair_reports.append({"pair": f"{VIEWS[i]}-{VIEWS[j]}", "roi_keypoints_cam1": int(len(ids1)),
                                     "roi_keypoints_cam2": int(len(ids2)), "geometry_eligible_pairs_le_2px": eligible,
                                     "forward_ratio_matches": forward_ratio_count, "mutual_ratio_matches": len(mutual)})

        track_groups = dsu.groups()
        count_by_views = Counter()
        accepted = []
        rejected = Counter()
        for group in track_groups:
            by_camera: dict[int, int] = {}
            for ci, kp_idx in group:
                if ci in by_camera:
                    by_camera[ci] += 1
                else:
                    by_camera[ci] = 1
            if any(v != 1 for v in by_camera.values()):
                rejected["multiple_keypoints_from_same_camera"] += 1
                continue
            view_count = len(group)
            count_by_views[view_count] += 1
            observations = []
            for ci, kp_idx in sorted(group):
                observations.append((ci, kp_idx, feature_data[ci]["points"][kp_idx]))
            tri = triangulate_track(observations, cameras)
            if tri is None:
                rejected["triangulation_failed"] += 1
                continue
            if not tri["positive_depth"]:
                rejected["nonpositive_depth"] += 1
                continue
            if tri["max_reprojection_px"] > MAX_REPROJECTION_PX:
                rejected["max_reprojection_gt_4px"] += 1
                continue
            if tri["median_reprojection_px"] > MEDIAN_REPROJECTION_PX:
                rejected["median_reprojection_gt_2px"] += 1
                continue
            if tri["parallax_deg"] < MIN_PARALLAX_DEG:
                rejected["parallax_lt_1deg"] += 1
                continue

            X = np.asarray(tri["xyz_mm"], dtype=np.float64)
            dl = point_segment_distance(X, left_world)
            dr = point_segment_distance(X, right_world)
            do = float(np.min(np.linalg.norm(object_world - X[None, :], axis=1)))
            distances = {"left_hand": dl, "right_hand": dr, "object_vertex": do}
            nearest_label = min(distances, key=distances.get)
            colors = [sample_rgb(feature_data[ci]["image"], xy) for ci, _kp, xy in observations]
            rgb = np.clip(np.rint(np.mean(colors, axis=0)), 0, 255).astype(np.uint8)
            t = float(ref["time_4c4d"])
            accepted.append((X, rgb, t, view_count, tri, distances, observations, nearest_label))

        accepted_2plus = [x for x in accepted if x[3] >= 2]
        accepted_3plus = [x for x in accepted if x[3] >= 3]
        all_2plus.extend([(x[0] * 1e-3, x[1], x[2]) for x in accepted_2plus])
        all_3plus.extend([(x[0] * 1e-3, x[1], x[2]) for x in accepted_3plus])

        for point_id, (X, rgb, t, view_count, tri, distances, observations, nearest_label) in enumerate(accepted):
            track_rows.append({
                "adapter_frame_index": frame_idx, "source_frame_index": ref["source_frame_index"],
                "sample_id": sid, "time_4c4d": t, "frame_track_index": point_id,
                "num_views": view_count, "camera_names": ";".join(VIEWS[ci] for ci, _kp, _xy in observations),
                "x_mm": float(X[0]), "y_mm": float(X[1]), "z_mm": float(X[2]),
                "red": int(rgb[0]), "green": int(rgb[1]), "blue": int(rgb[2]),
                "median_reprojection_px": tri["median_reprojection_px"],
                "max_reprojection_px": tri["max_reprojection_px"], "max_parallax_deg": tri["parallax_deg"],
                "distance_left_hand_skeleton_mm": distances["left_hand"],
                "distance_right_hand_skeleton_mm": distances["right_hand"],
                "distance_object_nearest_vertex_mm": distances["object_vertex"],
                "nearest_annotation_region": nearest_label,
                "observation_regions_json": json.dumps([
                    {
                        "camera": VIEWS[ci],
                        "keypoint_index": int(kp_idx),
                        "u_px": float(xy[0]),
                        "v_px": float(xy[1]),
                        "roi_regions": [name for name, bit in REGION_BITS
                                        if int(feature_data[ci]["region_codes"][kp_idx]) & bit],
                    }
                    for ci, kp_idx, xy in observations
                ], separators=(",", ":")),
            })

        frame_reports.append({
            "adapter_frame_index": frame_idx, "source_frame_index": ref["source_frame_index"],
            "sample_id": sid, "time_4c4d": ref["time_4c4d"],
            "sift_keypoints_total_per_camera": {VIEWS[i]: len(feature_data[i]["keypoints"]) for i in range(4)},
            "roi_keypoints_per_camera": {VIEWS[i]: len(feature_data[i]["roi_ids"]) for i in range(4)},
            "pairwise_matching": pair_reports,
            "pairwise_mutual_edges": edge_count,
            "graph_tracks_before_validation": len(track_groups),
            "track_support_distribution": {str(k): int(v) for k, v in sorted(count_by_views.items())},
            "accepted_tracks_after_depth_reprojection_parallax": len(accepted),
            "accepted_2plus": len(accepted_2plus), "accepted_3plus": len(accepted_3plus),
            "rejected_track_counts": dict(rejected),
        })
        print(f"[{frame_pos}/{len(frame_indices)}] adapter={frame_idx:03d} source={ref['source_frame_index']} "
              f"ROI={sum(len(x['roi_ids']) for x in feature_data)} tracks={len(track_groups)} "
              f"accepted2+={len(accepted_2plus)} accepted3+={len(accepted_3plus)}")

    points_csv = output / "roi_multiview_tracks.csv"
    if track_rows:
        fields = list(track_rows[0].keys())
        with points_csv.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(track_rows)
    else:
        points_csv.write_text("", encoding="utf-8")

    summary_csv = output / "roi_multiview_frame_summary.csv"
    with summary_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["adapter_frame_index", "source_frame_index", "roi_keypoints_total", "pairwise_mutual_edges",
                  "graph_tracks", "tracks_2view", "tracks_3view", "tracks_4view", "accepted_tracks",
                  "accepted_2plus", "accepted_3plus"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for fr in frame_reports:
            dist = fr["track_support_distribution"]
            writer.writerow({"adapter_frame_index": fr["adapter_frame_index"], "source_frame_index": fr["source_frame_index"],
                             "roi_keypoints_total": sum(fr["roi_keypoints_per_camera"].values()),
                             "pairwise_mutual_edges": fr["pairwise_mutual_edges"], "graph_tracks": fr["graph_tracks_before_validation"],
                             "tracks_2view": dist.get("2", 0), "tracks_3view": dist.get("3", 0), "tracks_4view": dist.get("4", 0),
                             "accepted_tracks": fr["accepted_tracks_after_depth_reprojection_parallax"],
                             "accepted_2plus": fr["accepted_2plus"], "accepted_3plus": fr["accepted_3plus"]})

    if all_2plus:
        p2 = np.asarray([x[0] for x in all_2plus], dtype=np.float64)
        c2 = np.asarray([x[1] for x in all_2plus], dtype=np.uint8)
        t2 = np.asarray([x[2] for x in all_2plus], dtype=np.float64)
    else:
        p2, c2, t2 = np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8), np.empty(0)
    if all_3plus:
        p3 = np.asarray([x[0] for x in all_3plus], dtype=np.float64)
        c3 = np.asarray([x[1] for x in all_3plus], dtype=np.uint8)
        t3 = np.asarray([x[2] for x in all_3plus], dtype=np.float64)
    else:
        p3, c3, t3 = np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8), np.empty(0)
    write_ascii_ply(output / "roi_multiview_cloud_2plus.ply", p2, c2, t2)
    write_ascii_ply(output / "roi_multiview_cloud_3plus.ply", p3, c3, t3)

    report = {
        "status": "PASS" if len(track_rows) > 0 else "NO_ACCEPTED_TRACKS",
        "scope": "ROI-guided multi-view SIFT tracks with per-observation projected ROI-region membership; region membership is annotation-derived and not independent ground truth",
        "scene": f"{SUBJECT}/{SCENE_NAME}", "frames_requested": frame_indices,
        "frame_count": len(frame_indices), "camera_order": list(VIEWS),
        "parameters": {"sift_features": args.max_features, "roi": ROI_NAME,
                       "hand_line_thickness_px": HAND_LINE_THICKNESS, "hand_joint_radius_px": HAND_JOINT_RADIUS,
                       "object_mask_dilation_px": OBJECT_DILATION_PX, "ratio_test": RATIO_TEST,
                       "calibrated_sampson_threshold_px": SAMPSON_THRESHOLD_PX,
                       "matching": "strict mutual ratio matches only, after calibrated epipolar gating",
                        "semantic_export": "per-camera keypoint coordinates and left_hand/right_hand/object projected-mask membership; no semantic gate is applied to matching",
                       "triangulation": "multi-view DLT; positive depth in all cameras; median reprojection <=2px; max <=4px; max parallax >=1deg"},
        "totals": {"accepted_tracks_2plus": len(all_2plus), "accepted_tracks_3plus": len(all_3plus),
                   "accepted_3plus_fraction_of_2plus": float(len(all_3plus) / len(all_2plus)) if all_2plus else None},
        "outputs": {"cloud_2plus_ply": "roi_multiview_cloud_2plus.ply", "cloud_3plus_ply": "roi_multiview_cloud_3plus.ply",
                    "track_csv": "roi_multiview_tracks.csv", "frame_summary_csv": "roi_multiview_frame_summary.csv"},
        "frame_reports": frame_reports,
        "limitations": [
            "ROI masks are generated from the available hand/object annotations, so this is an annotation-guided diagnostic upper-bound experiment, not an annotation-free inference method.",
            "Tracks are deduplicated within each frame by camera-keypoint graph connectivity; tracks with multiple keypoints from one camera are rejected.",
            "2+ and 3+ PLY files are separate; use 3+ as the conservative multi-view candidate cloud for quality assessment.",
            "Per-point hand/object distances are nearest skeleton-segment and nearest mesh-vertex distances, not exact surface distances.",
            "No Gaussian optimization, CUDA rasterization, or 4C4D training is performed.",
        ],
    }
    with (output / "roi_multiview_cloud_report.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")

    print("\n=== ROI MULTIVIEW CLOUD COMPLETE ===")
    print("Report:", output / "roi_multiview_cloud_report.json")
    print("Frame summary:", summary_csv)
    print("Track CSV:", points_csv)
    print("2+ cloud points:", len(all_2plus))
    print("3+ cloud points:", len(all_3plus))
    print("Output:", output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        import sys
        print(f"ROI MULTIVIEW CLOUD FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
