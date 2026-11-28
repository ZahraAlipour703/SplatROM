from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

DEFAULT_SCENE = Path(
    r"D:\zra\PROJECTS\Github\4C4D\data\SplatROM\ISH822_aria_inspecting_3ab0"
)
DEFAULT_TIMESTAMPS = [0, 74, 148, 222, 296]

SIFT_FEATURES = 6000
RATIO_TEST = 0.75
RANSAC_THRESHOLD_PX = 1.5
CALIBRATED_SAMPSON_THRESHOLD_PX = 2.0
MAX_REPROJECTION_PX = 4.0
MEDIAN_REPROJECTION_PX = 2.0
MIN_PARALLAX_DEG = 1.0
CAMERA_NAMES = ["cam00", "cam01", "cam02", "cam03"]


class DisjointSet:
    def __init__(self) -> None:
        self.parent: Dict[Tuple[int, int], Tuple[int, int]] = {}

    def find(self, item: Tuple[int, int]) -> Tuple[int, int]:
        if item not in self.parent:
            self.parent[item] = item
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, a: Tuple[int, int], b: Tuple[int, int]) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self) -> List[List[Tuple[int, int]]]:
        grouped: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for item in self.parent:
            grouped.setdefault(self.find(item), []).append(item)
        return list(grouped.values())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a time-stamped sparse multi-view point-cloud pilot from selected "
            "SplatROM timestamps. Writes a separate diagnostic PLY; does not modify sparse/0."
        )
    )
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument(
        "--timestamps",
        type=str,
        default=",".join(map(str, DEFAULT_TIMESTAMPS)),
        help="Comma-separated frame indices, e.g. 0,74,148,222,296",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory. Default: scene/diagnostics/time_aware_cloud_pilot_v1",
    )
    parser.add_argument("--max-features", type=int, default=SIFT_FEATURES)
    return parser.parse_args()


def read_cameras(path: Path) -> Dict[int, dict]:
    cameras: Dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.strip().split()
        if not p or p[0].startswith("#"):
            continue
        cid = int(p[0])
        model = p[1]
        width, height = int(p[2]), int(p[3])
        params = np.asarray([float(v) for v in p[4:]], dtype=np.float64)
        if model == "PINHOLE" and len(params) >= 4:
            fx, fy, cx, cy = params[:4]
        elif model == "SIMPLE_PINHOLE" and len(params) >= 3:
            fx = fy = params[0]
            cx, cy = params[1:3]
        else:
            raise ValueError(f"Unsupported/invalid camera model for id {cid}: {model}")
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        cameras[cid] = {"K": K, "width": width, "height": height, "model": model}
    return cameras


def qvec_to_rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def read_anchor_images(path: Path) -> Dict[str, dict]:
    wanted = {f"{name}_0000.png" for name in CAMERA_NAMES}
    images: Dict[str, dict] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 10:
            continue
        try:
            image_id = int(p[0])
            q = np.asarray([float(v) for v in p[1:5]], dtype=np.float64)
            t = np.asarray([float(v) for v in p[5:8]], dtype=np.float64)
            camera_id = int(p[8])
            name = " ".join(p[9:])
        except ValueError:
            continue
        if i < len(lines):
            i += 1  # Skip the COLMAP 2D-point line after each image record.
        if name in wanted:
            R = qvec_to_rotation(q)
            images[name] = {"id": image_id, "R": R, "t": t, "C": -R.T @ t, "camera_id": camera_id}
    if set(images) != wanted:
        raise RuntimeError(f"Expected anchor records {sorted(wanted)}, parsed {sorted(images)}")
    return images


def skew(t: np.ndarray) -> np.ndarray:
    x, y, z = t
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def sampson_errors(F: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    x1 = np.column_stack([p1, np.ones(len(p1), dtype=np.float64)])
    x2 = np.column_stack([p2, np.ones(len(p2), dtype=np.float64)])
    Fx1 = (F @ x1.T).T
    Ftx2 = (F.T @ x2.T).T
    numerator = np.sum(x2 * Fx1, axis=1) ** 2
    denominator = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return np.sqrt(numerator / np.maximum(denominator, 1e-12))


def triangulate_track(observations: list, projection_matrices: list) -> np.ndarray | None:
    rows = []
    for camera_index, xy, _keypoint_index in observations:
        P = projection_matrices[camera_index]
        x, y = xy
        rows.append(x * P[2] - P[0])
        rows.append(y * P[2] - P[1])
    _u, _s, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    Xh = vt[-1]
    if abs(Xh[3]) < 1e-12:
        return None
    X = Xh[:3] / Xh[3]
    return X if np.isfinite(X).all() else None


def reprojection_error(P: np.ndarray, X: np.ndarray, xy: np.ndarray) -> float:
    q = P @ np.append(X, 1.0)
    if q[2] <= 1e-12:
        return float("inf")
    return float(np.linalg.norm(q[:2] / q[2] - xy))


def sample_rgb(image_bgr: np.ndarray, xy: np.ndarray, radius: int = 2) -> np.ndarray:
    x, y = np.rint(xy).astype(int)
    h, w = image_bgr.shape[:2]
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    patch = image_bgr[y0:y1, x0:x1]
    if patch.size == 0:
        return np.array([180, 180, 180], dtype=np.uint8)
    bgr = np.mean(patch.reshape(-1, 3), axis=0)
    return np.clip(np.rint(bgr[::-1]), 0, 255).astype(np.uint8)


def write_time_ply(path: Path, points: np.ndarray, colors: np.ndarray, times: np.ndarray) -> None:
    with path.open("w", encoding="ascii", newline="\n") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("property float time\nend_header\n")
        for xyz, rgb, timestamp in zip(points, colors, times):
            f.write(
                f"{xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f} "
                f"{int(rgb[0])} {int(rgb[1])} {int(rgb[2])} {float(timestamp):.8f}\n"
            )


def run_one_timestamp(
    frame_index: int,
    timestamp: float,
    images_dir: Path,
    camera_data: list,
    projection_matrices: list,
    sift: cv2.SIFT,
) -> tuple:
    names = [f"{cam}_{frame_index:04d}.png" for cam in CAMERA_NAMES]
    feature_data = {}
    color_images = {}
    for ci, name in enumerate(names):
        image_path = images_dir / name
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not decode {image_path}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = sift.detectAndCompute(gray, None)
        if descriptors is None or len(keypoints) < 8:
            raise RuntimeError(f"Insufficient SIFT features in {name}: {len(keypoints)}")
        feature_data[ci] = (keypoints, descriptors)
        color_images[ci] = image

    dsu = DisjointSet()
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pair_audit = []
    for i in range(4):
        for j in range(i + 1, 4):
            kp1, d1 = feature_data[i]
            kp2, d2 = feature_data[j]
            knn = matcher.knnMatch(d1, d2, k=2)
            good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < RATIO_TEST * n.distance]
            if len(good) < 8:
                pair_audit.append({"pair": f"{CAMERA_NAMES[i]}-{CAMERA_NAMES[j]}", "raw": len(good), "ransac": 0, "calibrated": 0})
                continue
            p1 = np.asarray([kp1[m.queryIdx].pt for m in good], dtype=np.float64)
            p2 = np.asarray([kp2[m.trainIdx].pt for m in good], dtype=np.float64)
            a, b = camera_data[i], camera_data[j]
            R21 = b["R"] @ a["R"].T
            t21 = b["t"] - R21 @ a["t"]
            E = skew(t21) @ R21
            K1, K2 = a["K"], b["K"]
            F_cal = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)
            _F_est, ransac_mask = cv2.findFundamentalMat(
                p1, p2, cv2.FM_RANSAC, RANSAC_THRESHOLD_PX, 0.999, 10000
            )
            if ransac_mask is None:
                pair_audit.append({"pair": f"{CAMERA_NAMES[i]}-{CAMERA_NAMES[j]}", "raw": len(good), "ransac": 0, "calibrated": 0})
                continue
            ransac_mask = ransac_mask.ravel().astype(bool)
            cal_error = sampson_errors(F_cal, p1, p2)
            accepted = ransac_mask & (cal_error <= CALIBRATED_SAMPSON_THRESHOLD_PX)
            for match, keep in zip(good, accepted):
                if keep:
                    dsu.union((i, match.queryIdx), (j, match.trainIdx))
            pair_audit.append({
                "pair": f"{CAMERA_NAMES[i]}-{CAMERA_NAMES[j]}",
                "raw": int(len(good)),
                "ransac": int(ransac_mask.sum()),
                "calibrated": int(accepted.sum()),
            })

    tracks = []
    ambiguous = 0
    for group in dsu.groups():
        per_camera: Dict[int, list] = {}
        for ci, ki in group:
            per_camera.setdefault(ci, []).append(ki)
        if len(per_camera) < 2:
            continue
        if any(len(indices) != 1 for indices in per_camera.values()):
            ambiguous += 1
            continue
        observations = []
        for ci, indices in sorted(per_camera.items()):
            ki = indices[0]
            xy = np.asarray(feature_data[ci][0][ki].pt, dtype=np.float64)
            observations.append((ci, xy, ki))
        tracks.append(observations)

    points, colors, times, rows = [], [], [], []
    rejected = Counter()
    for observations in tracks:
        X = triangulate_track(observations, projection_matrices)
        if X is None:
            rejected["invalid_homogeneous_point"] += 1
            continue
        errors, rays = [], []
        positive_depth = True
        for ci, xy, _ki in observations:
            cam = camera_data[ci]
            camera_xyz = cam["R"] @ X + cam["t"]
            if not np.isfinite(camera_xyz).all() or camera_xyz[2] <= 0:
                positive_depth = False
                break
            errors.append(reprojection_error(projection_matrices[ci], X, xy))
            ray = X - cam["C"]
            norm = np.linalg.norm(ray)
            if norm <= 1e-12:
                positive_depth = False
                break
            rays.append(ray / norm)
        if not positive_depth:
            rejected["nonpositive_depth"] += 1
            continue
        if not errors or max(errors) > MAX_REPROJECTION_PX or np.median(errors) > MEDIAN_REPROJECTION_PX:
            rejected["reprojection_error"] += 1
            continue
        angles = []
        for a in range(len(rays)):
            for b in range(a + 1, len(rays)):
                angles.append(float(np.degrees(np.arccos(np.clip(np.dot(rays[a], rays[b]), -1.0, 1.0)))))
        max_parallax = max(angles) if angles else 0.0
        if max_parallax < MIN_PARALLAX_DEG:
            rejected["low_parallax"] += 1
            continue
        obs_colors = [sample_rgb(color_images[ci], xy) for ci, xy, _ki in observations]
        rgb = np.clip(np.rint(np.mean(obs_colors, axis=0)), 0, 255).astype(np.uint8)
        points.append(X)
        colors.append(rgb)
        times.append(timestamp)
        rows.append({
            "frame_index": frame_index,
            "timestamp_4c4d": timestamp,
            "num_views": len(observations),
            "camera_names": ";".join(CAMERA_NAMES[ci] for ci, _xy, _ki in observations),
            "median_reprojection_px": float(np.median(errors)),
            "max_reprojection_px": float(max(errors)),
            "max_parallax_deg": float(max_parallax),
            "x_m": float(X[0]), "y_m": float(X[1]), "z_m": float(X[2]),
            "red": int(rgb[0]), "green": int(rgb[1]), "blue": int(rgb[2]),
        })

    points_array = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    colors_array = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    times_array = np.asarray(times, dtype=np.float32).reshape(-1, 1)
    frame_report = {
        "frame_index": frame_index,
        "timestamp_4c4d": timestamp,
        "sift_features": {CAMERA_NAMES[i]: int(len(feature_data[i][0])) for i in range(4)},
        "pair_audit": pair_audit,
        "usable_tracks_before_triangulation": len(tracks),
        "ambiguous_tracks_rejected": ambiguous,
        "valid_3d_points": len(points_array),
        "rejected_track_counts": dict(rejected),
        "median_reprojection_px": float(np.median([r["median_reprojection_px"] for r in rows])) if rows else None,
        "p90_max_reprojection_px": float(np.percentile([r["max_reprojection_px"] for r in rows], 90)) if rows else None,
        "median_max_parallax_deg": float(np.median([r["max_parallax_deg"] for r in rows])) if rows else None,
        "track_view_distribution": dict(Counter(str(r["num_views"]) for r in rows)),
    }
    return points_array, colors_array, times_array, rows, frame_report


def main() -> int:
    args = parse_args()
    scene = args.scene.resolve()
    images_dir = scene / "images"
    sparse_dir = scene / "sparse" / "0"
    out_dir = args.out.resolve() if args.out else scene / "diagnostics" / "time_aware_cloud_pilot_v1"
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists; refusing to overwrite: {out_dir}")
    out_dir.mkdir(parents=True)

    for p in (images_dir, sparse_dir / "cameras.txt", sparse_dir / "images.txt"):
        if not p.exists():
            raise FileNotFoundError(p)
    indices = [int(v.strip()) for v in args.timestamps.split(",") if v.strip()]
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("Provide one or more unique timestamps")

    pngs = sorted(images_dir.glob("*.png"))
    if not pngs:
        raise RuntimeError(f"No PNG images found in {images_dir}")
    max_index = max(int(p.stem[-4:]) for p in pngs)
    for idx in indices:
        if idx < 0 or idx > max_index:
            raise ValueError(f"Frame index {idx} outside [0, {max_index}]")
        for cam in CAMERA_NAMES:
            if not (images_dir / f"{cam}_{idx:04d}.png").exists():
                raise FileNotFoundError(images_dir / f"{cam}_{idx:04d}.png")

    cameras = read_cameras(sparse_dir / "cameras.txt")
    anchor_images = read_anchor_images(sparse_dir / "images.txt")
    camera_data, projection_matrices = [], []
    for cam_name in CAMERA_NAMES:
        anchor = anchor_images[f"{cam_name}_0000.png"]
        if anchor["camera_id"] not in cameras:
            raise RuntimeError(f"Camera id {anchor['camera_id']} for {cam_name} missing in cameras.txt")
        intr = cameras[anchor["camera_id"]]
        P = intr["K"] @ np.column_stack([anchor["R"], anchor["t"]])
        camera_data.append({**intr, "R": anchor["R"], "t": anchor["t"], "C": anchor["C"]})
        projection_matrices.append(P)

    sift = cv2.SIFT_create(nfeatures=args.max_features)
    all_points, all_colors, all_times, all_rows, frame_reports = [], [], [], [], []
    print(f"Scene: {scene}")
    print(f"Selected frame indices: {indices}")
    print("Using the 4C4D timestamp mapping: frame_index / ((max_index + 1) / 10).")

    for idx in indices:
        timestamp = idx / ((max_index + 1.0) / 10.0)
        print(f"\n=== FRAME {idx:04d} | t={timestamp:.6f} ===")
        p, c, t, rows, report = run_one_timestamp(
            idx, timestamp, images_dir, camera_data, projection_matrices, sift
        )
        print(
            "SIFT=" + ",".join(str(report["sift_features"][cam]) for cam in CAMERA_NAMES)
            + f" | tracks={report['usable_tracks_before_triangulation']}"
            + f" | valid_3D={report['valid_3d_points']}"
        )
        print(
            f"reprojection median={report['median_reprojection_px']} px"
            f" | P90 max={report['p90_max_reprojection_px']} px"
            f" | median max-parallax={report['median_max_parallax_deg']} deg"
        )
        all_points.append(p)
        all_colors.append(c)
        all_times.append(t)
        all_rows.extend(rows)
        frame_reports.append(report)

    points = np.concatenate(all_points, axis=0) if all_points else np.empty((0, 3))
    colors = np.concatenate(all_colors, axis=0) if all_colors else np.empty((0, 3), dtype=np.uint8)
    times = np.concatenate(all_times, axis=0) if all_times else np.empty((0, 1), dtype=np.float32)
    if len(points) == 0:
        raise RuntimeError("No valid triangulated points produced; see per-frame diagnostics.")

    ply_path = out_dir / "time_aware_cloud_pilot.ply"
    csv_path = out_dir / "time_aware_cloud_pilot.csv"
    report_path = out_dir / "time_aware_cloud_pilot_report.json"
    write_time_ply(ply_path, points, colors, times[:, 0])
    columns = [
        "frame_index", "timestamp_4c4d", "num_views", "camera_names",
        "median_reprojection_px", "max_reprojection_px", "max_parallax_deg",
        "x_m", "y_m", "z_m", "red", "green", "blue",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_rows)

    report = {
        "status": "PASS" if len(points) > 0 else "FAIL",
        "test_type": "selected_timestamp_four_camera_calibrated_sift_triangulation_pilot",
        "scene": str(scene),
        "selected_frame_indices": indices,
        "camera_names": CAMERA_NAMES,
        "max_frame_index_in_images_dir": max_index,
        "timestamp_mapping": "frame_index / ((max_frame_index + 1.0) / 10.0)",
        "timestamp_range": [float(times.min()), float(times.max())],
        "point_count": int(len(points)),
        "point_count_per_frame": {str(r["frame_index"]): int(r["valid_3d_points"]) for r in frame_reports},
        "median_reprojection_px_over_pilot": float(np.median([r["median_reprojection_px"] for r in frame_reports if r["median_reprojection_px"] is not None])),
        "per_frame_reports": frame_reports,
        "outputs": {
            "time_aware_ply": str(ply_path),
            "point_metrics_csv": str(csv_path),
        },
        "ply_properties": ["x", "y", "z", "red", "green", "blue", "time"],
        "important": [
            "This is a selected-frame pilot, not the full 297-frame sequence.",
            "Points from different timestamps are separate observations and may represent moving scene content.",
            "The reprojection checks are internal consistency checks, not independent ground-truth accuracy.",
            "The output is a sparse candidate initialization, not a dense reconstruction or a validated 4DGS result.",
            "The output is separate from sparse/0/points3D.ply and does not overwrite the source COLMAP files.",
            "4C4D fetchPly reads a scalar vertex property named 'time' into BasicPointCloud.time; native runtime loading still needs a separate check.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== PILOT COMPLETE ===")
    print(f"Total time-stamped points: {len(points)}")
    print(f"PLY: {ply_path}")
    print(f"CSV: {csv_path}")
    print(f"Report: {report_path}")
    print("Original sparse/0 files were not modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
