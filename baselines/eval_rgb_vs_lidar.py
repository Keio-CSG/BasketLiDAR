#!/usr/bin/env python3
"""
Apples-to-Apples Tracking Evaluation & 3D LiDAR Analytics Baseline for BasketLiDAR.

Compares on the exact same in-court active players (ground truth from gt_json):
  1. RGB-Only baseline (YOLO11 + ByteTrack + 4-pt court homography)
  2. LiDAR-Only baseline (BEV detection + tracking)
  3. LiDAR + RGB Fusion baseline (CamFusion post-processing)

Also computes per-player 3D physical analytics (travel distance, p95 sprint speed,
median standing height z_med, peak jump height z_peak) directly from LiDAR detections.
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# Default camera3 intrinsics & distortion (3840x2160) from BasketLiDAR
DEFAULT_K = {
    "camera1": np.array([[1652.28388, 0, 1935.70302], [0, 1640.08172, 1075.17311], [0, 0, 1]], dtype=np.float64),
    "camera2": np.array([[1637.22099, 0, 1936.53930], [0, 1626.06543, 1085.46740], [0, 0, 1]], dtype=np.float64),
    "camera3": np.array([[1626.07893, 0, 1940.31291], [0, 1615.78810, 1088.17493], [0, 0, 1]], dtype=np.float64),
}
DEFAULT_DIST = {
    "camera1": np.array([-0.05140987, 0.01748709, -0.00054638, 0.00246013, -0.00634029], dtype=np.float64),
    "camera2": np.array([-0.04723424, 0.01433632, 0.00083376, 0.00295799, -0.00621069], dtype=np.float64),
    "camera3": np.array([-0.04368585, 0.00606696, 0.0004664, 0.00202686, -0.00143657], dtype=np.float64),
}


def px_to_world_z0(u, v, K, dist, R, t):
    cam_pos = (-R.T @ t).flatten()
    und = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), K, dist)[0, 0]
    ray_w = R.T @ np.array([und[0], und[1], 1.0])
    s = -cam_pos[2] / ray_w[2]
    xw = cam_pos + s * ray_w
    return float(xw[0]), float(xw[1])


def px_to_world_homog(u, v, H):
    p = H @ np.array([u, v, 1.0], dtype=np.float64)
    return float(p[0] / p[2]), float(p[1] / p[2])


def load_active_gt_players(gt_path, img_dir, K, dist, R, t, camera="camera3"):
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    codes = [os.path.basename(p).split("_")[1] for p in imgs]
    code_to_fi = {c: i for i, c in enumerate(codes)}
    n_frames = len(codes)

    gt = json.load(open(gt_path))
    sensor_name = camera.upper()
    raw_by_tid = defaultdict(dict)
    for a in gt["annotations"]:
        if a["sensor_name"] != sensor_name:
            continue
        fi = code_to_fi.get(a["file_code_id"])
        if fi is None:
            continue
        x, y, w, h = map(float, a["bbox"])
        wx, wy = px_to_world_z0(x + 0.5 * w, y + h, K, dist, R, t)
        raw_by_tid[a["track_id"][:8]][fi] = (wx, wy)

    active_tids = []
    gt_by_fi = defaultdict(dict)
    for tid, fd in raw_by_tid.items():
        if len(fd) < int(0.8 * n_frames):
            continue
        xs = [v[0] for v in fd.values()]
        ys = [v[1] for v in fd.values()]
        inc = sum(1 for wx, wy in zip(xs, ys) if -14.5 <= wx <= 14.5 and -0.5 <= wy <= 15.5)
        disp = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))
        if inc >= int(0.85 * len(fd)) and disp >= 3.0:
            active_tids.append(tid)
            for fi, pos in fd.items():
                gt_by_fi[fi][tid] = pos

    return sorted(active_tids), gt_by_fi, n_frames


def load_rgb_tracks(yolo_json, H_px2w):
    yt = json.load(open(yolo_json))
    by_tid = defaultdict(dict)
    for fi_s, lst in yt.items():
        fi = int(fi_s)
        for it in lst:
            wx, wy = px_to_world_homog(it["x"] + 0.5 * it["w"], it["y"] + it["h"], H_px2w)
            by_tid[it["tid"]][fi] = (wx, wy)
    pred_by_fi = defaultdict(dict)
    for tid, fd in by_tid.items():
        if len(fd) < 8:
            continue
        xs = [v[0] for v in fd.values()]
        ys = [v[1] for v in fd.values()]
        inc = sum(1 for wx, wy in zip(xs, ys) if -14.2 <= wx <= 14.2 and -0.4 <= wy <= 15.4)
        if inc >= max(6, int(0.55 * len(fd))) and np.hypot(max(xs) - min(xs), max(ys) - min(ys)) >= 1.8:
            for fi, pos in fd.items():
                pred_by_fi[fi][tid] = pos
    return pred_by_fi


def load_lidar_tracks(det_csv, trk_csv, dx=0.0, dy=0.0):
    det_rows = list(csv.DictReader(open(det_csv)))
    frame_offset = min(int(float(r["frame"])) for r in det_rows)
    det_by_f = defaultdict(list)
    for r in det_rows:
        fr = int(float(r["frame"])) - frame_offset
        det_by_f[fr].append((
            float(r["x1"]) + 0.5 * float(r["w"]),
            float(r["y1"]) + 0.5 * float(r["h"]),
            0.5 * (float(r["x_min_world"]) + float(r["x_max_world"])) + dx,
            0.5 * (float(r["y_min_world"]) + float(r["y_max_world"])) + dy,
            float(r["z_max_world"]),
        ))

    raw_by_f = defaultdict(list)
    for r in csv.DictReader(open(trk_csv)):
        fr = int(float(r["frame"])) - frame_offset
        raw_by_f[fr].append((int(float(r["track_id"])), float(r["x1"]) + 0.5 * float(r["w"]), float(r["y1"]) + 0.5 * float(r["h"])))

    by_tid = defaultdict(dict)
    for fr, lst in raw_by_f.items():
        dets = det_by_f.get(fr, [])
        if not dets:
            continue
        C = np.zeros((len(lst), len(dets)))
        for i, (_, cx, cy) in enumerate(lst):
            for j, (dx_p, dy_p, *_) in enumerate(dets):
                C[i, j] = np.hypot(cx - dx_p, cy - dy_p)
        ri, ci = linear_sum_assignment(C)
        for i, j in zip(ri, ci):
            if C[i, j] < 25.0:
                tid = lst[i][0]
                _, _, wx, wy, zmax = dets[j]
                by_tid[tid][fr] = (wx, wy, zmax)

    pred_by_fi = defaultdict(dict)
    tracks_3d = {}
    for tid, fd in by_tid.items():
        if len(fd) < 8:
            continue
        xs = [v[0] for v in fd.values()]
        ys = [v[1] for v in fd.values()]
        if np.hypot(max(xs) - min(xs), max(ys) - min(ys)) < 1.8:
            continue
        tracks_3d[tid] = fd
        for fr, (wx, wy, _) in fd.items():
            pred_by_fi[fr][tid] = (wx, wy)
    return pred_by_fi, tracks_3d


def evaluate_mot(pred_by_fi, gt_by_fi, gt_ids, thresh_m=1.5):
    tp = fn = fp = idsw = 0
    last_match = {}
    dists = []
    uniq_pred = set()
    pair_cnt = defaultdict(int)

    for fi in sorted(gt_by_fi.keys()):
        gts = list(gt_by_fi[fi].items())
        preds = list(pred_by_fi.get(fi, {}).items())
        for pid, _ in preds:
            uniq_pred.add(pid)
        if not preds:
            fn += len(gts)
            continue
        C = np.zeros((len(gts), len(preds)))
        for i, (_, (gx, gy)) in enumerate(gts):
            for j, (_, (px, py)) in enumerate(preds):
                C[i, j] = np.hypot(gx - px, gy - py)
        ri, ci = linear_sum_assignment(C)
        mg, mp = set(), set()
        for i, j in zip(ri, ci):
            if C[i, j] <= thresh_m:
                mg.add(i)
                mp.add(j)
                tp += 1
                dists.append(C[i, j])
                gid, pid = gts[i][0], preds[j][0]
                pair_cnt[(gid, pid)] += 1
                if gid in last_match and last_match[gid] != pid:
                    idsw += 1
                last_match[gid] = pid
        fn += len(gts) - len(mg)
        fp += len(preds) - len(mp)

    pids = sorted(uniq_pred)
    M = np.zeros((len(gt_ids), len(pids)))
    for i, g in enumerate(gt_ids):
        for j, p in enumerate(pids):
            M[i, j] = pair_cnt[(g, p)]
    idtp = int(sum(M[i, j] for i, j in zip(*linear_sum_assignment(-M)))) if pids else 0
    total_gt = tp + fn
    total_pr = tp + fp
    return {
        "Recall": round(tp / max(1, total_gt) * 100.0, 1),
        "Precision": round(tp / max(1, total_pr) * 100.0, 1),
        "MOTA": round((1.0 - (fn + fp + idsw) / max(1, total_gt)) * 100.0, 1),
        "IDF1": round(2.0 * idtp / max(1, total_gt + total_pr) * 100.0, 1),
        "IDSW": idsw,
        "UniqIDs": len(uniq_pred),
        "MeanErr_cm": round(float(np.mean(dists)) * 100.0, 1) if dists else None,
    }


def compute_3d_player_analytics(tracks_3d, fps=10.0):
    rows = []
    for tid, fd in sorted(tracks_3d.items(), key=lambda kv: -len(kv[1])):
        pts = sorted((fr, wx, wy, z) for fr, (wx, wy, z) in fd.items())
        if len(pts) < 15:
            continue
        arr = np.array(pts)
        dt = np.diff(arr[:, 0]) / fps
        step = np.hypot(np.diff(arr[:, 1]), np.diff(arr[:, 2]))
        ok = (dt > 0) & (dt <= 0.35)
        dist_m = float(np.sum(step[ok])) if np.any(ok) else 0.0
        spd_p95 = float(np.percentile(step[ok] / dt[ok], 95)) if np.any(ok) else 0.0
        z_med = float(np.median(arr[:, 3]))
        z_peak = float(np.max(arr[:, 3]))
        rows.append({
            "track_id": tid,
            "frames": len(pts),
            "distance_m": round(dist_m, 1),
            "p95_speed_mps": round(spd_p95, 1),
            "z_med_m": round(z_med, 2),
            "z_peak_m": round(z_peak, 2),
            "jump_cm": round(max(0.0, (z_peak - z_med) * 100.0), 0),
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description="Apples-to-apples MOT evaluation (RGB-only vs LiDAR vs Fusion) & 3D LiDAR analytics")
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--gt-json", required=True)
    ap.add_argument("--extrinsics", required=True)
    ap.add_argument("--measurement", default="day1_measurement3")
    ap.add_argument("--camera", default="camera3")
    ap.add_argument("--rgb-dir", required=True, help="Directory produced by rgb_homography_baseline.py")
    ap.add_argument("--lidar-det", default=None, help="LiDAR detection CSV with world 3D bounds")
    ap.add_argument("--lidar-track", default=None, help="LiDAR-only tracking CSV")
    ap.add_argument("--fusion-track", default=None, help="LiDAR+RGB CamFusion tracking CSV")
    ap.add_argument("--lidar-offset", type=float, nargs=2, default=[-0.173, -0.477], metavar=("DX", "DY"))
    ap.add_argument("--out-json", default=None, help="Optional path to save summary JSON")
    args = ap.parse_args()

    ext = json.load(open(args.extrinsics))[args.measurement][args.camera]
    R = np.array(ext["rot_mat"], dtype=np.float64)
    t = np.array(ext["trans_vec"], dtype=np.float64).reshape(3, 1)
    K, dist = DEFAULT_K[args.camera], DEFAULT_DIST[args.camera]

    gt_ids, gt_by_fi, n_frames = load_active_gt_players(args.gt_json, args.img_dir, K, dist, R, t, args.camera)
    print(f"Active in-court GT players: {len(gt_ids)} across {n_frames} frames")

    pdata = json.load(open(os.path.join(args.rgb_dir, "pipeline_data.json")))
    H_px2w = np.array(pdata["H_px2w"], dtype=np.float64)
    rgb_pred = load_rgb_tracks(os.path.join(args.rgb_dir, "yolo_bytetrack_raw.json"), H_px2w)

    results = {}
    results["rgb_only"] = evaluate_mot(rgb_pred, gt_by_fi, gt_ids)

    if args.lidar_det and args.lidar_track:
        lidar_pred, _ = load_lidar_tracks(args.lidar_det, args.lidar_track, args.lidar_offset[0], args.lidar_offset[1])
        results["lidar_only"] = evaluate_mot(lidar_pred, gt_by_fi, gt_ids)

    analytics = []
    if args.lidar_det and args.fusion_track:
        fusion_pred, fusion_3d = load_lidar_tracks(args.lidar_det, args.fusion_track, args.lidar_offset[0], args.lidar_offset[1])
        results["lidar_rgb_fusion"] = evaluate_mot(fusion_pred, gt_by_fi, gt_ids)
        analytics = compute_3d_player_analytics(fusion_3d)

    print("\n=== Apples-to-Apples Benchmark (Same Active In-Court Players) ===")
    for k, m in results.items():
        print(f"  {k:18s}: Recall={m['Recall']:5.1f}%  Prec={m['Precision']:5.1f}%  MOTA={m['MOTA']:5.1f}%  IDF1={m['IDF1']:5.1f}%  IDSW={m['IDSW']:2d}  UniqIDs={m['UniqIDs']:2d}")

    if analytics:
        print("\n=== 3D LiDAR Per-Track Analytics Baseline ===")
        for r in analytics[:12]:
            print(f"  Track {r['track_id']:3d}: n={r['frames']:3d}  dist={r['distance_m']:5.1f}m  p95_spd={r['p95_speed_mps']:4.1f}m/s  z_med={r['z_med_m']:.2f}m  z_peak={r['z_peak_m']:.2f}m (+{int(r['jump_cm'])}cm)")

    if args.out_json:
        json.dump({"mot_benchmark": results, "lidar_3d_analytics": analytics}, open(args.out_json, "w"), indent=2)
        print(f"\nSaved evaluation report to {args.out_json}")


if __name__ == "__main__":
    main()
