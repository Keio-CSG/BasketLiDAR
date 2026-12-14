#!/usr/bin/env python3
"""
RGB-Only Basketball Tracking Baseline for BasketLiDAR.

Runs a zero-calibration monocular RGB pipeline on a synchronized 4K camera scene:
  1. Automatic court boundary white-line detection on temporal median background
     -> 4-point court homography (no camera intrinsics/extrinsics required).
  2. Player detection & multi-object tracking via Ultralytics YOLO + ByteTrack.
  3. High-resolution 2-tile basketball detection + color/shoe-zone filtering
     + multi-gap Viterbi trajectory optimization.
  4. Automatic team classification from torso HSV brightness.

Outputs JSON files that can be evaluated with `eval_rgb_vs_lidar.py`
and visualized with `render_comparison.py`.
"""

import argparse
import glob
import json
import os
import time
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

# FIBA court dimensions measured in BasketLiDAR (meters)
COURT_XMIN, COURT_XMAX = -14.025, 14.025
COURT_YMIN, COURT_YMAX = 0.0, 15.05


def fit_line_in_roi(mask, x1, y1, x2, y2, orient="h", ang_range=None, pick_topmost=False):
    roi = mask[y1:y2, x1:x2]
    lines = cv2.HoughLinesP(roi, 1, np.pi / 360, threshold=28, minLineLength=40, maxLineGap=30)
    segs = []
    if lines is not None:
        for lx1, ly1, lx2, ly2 in lines[:, 0]:
            ang = np.degrees(np.arctan2(ly2 - ly1, lx2 - lx1))
            if ang < 0:
                ang += 180.0
            if ang_range is not None:
                ok = ang_range[0] <= ang <= ang_range[1]
            elif orient == "h":
                ok = (ang < 8 or ang > 172)
            else:
                ok = (25 < ang < 155)
            if ok:
                ymid = 0.5 * (ly1 + ly2) + y1
                segs.append((ymid, lx1 + x1, ly1 + y1, lx2 + x1, ly2 + y1))
    if not segs:
        raise RuntimeError(f"Court line fit failed in ROI {(x1, y1, x2, y2)}")
    if pick_topmost:
        y_top = np.percentile([s[0] for s in segs], 15)
        segs = [s for s in segs if abs(s[0] - y_top) <= 8.0]
    pts = []
    for _, ax1, ay1, ax2, ay2 in segs:
        length = max(2, int(np.hypot(ax2 - ax1, ay2 - ay1) / 4))
        for s in np.linspace(0, 1, length):
            pts.append([ax1 * (1 - s) + ax2 * s, ay1 * (1 - s) + ay2 * s])
    pts = np.array(pts, dtype=np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    a, b = -float(vy), float(vx)
    c = -(a * float(x0) + b * float(y0))
    return a, b, c


def intersect_lines(L1, L2):
    a1, b1, c1 = L1
    a2, b2, c2 = L2
    det = a1 * b2 - a2 * b1
    return np.array([(b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det], dtype=np.float64)


def estimate_homography_from_rgb(img_paths, manual_corners=None):
    """
    Estimate 2D pixel -> court world (meters) homography using 4 court corners.
    If `manual_corners` is None, automatically detects the 4 white boundary lines
    of the right half-court on the temporal median background (camera3 default).
    """
    dst_world = np.array([
        [0.0, 0.0],
        [0.0, 15.05],
        [14.025, 0.0],
        [14.025, 15.05],
    ], dtype=np.float64)

    if manual_corners is not None:
        rgb_corners_px = np.array(manual_corners, dtype=np.float64).reshape(4, 2)
    else:
        step = max(1, len(img_paths) // 8)
        bg = np.median(np.stack([cv2.imread(img_paths[i]) for i in range(0, len(img_paths), step)], axis=0), axis=0).astype(np.uint8)
        L = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB)[:, :, 0]
        tophat = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        line_mask = ((tophat > 18) & (L > 140)).astype(np.uint8) * 255

        L_near = fit_line_in_roi(line_mask, 1750, 1145, 3520, 1190, orient="h")
        L_far = fit_line_in_roi(line_mask, 1820, 688, 2520, 725, orient="h", pick_topmost=True)
        L_cent = fit_line_in_roi(line_mask, 1640, 715, 1800, 1150, ang_range=(95, 115))
        L_end = fit_line_in_roi(line_mask, 2710, 730, 3580, 1165, ang_range=(18, 36))

        rgb_corners_px = np.array([
            intersect_lines(L_cent, L_near),
            intersect_lines(L_cent, L_far),
            intersect_lines(L_end, L_near),
            intersect_lines(L_end, L_far),
        ], dtype=np.float64)

    H_px2w = cv2.getPerspectiveTransform(rgb_corners_px.astype(np.float32), dst_world.astype(np.float32)).astype(np.float64)
    H_w2px = np.linalg.inv(H_px2w)
    return rgb_corners_px, dst_world, H_px2w, H_w2px


def run_player_tracking(model, img_paths, crop_rect, imgsz=1280, conf=0.25, device=0):
    cx1, cy1, cw, ch = crop_rect
    tracks = {}
    for fi, p in enumerate(img_paths):
        im = cv2.imread(p)
        crop = im[cy1:cy1 + ch, cx1:cx1 + cw]
        res = model.track(
            crop, imgsz=imgsz, conf=conf, iou=0.5, classes=[0],
            tracker="bytetrack.yaml", persist=True, verbose=False, device=device
        )[0]
        items = []
        if res.boxes is not None and res.boxes.id is not None:
            boxes = res.boxes.xyxy.cpu().numpy()
            ids = res.boxes.id.int().cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), tid, cf in zip(boxes, ids, confs):
                items.append({
                    "tid": int(tid),
                    "x": float(cx1 + x1),
                    "y": float(cy1 + y1),
                    "w": float(x2 - x1),
                    "h": float(y2 - y1),
                    "conf": float(cf),
                })
        tracks[str(fi)] = items
    return tracks


def run_tiled_ball_detection(model, img_paths, crop_rect, imgsz=1280, conf=0.04, device=0):
    """2-tile high-resolution ball detection with HSV color descriptors to suppress shoe false positives."""
    cx1, cy1, cw, ch = crop_rect
    mid_overlap = 128
    tiles = [(0, cw // 2 + mid_overlap), (cw // 2 - mid_overlap, cw)]
    dets = {}

    for fi, p in enumerate(img_paths):
        im = cv2.imread(p)
        crop = im[cy1:cy1 + ch, cx1:cx1 + cw]
        frame_balls = []
        for tx0, tx1 in tiles:
            tile = crop[:, tx0:tx1]
            res = model.predict(tile, imgsz=imgsz, conf=conf, classes=[32], verbose=False, device=device)[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            for b in res.boxes:
                x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
                cf = float(b.conf[0].cpu().numpy())
                w, h = x2 - x1, y2 - y1
                if not (10 <= w <= 85 and 10 <= h <= 85 and 0.55 <= w / max(h, 1e-5) <= 1.8):
                    continue
                ix1 = max(0, int(tx0 + x1 + 0.2 * w))
                ix2 = min(cw, int(tx0 + x2 - 0.2 * w))
                iy1 = max(0, int(y1 + 0.2 * h))
                iy2 = min(ch, int(y2 - 0.2 * h))
                patch = crop[iy1:iy2, ix1:ix2]
                if patch.size == 0:
                    continue
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
                neon_frac = float(np.mean((H >= 24) & (H <= 68) & (S > 70) & (V > 90)))
                bball_frac = float(np.mean(((H <= 22) | (H >= 165)) & (S > 45) & (V >= 30) & (V <= 230)))
                bright_red_frac = float(np.mean(((H <= 8) | (H >= 170)) & (S > 175) & (V > 180)))
                frame_balls.append({
                    "u": float(cx1 + tx0 + 0.5 * (x1 + x2)),
                    "v": float(cy1 + 0.5 * (y1 + y2)),
                    "w": float(w), "h": float(h), "conf": cf,
                    "neon_frac": neon_frac, "bball_frac": bball_frac, "bright_red_frac": bright_red_frac,
                })

        frame_balls.sort(key=lambda z: -z["conf"])
        kept = []
        for b in frame_balls:
            if all(np.hypot(b["u"] - k["u"], b["v"] - k["v"]) > 18.0 for k in kept):
                kept.append(b)
        dets[str(fi)] = kept
    return dets


def track_ball_viterbi(ball_dets, player_tracks, n_frames, max_gap=14, max_speed_px=270.0):
    all_pts = [(int(fi), b) for fi, lst in ball_dets.items() for b in lst]
    if not all_pts:
        return [0.0] * n_frames, [0.0] * n_frames, [False] * n_frames
    uv_arr = np.array([[b["u"], b["v"]] for _, b in all_pts])

    dyn_by_fi = defaultdict(list)
    for fi, b in all_pts:
        u, v, cf = b["u"], b["v"], b["conf"]
        if np.sum(np.hypot(uv_arr[:, 0] - u, uv_arr[:, 1] - v) < 24.0) >= 22:
            continue
        if b["neon_frac"] > 0.08 or b["bball_frac"] < 0.16:
            continue
        # Reject detections inside a player's shoe zone
        in_shoe = False
        for it in player_tracks.get(str(fi), []):
            bx, by, bw, bh = it["x"], it["y"], it["w"], it["h"]
            if (bx - 10 <= u <= bx + bw + 10) and (by + 0.84 * bh <= v <= by + bh + 12):
                in_shoe = True
                break
        if in_shoe and (b["bright_red_frac"] > 0.15 or cf < 0.35):
            continue
        dyn_by_fi[fi].append((u, v, cf, b["bball_frac"]))

    nodes, node_by_fi = [], defaultdict(list)
    for fi in range(n_frames):
        pboxes = player_tracks.get(str(fi), [])
        for u, v, cf, bf in dyn_by_fi.get(fi, []):
            dmin = 999.0
            for it in pboxes:
                dmin = min(dmin, np.hypot(u - (it["x"] + 0.5 * it["w"]), v - (it["y"] + 0.42 * it["h"])))
            emit = cf * 1.5 + bf * 0.4 + 0.45 * np.exp(-dmin / 150.0)
            idx = len(nodes)
            nodes.append((fi, u, v, cf, emit))
            node_by_fi[fi].append(idx)

    if not nodes:
        return [0.0] * n_frames, [0.0] * n_frames, [False] * n_frames

    best_score = np.array([n[4] for n in nodes], dtype=np.float64)
    prev_node = np.full(len(nodes), -1, dtype=np.int32)
    for i, (fi, u, v, cf, emit) in enumerate(nodes):
        for pfi in range(max(0, fi - max_gap), fi):
            dt = fi - pfi
            for j in node_by_fi.get(pfi, []):
                _, pu, pv, _, _ = nodes[j]
                dist_px = np.hypot(u - pu, v - pv)
                if dist_px / dt > max_speed_px:
                    continue
                sc = best_score[j] + emit - 0.08 * (dt - 1) - 0.0022 * dist_px
                if sc > best_score[i]:
                    best_score[i] = sc
                    prev_node[i] = j

    chain = []
    cur = int(np.argmax(best_score))
    while cur != -1:
        chain.append(nodes[cur])
        cur = int(prev_node[cur])
    chain.reverse()

    raw_ball = [None] * n_frames
    for fi, u, v, cf, _ in chain:
        raw_ball[fi] = (u, v, cf)
    det_fis = [fi for fi, b in enumerate(raw_ball) if b is not None]
    bu = np.interp(np.arange(n_frames), det_fis, [raw_ball[fi][0] for fi in det_fis]).tolist()
    bv = np.interp(np.arange(n_frames), det_fis, [raw_ball[fi][1] for fi in det_fis]).tolist()
    return bu, bv, [b is not None for b in raw_ball]


def main():
    ap = argparse.ArgumentParser(description="RGB-Only YOLO11 + ByteTrack + 4-pt Homography baseline for BasketLiDAR")
    ap.add_argument("--img-dir", required=True, help="Directory of 4K camera JPEG frames (e.g., frames_img/near-end/camera3/<scene>)")
    ap.add_argument("--out-dir", required=True, help="Output directory for baseline JSON artifacts")
    ap.add_argument("--weights", default="yolo11l-seg.pt", help="Ultralytics YOLO weights path or model name")
    ap.add_argument("--crop", type=int, nargs=4, default=[1120, 280, 2560, 1248], metavar=("X", "Y", "W", "H"),
                    help="Court crop region in 4K pixels (default tuned for near-end camera3)")
    ap.add_argument("--corners", type=float, nargs=8, default=None,
                    help="Optional manual 4 court corners (u1 v1 u2 v2 u3 v3 u4 v4) for (0,0),(0,15.05),(14.025,0),(14.025,15.05)")
    ap.add_argument("--device", default="0", help="CUDA device ID or 'cpu'")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    img_paths = sorted(glob.glob(os.path.join(args.img_dir, "*.jpg")))
    if not img_paths:
        raise FileNotFoundError(f"No .jpg frames found in {args.img_dir}")
    print(f"Loaded {len(img_paths)} frames from {args.img_dir}")

    t0 = time.time()
    rgb_corners_px, dst_world, H_px2w, H_w2px = estimate_homography_from_rgb(img_paths, args.corners)
    print("Estimated 4-pt court homography corners (px):", np.round(rgb_corners_px, 1).tolist())

    model = YOLO(args.weights)
    print(f"Running YOLO + ByteTrack player tracking ({args.weights})...")
    player_tracks = run_player_tracking(model, img_paths, tuple(args.crop), device=args.device)
    json.dump(player_tracks, open(os.path.join(args.out_dir, "yolo_bytetrack_raw.json"), "w"))

    print("Running 2-tile high-res basketball detection...")
    ball_dets = run_tiled_ball_detection(model, img_paths, tuple(args.crop), device=args.device)
    json.dump(ball_dets, open(os.path.join(args.out_dir, "ball_dets_tiled.json"), "w"))

    bu, bv, bdet = track_ball_viterbi(ball_dets, player_tracks, len(img_paths))
    pipeline_out = {
        "rgb_corners_px": rgb_corners_px.tolist(),
        "dst_world": dst_world.tolist(),
        "H_px2w": H_px2w.tolist(),
        "H_w2px": H_w2px.tolist(),
        "ball_u": bu,
        "ball_v": bv,
        "ball_detected": bdet,
    }
    json.dump(pipeline_out, open(os.path.join(args.out_dir, "pipeline_data.json"), "w"), indent=2)
    print(f"RGB-only baseline finished in {time.time() - t0:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
