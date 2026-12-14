#!/usr/bin/env python3
"""
Side-by-Side 30 fps Broadcast-Style Comparison Visualizer for BasketLiDAR.

Renders a Full HD (1920x1080) 30 fps comparison video:
  - Left:  RGB-Only inference (YOLO11 + ByteTrack + 4-pt court homography)
  - Right: LiDAR + RGB Fusion inference (No GT)
Each side combines:
  - Top panel: 30 fps DIS-optical-flow-interpolated RGB video with perspective-projected
    court-plane foot rings, ball-handler yellow highlight, and overhead ID badges.
  - Bottom panel: Synchronized FIBA 2D tactical court map with live player icons,
    motion trails, and ball marker.
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linear_sum_assignment

from eval_rgb_vs_lidar import DEFAULT_DIST, DEFAULT_K

COURT_XMIN, COURT_XMAX = -14.025, 14.025
COURT_YMIN, COURT_YMAX = 0.0, 15.05
COURT_W_M = COURT_XMAX - COURT_XMIN
COURT_H_M = COURT_YMAX - COURT_YMIN

TEAM_STYLE = {
    "white": {"fill": (20, 148, 84), "ring": (34, 211, 120)},
    "black": {"fill": (32, 96, 224), "ring": (66, 138, 255)},
}
HANDLER_RING = (250, 204, 21)
BALL_FILL = (250, 204, 21)
BALL_OUTLINE = (18, 18, 18)


def find_bold_font():
    for cand in [
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        if os.path.exists(cand):
            return cand
    return None


def load_font(path, size):
    return ImageFont.truetype(path, size) if path else ImageFont.load_default()


def gaussian_smooth_1d(arr, sigma=0.8):
    arr = np.asarray(arr, dtype=np.float64)
    if len(arr) < 3 or sigma <= 0:
        return arr.copy()
    r = max(1, int(round(3 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(arr, r, mode="edge"), k, mode="valid")


def upsample_pchip(arr_10fps, n30):
    t10 = np.arange(len(arr_10fps), dtype=np.float64)
    t30 = np.linspace(0, len(arr_10fps) - 1, n30)
    if len(arr_10fps) < 2:
        return np.full(n30, arr_10fps[0], dtype=np.float64)
    return PchipInterpolator(t10, arr_10fps)(t30)


def interpolate_frames_to_30fps(img_paths, crop_rect, out_dir, out_w=1280, out_h=624):
    """Interpolate 10 fps fixed-camera RGB frames to 30 fps via DIS optical flow."""
    os.makedirs(out_dir, exist_ok=True)
    n10 = len(img_paths)
    expected_n30 = 3 * (n10 - 1) + 1
    existing = sorted(glob.glob(os.path.join(out_dir, "f_*.jpg")))
    if len(existing) == expected_n30:
        return existing

    cx1, cy1, cw, ch = crop_rect
    print(f"Interpolating {n10} frames -> {expected_n30} frames (30 fps)...")

    def load_one(p):
        bgr = cv2.imread(p)
        return cv2.resize(bgr[cy1:cy1 + ch, cx1:cx1 + cw], (out_w, out_h), interpolation=cv2.INTER_AREA)

    with ThreadPoolExecutor(max_workers=8) as ex:
        frames = list(ex.map(load_one, img_paths))

    grid_x, grid_y = np.meshgrid(np.arange(out_w, dtype=np.float32), np.arange(out_h, dtype=np.float32))

    def warp(img, flow, sc):
        return cv2.remap(img, grid_x + flow[:, :, 0] * sc, grid_y + flow[:, :, 1] * sc,
                         interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def process_pair(i):
        f0, f1 = frames[i], frames[i + 1]
        cv2.imwrite(os.path.join(out_dir, f"f_{3 * i:04d}.jpg"), f0, [cv2.IMWRITE_JPEG_QUALITY, 95])
        g0, g1 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY), cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setFinestScale(1)
        fl01, fl10 = dis.calc(g0, g1, None), dis.calc(g1, g0, None)
        fl01[np.hypot(fl01[:, :, 0], fl01[:, :, 1]) < 0.35] = 0
        fl10[np.hypot(fl10[:, :, 0], fl10[:, :, 1]) < 0.35] = 0
        for step, alpha in [(1, 1.0 / 3.0), (2, 2.0 / 3.0)]:
            w0, w1 = warp(f0, fl10, alpha), warp(f1, fl01, 1.0 - alpha)
            diff = np.mean(np.abs(w0.astype(np.float32) - w1.astype(np.float32)), axis=2, keepdims=True)
            occ = np.clip((diff - 18.0) / 35.0, 0.0, 1.0)
            wt0 = (1.0 - alpha) * (1.0 - occ) + (1.0 if alpha < 0.5 else 0.0) * occ
            blended = (wt0 * w0.astype(np.float32) + (1.0 - wt0) * w1.astype(np.float32)).astype(np.uint8)
            cv2.imwrite(os.path.join(out_dir, f"f_{3 * i + step:04d}.jpg"), blended, [cv2.IMWRITE_JPEG_QUALITY, 95])

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(process_pair, range(n10 - 1)))
    cv2.imwrite(os.path.join(out_dir, f"f_{3 * (n10 - 1):04d}.jpg"), frames[-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    return sorted(glob.glob(os.path.join(out_dir, "f_*.jpg")))


def make_court_renderer(map_w, map_h, pad_x=24, pad_y=12):
    SS = 2
    mw, mh = map_w * SS, map_h * SS
    px, py = pad_x * SS, pad_y * SS
    scale = min((mw - 2 * px) / COURT_W_M, (mh - 2 * py) / COURT_H_M)
    ox, oy = (mw - COURT_W_M * scale) / 2.0, (mh - COURT_H_M * scale) / 2.0

    def w2m_ss(wx, wy):
        return ox + (wx - COURT_XMIN) * scale, oy + (COURT_YMAX - wy) * scale

    def w2m(wx, wy):
        mx, my = w2m_ss(wx, wy)
        return mx / SS, my / SS

    bg = Image.new("RGB", (mw, mh), (222, 198, 156))
    dr = ImageDraw.Draw(bg)
    x0, y0 = w2m_ss(COURT_XMIN, COURT_YMAX)
    x1, y1 = w2m_ss(COURT_XMAX, COURT_YMIN)
    dr.rectangle([x0, y0, x1, y1], fill=(214, 187, 141))
    ph = (y1 - y0) / 26.0
    for i in range(0, 26, 2):
        dr.rectangle([x0, y0 + i * ph, x1, y0 + (i + 1) * ph], fill=(210, 183, 136))
    for sx in (-1, 1):
        pxa, pya = w2m_ss(sx * 8.225, 9.95)
        pxb, pyb = w2m_ss(sx * 14.025, 5.10)
        dr.rectangle([min(pxa, pxb), min(pya, pyb), max(pxa, pxb), max(pya, pyb)], fill=(203, 174, 126))

    LW, LC = max(4, int(2.6 * SS)), (252, 250, 245)
    dr.rectangle([x0, y0, x1, y1], outline=LC, width=LW + 1)
    hx, hy0 = w2m_ss(0, COURT_YMAX)
    dr.line([hx, hy0, hx, w2m_ss(0, COURT_YMIN)[1]], fill=LC, width=LW)
    cx, cy = w2m_ss(0, 7.525)
    r_cc = 1.80 * scale
    dr.ellipse([cx - r_cc, cy - r_cc, cx + r_cc, cy + r_cc], outline=LC, width=LW)

    for sx in (-1, 1):
        pxa, pya = w2m_ss(sx * 8.225, 9.95)
        pxb, pyb = w2m_ss(sx * 14.025, 5.10)
        dr.rectangle([min(pxa, pxb), min(pya, pyb), max(pxa, pxb), max(pya, pyb)], outline=LC, width=LW)
        fx, fy = w2m_ss(sx * 8.225, 7.525)
        dr.ellipse([fx - r_cc, fy - r_cc, fx + r_cc, fy + r_cc], outline=LC, width=LW)
        rim_x, rim_y, r3 = sx * (14.025 - 1.575), 7.525, 6.75
        dy_c = 7.525 - 0.90
        corner_x = rim_x - sx * np.sqrt(max(0.0, r3 ** 2 - dy_c ** 2))
        for cy_m in (0.90, 14.15):
            dr.line([w2m_ss(sx * 14.025, cy_m), w2m_ss(corner_x, cy_m)], fill=LC, width=LW)
        ang_max = np.arcsin(dy_c / r3)
        angs = np.linspace(np.pi - ang_max, np.pi + ang_max, 90) if sx == 1 else np.linspace(-ang_max, ang_max, 90)
        dr.line([w2m_ss(rim_x + r3 * np.cos(a), rim_y + r3 * np.sin(a)) for a in angs], fill=LC, width=LW, joint="curve")
        ra_ang = np.linspace(np.pi / 2, 3 * np.pi / 2, 40) if sx == 1 else np.linspace(-np.pi / 2, np.pi / 2, 40)
        dr.line([w2m_ss(rim_x + 1.25 * np.cos(a), rim_y + 1.25 * np.sin(a)) for a in ra_ang], fill=LC, width=LW, joint="curve")
        bb_x = sx * (14.025 - 1.20)
        dr.line([w2m_ss(bb_x, 7.525 - 0.9), w2m_ss(bb_x, 7.525 + 0.9)], fill=LC, width=LW + 2)
        rx, ry = w2m_ss(rim_x, rim_y)
        rr = 0.25 * scale
        dr.ellipse([rx - rr, ry - rr, rx + rr, ry + rr], outline=LC, width=LW)

    return bg.resize((map_w, map_h), Image.Resampling.LANCZOS), w2m


def interpolate_sparse_track(fdict, n30, max_gap=3):
    present = sorted(fdict.keys())
    segs, cur = [], [present[0]]
    for f in present[1:]:
        if f - cur[-1] <= max_gap:
            cur.append(f)
        else:
            segs.append(cur)
            cur = [f]
    segs.append(cur)
    ncols = len(fdict[present[0]])
    out = {}
    for seg in segs:
        f0, f1 = seg[0], seg[-1]
        if f0 == f1:
            for sub in range(max(0, 3 * f0 - 1), min(n30, 3 * f0 + 2)):
                out[sub] = fdict[f0]
            continue
        ts = np.array(seg, dtype=np.float64)
        f30_0, f30_1 = 3 * f0, min(n30 - 1, 3 * f1)
        tq = np.arange(f30_0, f30_1 + 1, dtype=np.float64) / 3.0
        cols = []
        for j in range(ncols):
            yv = np.array([fdict[f][j] for f in seg], dtype=np.float64)
            if len(seg) >= 3:
                yv = gaussian_smooth_1d(yv, sigma=0.65)
            cols.append(PchipInterpolator(ts, yv)(tq))
        for k, f30 in enumerate(range(f30_0, f30_1 + 1)):
            vals = [float(cols[j][k]) for j in range(ncols)]
            vals[4] = float(np.clip(vals[4], COURT_XMIN - 0.5, COURT_XMAX + 0.5))
            vals[5] = float(np.clip(vals[5], COURT_YMIN - 0.5, COURT_YMAX + 0.5))
            out[f30] = tuple(vals)
    return out


def main():
    ap = argparse.ArgumentParser(description="Render 30 fps side-by-side RGB-Only vs LiDAR+RGB Fusion comparison video")
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--rgb-dir", required=True, help="Output directory from rgb_homography_baseline.py")
    ap.add_argument("--extrinsics", required=True)
    ap.add_argument("--lidar-det", required=True)
    ap.add_argument("--fusion-track", required=True)
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--work-dir", default="/tmp/basketlidar_render")
    ap.add_argument("--measurement", default="day1_measurement3")
    ap.add_argument("--camera", default="camera3")
    ap.add_argument("--crop", type=int, nargs=4, default=[1120, 280, 2560, 1248])
    ap.add_argument("--lidar-offset", type=float, nargs=2, default=[-0.173, -0.477])
    ap.add_argument("--idf1-rgb", default="70.6%")
    ap.add_argument("--mota-rgb", default="74.1%")
    ap.add_argument("--idf1-lidar", default="93.4%")
    ap.add_argument("--mota-lidar", default="89.8%")
    args = ap.parse_args()

    cx1, cy1, cw, ch = args.crop
    orig_imgs = sorted(glob.glob(os.path.join(args.img_dir, "*.jpg")))
    n10 = len(orig_imgs)
    interp_imgs = interpolate_frames_to_30fps(orig_imgs, tuple(args.crop), os.path.join(args.work_dir, "interp30"))
    n30 = len(interp_imgs)

    # Calibration & homography
    K, DIST = DEFAULT_K[args.camera], DEFAULT_DIST[args.camera]
    ext = json.load(open(args.extrinsics))[args.measurement][args.camera]
    R = np.array(ext["rot_mat"], dtype=np.float64)
    t = np.array(ext["trans_vec"], dtype=np.float64).reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R)
    cam_pos = (-R.T @ t).flatten()

    pdata = json.load(open(os.path.join(args.rgb_dir, "pipeline_data.json")))
    H_px2w = np.array(pdata["H_px2w"], dtype=np.float64)
    H_w2px = np.array(pdata["H_w2px"], dtype=np.float64)
    rgb_corners_px = np.array(pdata["rgb_corners_px"], dtype=np.float64)

    def px_to_w_homog(u, v):
        p = H_px2w @ np.array([u, v, 1.0], dtype=np.float64)
        return float(p[0] / p[2]), float(p[1] / p[2])

    def px_to_w_calib_z(u, v, z_plane=1.35):
        und = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), K, DIST)[0, 0]
        ray_w = R.T @ np.array([und[0], und[1], 1.0])
        s = (z_plane - cam_pos[2]) / ray_w[2]
        xw = cam_pos + s * ray_w
        return float(xw[0]), float(xw[1])

    def w_to_px_calib(pts3d, out_w, out_h):
        p2, _ = cv2.projectPoints(np.asarray(pts3d, dtype=np.float64).reshape(-1, 1, 3), rvec, t, K, DIST)
        p2 = p2.reshape(-1, 2)
        p2[:, 0] = (p2[:, 0] - cx1) * (out_w / cw)
        p2[:, 1] = (p2[:, 1] - cy1) * (out_h / ch)
        return p2

    def w_to_px_homog(pts2d, out_w, out_h):
        p = np.column_stack([np.asarray(pts2d, dtype=np.float64), np.ones(len(pts2d))])
        q = (H_w2px @ p.T).T
        p2 = q[:, :2] / q[:, 2:3]
        p2[:, 0] = (p2[:, 0] - cx1) * (out_w / cw)
        p2[:, 1] = (p2[:, 1] - cy1) * (out_h / ch)
        return p2

    sample_bgr = {fi: cv2.imread(orig_imgs[fi]) for fi in range(0, n10, 10)}

    def classify_team(fdict_boxes):
        vs = []
        for fi in sorted(fdict_boxes.keys()):
            if fi in sample_bgr:
                im = sample_bgr[fi]
                x, y, w, h = fdict_boxes[fi]
                x1, y1 = max(0, int(x)), max(0, int(y))
                x2, y2 = min(im.shape[1], int(x + w)), min(im.shape[0], int(y + h))
                if x2 > x1 + 8 and y2 > y1 + 16:
                    crop = im[y1:y2, x1:x2]
                    ch_c, cw_c = crop.shape[:2]
                    torso = crop[int(ch_c * 0.22):int(ch_c * 0.52), int(cw_c * 0.28):int(cw_c * 0.72)]
                    if torso.size > 0:
                        vs.append(float(np.median(cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)[:, :, 2])))
        return "white" if (float(np.median(vs)) if vs else 30.0) > 75.0 else "black"

    # Load Method A (RGB-Only)
    yt_raw = json.load(open(os.path.join(args.rgb_dir, "yolo_bytetrack_raw.json")))
    rgb_by_tid = defaultdict(dict)
    for fi_s, lst in yt_raw.items():
        fi = int(fi_s)
        for it in lst:
            wx, wy = px_to_w_homog(it["x"] + 0.5 * it["w"], it["y"] + it["h"])
            rgb_by_tid[it["tid"]][fi] = (it["x"], it["y"], it["w"], it["h"], wx, wy, 0.0)
    rgb_filt = []
    for tid, fd in rgb_by_tid.items():
        if len(fd) < 8:
            continue
        xs, ys = [v[4] for v in fd.values()], [v[5] for v in fd.values()]
        inc = sum(1 for wx, wy in zip(xs, ys) if -14.2 <= wx <= 14.2 and -0.4 <= wy <= 15.4)
        if inc >= max(6, int(0.55 * len(fd))) and np.hypot(max(xs) - min(xs), max(ys) - min(ys)) >= 1.8:
            rgb_filt.append((min(fd.keys()), np.mean(xs), fd))
    rgb_filt.sort(key=lambda z: (z[0], z[1]))
    rgb_meta, rgb_tracks_30, rgb_first_f30 = {}, {}, {}
    for did, (_, _, fd) in enumerate(rgb_filt, 1):
        rgb_meta[did] = {"team": classify_team({f: v[:4] for f, v in fd.items()}), "tag": f"ID:{did}", "short": str(did)}
        rgb_tracks_30[did] = interpolate_sparse_track(fd, n30)
        rgb_first_f30[did] = min(rgb_tracks_30[did].keys())

    # Load Method B (LiDAR + RGB Fusion)
    det_rows = list(csv.DictReader(open(args.lidar_det)))
    f_off = min(int(float(r["frame"])) for r in det_rows)
    det_by_f = defaultdict(list)
    for r in det_rows:
        fr = int(float(r["frame"])) - f_off
        if 0 <= fr < n10:
            x0, x1 = float(r["x_min_world"]) + args.lidar_offset[0], float(r["x_max_world"]) + args.lidar_offset[0]
            y0, y1 = float(r["y_min_world"]) + args.lidar_offset[1], float(r["y_max_world"]) + args.lidar_offset[1]
            det_by_f[fr].append((
                float(r["x1"]) + 0.5 * float(r["w"]), float(r["y1"]) + 0.5 * float(r["h"]),
                0.5 * (x0 + x1), 0.5 * (y0 + y1), x0, y0, float(r["z_min_world"]), x1, y1, float(r["z_max_world"])
            ))
    fus_by_f = defaultdict(list)
    for r in csv.DictReader(open(args.fusion_track)):
        fr = int(float(r["frame"])) - f_off
        if 0 <= fr < n10:
            fus_by_f[fr].append((int(float(r["track_id"])), float(r["x1"]) + 0.5 * float(r["w"]), float(r["y1"]) + 0.5 * float(r["h"])))
    lidar_by_tid = defaultdict(dict)
    for fr, lst in fus_by_f.items():
        dets = det_by_f.get(fr, [])
        if not dets:
            continue
        C = np.array([[np.hypot(cx - d[0], cy - d[1]) for d in dets] for _, cx, cy in lst])
        for i, j in zip(*linear_sum_assignment(C)):
            if C[i, j] < 25.0:
                tid = lst[i][0]
                _, _, wx, wy, x0, y0, _, x1, y1, z1 = dets[j]
                corners = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0],
                                    [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], dtype=np.float64)
                p2, _ = cv2.projectPoints(corners.reshape(-1, 1, 3), rvec, t, K, DIST)
                p2 = p2.reshape(-1, 2)
                bx1, by1, bx2, by2 = float(p2[:, 0].min()), float(p2[:, 1].min()), float(p2[:, 0].max()), float(p2[:, 1].max())
                lidar_by_tid[tid][fr] = (bx1, by1, bx2 - bx1, by2 - by1, wx, wy, z1)

    lidar_filt = []
    for tid, fd in lidar_by_tid.items():
        if len(fd) < 8:
            continue
        xs, ys = [v[4] for v in fd.values()], [v[5] for v in fd.values()]
        if np.hypot(max(xs) - min(xs), max(ys) - min(ys)) >= 1.8:
            lidar_filt.append((min(fd.keys()), np.mean(xs), fd))
    lidar_filt.sort(key=lambda z: (z[0], z[1]))
    lidar_meta, lidar_tracks_30, lidar_first_f30 = {}, {}, {}
    for did, (_, _, fd) in enumerate(lidar_filt, 1):
        lidar_meta[did] = {"team": classify_team({f: v[:4] for f, v in fd.items()}), "short": str(did),
                           "z_med": float(np.median([v[6] for v in fd.values()]))}
        lidar_tracks_30[did] = interpolate_sparse_track(fd, n30)
        lidar_first_f30[did] = min(lidar_tracks_30[did].keys())

    # Ball trajectory
    bu30 = upsample_pchip(gaussian_smooth_1d(pdata["ball_u"], 0.6), n30)
    bv30 = upsample_pchip(gaussian_smooth_1d(pdata["ball_v"], 0.6), n30)

    def get_handlers(tracks_30, mode):
        hs, bwx, bwy = [], np.zeros(n30), np.zeros(n30)
        for fi30 in range(n30):
            u, v = bu30[fi30], bv30[fi30]
            bid, bsc = None, 1e9
            for did, td in tracks_30.items():
                if fi30 not in td:
                    continue
                bx, by, bw, bh, _, _, _ = td[fi30]
                dbox = np.hypot(max(0.0, max(bx - u, u - (bx + bw))), max(0.0, max(by - v, v - (by + bh))))
                sc = dbox + 0.15 * np.hypot(u - (bx + 0.5 * bw), v - (by + 0.42 * bh))
                if dbox < 50.0 and sc < bsc:
                    bsc, bid = sc, did
            hs.append(bid)
            if bid is not None:
                bx, by, bw, bh, pwx, pwy, _ = tracks_30[bid][fi30]
                ang = np.arctan2(-(v - (by + 0.5 * bh)), u - (bx + 0.5 * bw))
                bwx[fi30] = np.clip(pwx + 0.45 * np.cos(ang), COURT_XMIN, COURT_XMAX)
                bwy[fi30] = np.clip(pwy + 0.45 * np.sin(ang), COURT_YMIN, COURT_YMAX)
            else:
                wx, wy = px_to_w_homog(u, v + 115.0) if mode == "homog" else px_to_w_calib_z(u, v)
                bwx[fi30], bwy[fi30] = np.clip(wx, COURT_XMIN, COURT_XMAX), np.clip(wy, COURT_YMIN, COURT_YMAX)
        return hs, gaussian_smooth_1d(bwx, 1.8), gaussian_smooth_1d(bwy, 1.8)

    hA, bwxA, bwyA = get_handlers(rgb_tracks_30, "homog")
    hB, bwxB, bwyB = get_handlers(lidar_tracks_30, "calib")

    # Layout & fonts
    COMP_W, COMP_H, PANEL_W, GAP_W = 1920, 1080, 956, 8
    HDR_H, FTR_H, TOP_H, DIV_H = 58, 54, 466, 4
    BOT_H = COMP_H - HDR_H - TOP_H - DIV_H - FTR_H
    court_bg, w2m = make_court_renderer(PANEL_W, BOT_H)

    fp = find_bold_font()
    f_hdr, f_badge = load_font(fp, 23), load_font(fp, 18)
    f_ftr, f_cred = load_font(fp, 18), load_font(fp, 17)
    f_tag, f_num = load_font(fp, 15), load_font(fp, 16)

    thetas = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ucos, usin = np.cos(thetas) * 0.62, np.sin(thetas) * 0.62

    def render_top(base_rgb, players, bpx, hid, mode, show_corners=False):
        oh, ow = base_rgb.shape[:2]
        rf, rfront, rback = base_rgb.copy(), base_rgb.copy(), base_rgb.copy()
        ps = sorted(players, key=lambda p: -p["wy"])
        for p in ps:
            ish = (hid is not None and p["id"] == hid)
            col, lw = (HANDLER_RING, 5) if ish else (TEAM_STYLE[p["team"]]["ring"], 4)
            poly = (w_to_px_calib(np.column_stack([p["wx"] + ucos, p["wy"] + usin, np.zeros_like(ucos)]), ow, oh)
                    if mode == "calib" else
                    w_to_px_homog(np.column_stack([p["wx"] + ucos, p["wy"] + usin]), ow, oh)).astype(np.int32)
            cv2.fillPoly(rf, [poly], col)
            cv2.polylines(rback, [poly[0:33]], False, col, lw, cv2.LINE_AA)
            cv2.polylines(rfront, [np.vstack([poly[32:], poly[0:1]])], False, col, lw, cv2.LINE_AA)
        trgb = cv2.addWeighted(rf, 0.16, base_rgb, 0.84, 0)
        bm = np.any(rback != base_rgb, axis=2)
        trgb[bm] = (0.52 * rback[bm] + 0.48 * trgb[bm]).astype(np.uint8)
        fm = np.any(rfront != base_rgb, axis=2)
        trgb[fm] = (0.90 * rfront[fm] + 0.10 * trgb[fm]).astype(np.uint8)

        pil = Image.fromarray(trgb).convert("RGBA")
        over = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(over)
        if show_corners:
            for cu, cvy in rgb_corners_px:
                pxc, pyc = (cu - cx1) * (ow / cw), (cvy - cy1) * (oh / ch)
                if 0 <= pxc < ow and 0 <= pyc < oh:
                    dr.ellipse([pxc - 6, pyc - 6, pxc + 6, pyc + 6], fill=(239, 68, 68, 235), outline=(255, 255, 255, 245), width=2)
        bux, bvy = (bpx[0] - cx1) * (ow / cw), (bpx[1] - cy1) * (oh / ch)
        dr.ellipse([bux - 11, bvy - 11, bux + 11, bvy + 11], fill=(250, 204, 21, 105))
        dr.ellipse([bux - 8, bvy - 8, bux + 8, bvy + 8], fill=(*BALL_FILL, 255), outline=(*BALL_OUTLINE, 255), width=2)

        placed = []
        for p in sorted(ps, key=lambda q: q["by1"]):
            ish, isj = (hid is not None and p["id"] == hid), p.get("jumping", False)
            st = TEAM_STYLE[p["team"]]
            tb = dr.textbbox((0, 0), p["tag"], font=f_tag)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            pw, ph = tw + 16, th + 8
            cx_p = 0.5 * (p["bx1"] + p["bx2"])
            tx1, ty2 = int(round(cx_p - pw / 2)), int(round(p["by1"] - 7))
            ty1, tx2 = ty2 - ph, tx1 + pw
            if tx1 < 4: tx2 += 4 - tx1; tx1 = 4
            if tx2 > ow - 4: tx1 -= tx2 - (ow - 4); tx2 = ow - 4
            if ty1 < 4: ty2 += 4 - ty1; ty1 = 4
            for _ in range(7):
                hit = next(((ox1, oy1, ox2, oy2) for ox1, oy1, ox2, oy2 in placed
                            if not (tx2 + 2 < ox1 or tx1 - 2 > ox2 or ty2 + 2 < oy1 or ty1 - 2 > oy2)), None)
                if not hit:
                    break
                ty1 = hit[1] - ph - 3
                ty2 = ty1 + ph
            if ty1 < 3: ty1, ty2 = 3, 3 + ph
            placed.append((tx1, ty1, tx2, ty2))
            if int(round(p["by1"] - 1)) > ty2 + 2:
                dr.line([(int(cx_p), ty2), (int(cx_p), int(round(p["by1"] - 1)))], fill=(255, 255, 255, 160), width=2)
            bcol = (*HANDLER_RING, 255) if ish else ((56, 232, 255, 255) if isj else (255, 255, 255, 230))
            dr.rounded_rectangle([tx1 + 2, ty1 + 2, tx2 + 2, ty2 + 2], radius=6, fill=(0, 0, 0, 140))
            dr.rounded_rectangle([tx1, ty1, tx2, ty2], radius=6, fill=(*st["fill"], 242), outline=bcol, width=3 if (ish or isj) else 2)
            dr.text((tx1 + (pw - tw) / 2 - tb[0], ty1 + (ph - th) / 2 - tb[1]), p["tag"], font=f_tag, fill=(255, 255, 255, 255))
        return Image.alpha_composite(pil, over).convert("RGB")

    def render_bot(players, trails, bw_pt, hid):
        pil = court_bg.copy().convert("RGBA")
        over = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(over)
        for pts_w, team in trails:
            st = TEAM_STYLE[team]
            for k in range(len(pts_w) - 1):
                dr.line([w2m(*pts_w[k]), w2m(*pts_w[k + 1])], fill=(*st["fill"], int(115 * (k + 1) / len(pts_w))), width=4)
        nr = 16
        for p in sorted(players, key=lambda q: -q["wy"]):
            ish, st = (hid is not None and p["id"] == hid), TEAM_STYLE[p["team"]]
            mx, my = w2m(p["wx"], p["wy"])
            dr.ellipse([mx - nr + 2, my - nr + 2, mx + nr + 2, my + nr + 2], fill=(0, 0, 0, 90))
            if ish:
                dr.ellipse([mx - nr - 5, my - nr - 5, mx + nr + 5, my + nr + 5], outline=(*HANDLER_RING, 255), width=4)
            dr.ellipse([mx - nr, my - nr, mx + nr, my + nr], fill=(*st["fill"], 255), outline=(255, 255, 255, 255), width=2)
            nb = dr.textbbox((0, 0), p["short"], font=f_num)
            dr.text((mx - (nb[2] - nb[0]) / 2 - nb[0], my - (nb[3] - nb[1]) / 2 - nb[1]), p["short"], font=f_num, fill=(255, 255, 255, 255))
        bmx, bmy = w2m(*bw_pt)
        dr.ellipse([bmx - 7, bmy - 6, bmx + 9, bmy + 10], fill=(0, 0, 0, 105))
        dr.ellipse([bmx - 8, bmy - 8, bmx + 8, bmy + 8], fill=(*BALL_FILL, 255), outline=(*BALL_OUTLINE, 255), width=2)
        return Image.alpha_composite(pil, over).convert("RGB")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_mp4)), exist_ok=True)
    proc = subprocess.Popen([
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{COMP_W}x{COMP_H}", "-pix_fmt", "rgb24", "-r", "30", "-i", "-",
        "-c:v", "libx264", "-profile:v", "high", "-level", "4.2",
        "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        args.out_mp4
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    t0 = time.time()
    for fi30 in range(n30):
        rgb_base = cv2.resize(cv2.cvtColor(cv2.imread(interp_imgs[fi30]), cv2.COLOR_BGR2RGB), (PANEL_W, TOP_H), interpolation=cv2.INTER_AREA)
        pA, trA, pB, trB = [], [], [], []
        for did, td in rgb_tracks_30.items():
            if fi30 not in td:
                continue
            m = rgb_meta[did]
            x, y, w, h, wx, wy, _ = td[fi30]
            pA.append({"id": did, "team": m["team"], "tag": m["tag"], "short": m["short"],
                       "bx1": (x - cx1) * (PANEL_W / cw), "by1": (y - cy1) * (TOP_H / ch),
                       "bx2": (x + w - cx1) * (PANEL_W / cw), "by2": (y + h - cy1) * (TOP_H / ch), "wx": wx, "wy": wy})
            pts = [(td[k][4], td[k][5]) for k in range(max(0, fi30 - 15), fi30 + 1, 2) if k in td]
            if len(pts) >= 2:
                trA.append((pts, m["team"]))
        for did, td in lidar_tracks_30.items():
            if fi30 not in td:
                continue
            m = lidar_meta[did]
            x, y, w, h, wx, wy, zmax = td[fi30]
            jmp = (zmax - m["z_med"]) >= 0.25
            pB.append({"id": did, "team": m["team"], "tag": f"ID:{did} {zmax:.1f}m" if jmp else f"ID:{did}", "short": m["short"],
                       "bx1": (x - cx1) * (PANEL_W / cw), "by1": (y - cy1) * (TOP_H / ch),
                       "bx2": (x + w - cx1) * (PANEL_W / cw), "by2": (y + h - cy1) * (TOP_H / ch), "wx": wx, "wy": wy, "jumping": jmp})
            pts = [(td[k][4], td[k][5]) for k in range(max(0, fi30 - 15), fi30 + 1, 2) if k in td]
            if len(pts) >= 2:
                trB.append((pts, m["team"]))

        comp = Image.new("RGB", (COMP_W, COMP_H), (16, 22, 34))
        cdr = ImageDraw.Draw(comp)
        cdr.rectangle([0, 0, PANEL_W, HDR_H], fill=(24, 34, 58))
        cdr.rectangle([0, 0, 8, HDR_H], fill=(245, 158, 11))
        cdr.rectangle([PANEL_W + GAP_W, 0, COMP_W, HDR_H], fill=(14, 48, 38))
        cdr.rectangle([PANEL_W + GAP_W, 0, PANEL_W + GAP_W + 8, HDR_H], fill=(34, 211, 120))
        cdr.text((22, 16), "RGB-Only (YOLO11 + ByteTrack + 4-pt H)", font=f_hdr, fill=(240, 246, 255))
        cdr.text((PANEL_W + GAP_W + 22, 16), "LiDAR + RGB Fusion (No GT)", font=f_hdr, fill=(238, 255, 246))

        for xr, txt, bgc, bc, tc in [
            (PANEL_W - 14, f"IDF1: {args.idf1_rgb}", (68, 36, 20), (245, 158, 11), (254, 215, 130)),
            (COMP_W - 14, f"IDF1: {args.idf1_lidar}", (14, 72, 50), (34, 211, 120), (167, 243, 208)),
        ]:
            tb = cdr.textbbox((0, 0), txt, font=f_badge)
            x1 = xr - (tb[2] - tb[0]) - 24
            cdr.rounded_rectangle([x1, 11, xr, HDR_H - 11], radius=8, fill=bgc, outline=bc, width=2)
            cdr.text((x1 + 12 - tb[0], 11 + ((HDR_H - 22) - (tb[3] - tb[1])) / 2 - tb[1]), txt, font=f_badge, fill=tc)

        comp.paste(render_top(rgb_base, pA, (bu30[fi30], bv30[fi30]), hA[fi30], "homog", True), (0, HDR_H))
        comp.paste(render_bot(pA, trA, (bwxA[fi30], bwyA[fi30]), hA[fi30]), (0, HDR_H + TOP_H + DIV_H))
        comp.paste(render_top(rgb_base, pB, (bu30[fi30], bv30[fi30]), hB[fi30], "calib", False), (PANEL_W + GAP_W, HDR_H))
        comp.paste(render_bot(pB, trB, (bwxB[fi30], bwyB[fi30]), hB[fi30]), (PANEL_W + GAP_W, HDR_H + TOP_H + DIV_H))
        cdr.rectangle([0, HDR_H + TOP_H, PANEL_W, HDR_H + TOP_H + DIV_H], fill=(242, 242, 242))
        cdr.rectangle([PANEL_W + GAP_W, HDR_H + TOP_H, COMP_W, HDR_H + TOP_H + DIV_H], fill=(242, 242, 242))

        fy0 = COMP_H - FTR_H
        cdr.rectangle([0, fy0, PANEL_W, COMP_H], fill=(13, 20, 32))
        cdr.rectangle([PANEL_W + GAP_W, fy0, COMP_W, COMP_H], fill=(13, 20, 32))
        cumA = sum(1 for f0 in rgb_first_f30.values() if f0 <= fi30)
        cumB = sum(1 for f0 in lidar_first_f30.values() if f0 <= fi30)
        cdr.text((20, fy0 + 16), f"Active: {len(pA):2d}   |   Total IDs: {cumA:2d} (GT=10)   |   MOTA: {args.mota_rgb}   |   {fi30/30.0:04.1f}s",
                 font=f_ftr, fill=(252, 211, 130) if cumA > 14 else (232, 240, 250))
        cdr.text((PANEL_W + GAP_W + 20, fy0 + 16), f"Active: {len(pB):2d}   |   Total IDs: {cumB:2d} (GT=10)   |   MOTA: {args.mota_lidar}",
                 font=f_ftr, fill=(167, 243, 208))
        cred = "BasketLiDAR | arXiv:2508.15299"
        cb = cdr.textbbox((0, 0), cred, font=f_cred)
        bx1 = COMP_W - 14 - (cb[2] - cb[0]) - 26
        cdr.rounded_rectangle([bx1, fy0 + 9, COMP_W - 14, COMP_H - 9], radius=8, fill=(30, 41, 59), outline=(250, 204, 21), width=2)
        cdr.text((bx1 + 13 - cb[0], fy0 + 9 + ((FTR_H - 18) - (cb[3] - cb[1])) / 2 - cb[1]), cred, font=f_cred, fill=(250, 224, 102))

        proc.stdin.write(np.asarray(comp, dtype=np.uint8).tobytes())

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {err[-500:]}")
    print(f"Rendered {args.out_mp4} ({os.path.getsize(args.out_mp4)/1e6:.2f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
