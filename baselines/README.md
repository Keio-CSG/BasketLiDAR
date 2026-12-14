# BasketLiDAR Baselines & Evaluation Scripts

This directory provides reproducible, inference-only Python scripts for benchmarking **monocular RGB-only tracking** against **LiDAR-only** and **LiDAR + RGB Fusion** pipelines on BasketLiDAR, as well as extracting **3D LiDAR player analytics** (distance, sprint speed, standing height, and jump height).

## Scripts

| Script | Purpose |
|---|---|
| `rgb_homography_baseline.py` | Zero-calibration RGB-only pipeline: automatic white court-line detection -> 4-point court homography, YOLO11 + ByteTrack player tracking, and 2-tile high-resolution basketball detection + Viterbi tracking. |
| `eval_rgb_vs_lidar.py` | Apples-to-apples MOT evaluation (`Recall`, `Precision`, `MOTA`, `IDF1`, `IDSW`, `UniqIDs`) on the exact same active in-court players + 3D LiDAR physical analytics (`distance_m`, `p95_speed_mps`, `z_med_m`, `z_peak_m`, `jump_cm`). |
| `render_comparison.py` | Renders a 30 fps Full HD (1920x1080) side-by-side comparison video (RGB-Only vs. LiDAR + RGB Fusion) with optical-flow frame interpolation, perspective foot rings, ball-handler highlight, and synchronized 2D FIBA court maps. |

## Quick Start

```bash
# 1. Run the zero-calibration RGB-only baseline on a 4K scene
python baselines/rgb_homography_baseline.py \
  --img-dir /path/to/dataset/frames_img/near-end/camera3/day1_measurement3_scene_camera_frame_00754-01276 \
  --out-dir ./outputs/rgb_baseline \
  --weights yolo11l-seg.pt

# 2. Evaluate RGB-only vs. LiDAR-only vs. LiDAR+RGB Fusion (apples-to-apples)
python baselines/eval_rgb_vs_lidar.py \
  --img-dir /path/to/dataset/frames_img/near-end/camera3/day1_measurement3_scene_camera_frame_00754-01276 \
  --gt-json /path/to/dataset/gt_json/near_end/day1_measurement3_scene_camera_frame_00754-01276.json \
  --extrinsics /path/to/dataset/cam_extrinsics_20241127.json \
  --rgb-dir ./outputs/rgb_baseline \
  --lidar-det /path/to/lidar_detection/00754-01276.csv \
  --lidar-track /path/to/lidar_tracking/00754-01276.csv \
  --fusion-track /path/to/camfusion_tracking/00754-01276.csv \
  --out-json ./outputs/eval_summary.json

# 3. Render the 30 fps side-by-side comparison video (requires ffmpeg)
python baselines/render_comparison.py \
  --img-dir /path/to/dataset/frames_img/near-end/camera3/day1_measurement3_scene_camera_frame_00754-01276 \
  --rgb-dir ./outputs/rgb_baseline \
  --extrinsics /path/to/dataset/cam_extrinsics_20241127.json \
  --lidar-det /path/to/lidar_detection/00754-01276.csv \
  --fusion-track /path/to/camfusion_tracking/00754-01276.csv \
  --out-mp4 ./outputs/rgb_vs_lidar_30fps.mp4
```

## Reference Benchmark Results

### Single-Scene Head-to-Head (`day1_measurement3_scene_camera_frame_00754-01276`, 172 frames, 10 active players)

| Pipeline (Inference-Only, No GT) | Recall | Precision | MOTA | **IDF1** | IDSW | Track IDs (GT=10) |
|---|---:|---:|---:|---:|---:|---:|
| **RGB-Only** (YOLO11 + ByteTrack + 4-pt Homography) | 88.8% | 87.4% | 74.1% | **70.6%** | 33 | 22 |
| **LiDAR-Only** (BEV Detection + Tracking) | 96.5% | 95.3% | **90.8%** | **90.9%** | 16 | 14 |
| **LiDAR + RGB Fusion** (CamFusion) | 96.5% | 95.3% | **90.9%** | **94.0%** | **15** | **12** |

- Pure RGB 4-point court homography (estimated automatically from court white-line intersections without camera intrinsics/extrinsics) achieves **17.9 cm mean court-plane projection error** relative to 3D calibrated projection, yet monocular occlusions still cause frequent ID switches (33 IDSW in 17.2 s).
- Across the 8-scene `near_1-3` evaluation split (TrackEval point-based protocol), **LiDAR-Only** achieves **95.75% MOTA / 91.82% IDF1**, and **LiDAR + RGB Fusion** improves identity preservation to **93.02% IDF1** (95.67% MOTA).
