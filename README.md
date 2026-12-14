# BasketLiDAR: The First LiDAR–Camera Multimodal Dataset for Professional Basketball MOT

**BasketLiDAR** is a multimodal dataset pairing synchronized LiDAR point clouds with 4K RGB cameras in professional basketball scenes, designed for Multi-Object Tracking (MOT) and 3D sports analytics research.  
It includes synchronized data, baseline notebooks and CLI scripts, and standardized evaluation to facilitate reproducible experiments for **RGB-only**, **LiDAR-only**, and **LiDAR–camera fusion** tracking.

- **Paper (ACM MMSports '25):** https://doi.org/10.1145/3728423.3759401 | **arXiv:** https://arxiv.org/abs/2508.15299
- **Project Page:** https://keio-csg.github.io/BasketLiDAR/
- **Dataset (Hugging Face):** https://huggingface.co/datasets/keio-csg/BasketLiDAR



https://github.com/user-attachments/assets/18842489-45a4-4425-b5e1-3d443c3a5cb6




## Citation

If you use this dataset in your research, please cite our [paper](https://doi.org/10.1145/3728423.3759401):

```bibtex
@inproceedings{hayashi2025basketlidar,
  author    = {Hayashi, Ryunosuke and Torimi, Kohei and Nagata, Rokuto and Ikeda, Kazuma 
               and Sako, Ozora and Nakamura, Taichi and Tani, Masaki 
               and Aoki, Yoshimitsu and Yoshioka, Kentaro},
  title     = {BasketLiDAR: The First LiDAR-Camera Multimodal Dataset for Professional Basketball MOT},
  booktitle = {Proceedings of the 8th International ACM Workshop on Multimedia Content Analysis in Sports (MMSports '25)},
  year      = {2025},
  pages     = {78--86},
  doi       = {10.1145/3728423.3759401}
}
```

## Table of Contents
- [Data Visualization](#data-visualization)
- [RGB-Only vs. LiDAR Baselines & Benchmark](#rgb-only-vs-lidar-baselines--benchmark)
- [3D LiDAR Analytics Baseline](#3d-lidar-analytics-baseline)
- [Setup](#setup)
- [Datasets](#datasets)
  - [Downloads](#downloads)
  - [Folder Structure](#folder-structure)
- [LiDAR-based Tracking](#lidar-based-tracking)
- [Camera–Fusion Tracking](#camera-fusion-tracking)
- [License](#license)
- [Contact](#contact)

---

## Data Visualization
<!--※OPTIONAL: カメラ画像とLiDAR（BEVや点群）のタイリング映像・静止画を追加してください。  
推奨パス例:
- `assets/visualizations/tiled_demo.mp4`（GitHub のプレビュー対策として `tiled_demo.gif` を併用）
- `assets/visualizations/pc_overview_1.png`
- `assets/visualizations/pc_overview_2.png`

例（画像を追加した場合）:

![Tiled demo](assets/visualizations/tiled_demo.gif)
-->

![dataset preview](visualizations/Fig1_data.png)

---

## RGB-Only vs. LiDAR Baselines & Benchmark

BasketLiDAR enables direct apples-to-apples benchmarking of **monocular RGB-only pipelines** against **LiDAR-only** and **LiDAR + RGB Fusion** pipelines on identical professional basketball plays.

![RGB-only vs LiDAR+RGB Fusion comparison](visualizations/rgb_vs_lidar_comparison.jpg)

### 1. Inference-Only Head-to-Head (No GT, Same 10 Active Players)
Evaluated on `day1_measurement3_scene_camera_frame_00754-01276` (172 frames, 17.2 s, `camera3`) using the unified evaluation script [`baselines/eval_rgb_vs_lidar.py`](./baselines/eval_rgb_vs_lidar.py):

| Pipeline (Inference-Only, No GT) | Recall | Precision | MOTA | **IDF1** | IDSW | Track IDs (GT=10) | 3D Height (`z`) |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **RGB-Only** (YOLO11 + ByteTrack + 4-pt Homography) | 88.8% | 87.4% | 74.1% | **70.6%** | 33 | 22 | No (`z=0` plane) |
| **LiDAR-Only** (BEV Detection + Tracking) | 96.5% | 95.3% | **90.8%** | **90.9%** | 16 | 14 | Yes |
| **LiDAR + RGB Fusion** (CamFusion) | 96.5% | 95.3% | **90.9%** | **94.0%** | **15** | **12** | Yes |

**Key Takeaways:**
- Even with **zero camera calibration**, automatic white court-line detection + 4-point homography (`baselines/rgb_homography_baseline.py`) achieves **17.9 cm mean court-plane projection error** relative to full 3D calibration.
- However, monocular player occlusions still cause frequent track fragmentation (**33 ID switches**, splitting 10 players into **22 track IDs**, **70.6% IDF1**).
- Adding LiDAR eliminates perspective occlusions (**MOTA +16.7 pt**, **IDF1 +20.3 pt**), and fusing RGB appearance cues (CamFusion) further boosts identity consistency to **94.0% IDF1** (**+23.4 pt** over RGB-only).

### 2. Multi-Scene Summary (`near_1-3` Split, 8 Scenes, TrackEval Point-Based)

| Pipeline | HOTA (avg) | MOTA | **IDF1** | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| **LiDAR-Only** | 81.73% | 95.75% | 91.82% | 96.73% | 99.41% |
| **LiDAR + RGB Fusion** (CamFusion) | 81.75% | 95.67% | **93.02%** | 96.73% | 99.41% |

See [`baselines/README.md`](./baselines/README.md) for CLI commands to reproduce the RGB-only baseline, evaluation metrics, and 30 fps side-by-side comparison videos.

---

## 3D LiDAR Analytics Baseline

Because LiDAR tracks remain continuous across occlusions and directly measure 3D elevation (`z_max`), per-player physical metrics can be extracted directly from inference outputs without manual labeling (`baselines/eval_rgb_vs_lidar.py`):

| Player (Scene `00754-01276`, 17.2 s) | Tracked Frames | Distance | Sprint Speed (p95) | Standing `z_med` | Peak `z_peak` (Jump Δ) |
|---|---:|---:|---:|---:|---:|
| Player 1 (Wing) | 165 | **34.7 m** | 4.5 m/s | 1.89 m | 2.10 m (+21 cm) |
| Player 2 (Forward) | 173 | 31.4 m | 4.2 m/s | 1.88 m | **2.42 m (+53 cm)** |
| Player 3 (Guard) | 172 | 31.0 m | **5.1 m/s** | 1.75 m | 1.93 m (+18 cm) |
| Player 4 (Wing) | 171 | 30.2 m | 4.8 m/s | 1.74 m | 1.96 m (+22 cm) |
| Player 5 (Guard) | 171 | 27.8 m | 3.8 m/s | 1.65 m | 1.81 m (+17 cm) |
| Player 6 (Guard) | 156 | 26.6 m | 4.7 m/s | 1.74 m | 1.96 m (+22 cm) |
| Player 7 (Point Guard) | 150 | 26.5 m | 4.9 m/s | 1.70 m | 1.93 m (+23 cm) |
| Player 8 (Center) | 168 | 26.4 m | 3.7 m/s | 1.97 m | 2.17 m (+20 cm) |
| Player 9 (Guard) | 171 | 24.8 m | 4.0 m/s | 1.65 m | 2.00 m (+36 cm) |
| Player 10 (Center) | 171 | 23.2 m | 2.8 m/s | 1.98 m | 2.11 m (+13 cm) |

---

## Setup

We recommend using a **conda** environment.

### Linux / macOS / Git Bash

```bash
# Create and activate a fresh environment
conda create -n basketlidar python=3.11 -y
conda activate basketlidar

# Install dependencies (requirements.txt is provided at the project root)
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
conda create -n basketlidar python=3.11 -y
conda activate basketlidar

conda basketlidar update -f environment.yml
```

## Datasets

### Downloads

The BasketLiDAR dataset is hosted on **Hugging Face**:

- **Hugging Face Dataset:** https://huggingface.co/datasets/keio-csg/BasketLiDAR

Request access directly on the Hugging Face dataset page (research use only; requests are approved promptly). Once granted, you can download via the web UI or the Hugging Face CLI:

```bash
pip install -U huggingface_hub
huggingface-cli login
huggingface-cli download keio-csg/BasketLiDAR --repo-type dataset --local-dir ./dataset
```

> Downloading and usage imply agreement with the dataset terms of use.  
> Redistribution is not allowed without permission.

Expected directory layout:

```text
D:.
└─dataset
    ├─frames_img
    │  ├─far-end
    │  │  ├─camera1
    │  │  │  ├─day1_measurement3_scene_camera_frame_02524-02832
    │  │  │  ├─day1_measurement3_scene_camera_frame_03649-04042
    │  │  │  ├─day1_measurement3_scene_camera_frame_16273-16688
    |  |  |  ...
    │  │  ├─camera2
    │  │  │  ├─day1_measurement3_scene_camera_frame_02524-02832
    │  │  │  ├─day1_measurement3_scene_camera_frame_03649-04042
    │  │  │  ├─day1_measurement3_scene_camera_frame_07798-08274
    |  |  |  ...
    │  │  ├─camera3
    │  │  │  ├─day1_measurement3_scene_camera_frame_02524-02832
    │  │  │  ├─day1_measurement3_scene_camera_frame_03649-04042
    │  │  │  ├─day1_measurement3_scene_camera_frame_15075-15389
    |  |  |  ...
    │  │  └─lidar
    │  │      ├─day1_measurement3_scene_camera_frame_02524-02832
    │  │      ├─day1_measurement3_scene_camera_frame_03649-04042
    │  │      ├─day1_measurement3_scene_camera_frame_07798-08274
    |  |      ...
    │  └─near-end
    │      ├─camera1
    │      │  ├─day1_measurement1_scene_camera_frame_00523-01000
    │      │  ├─day1_measurement1_scene_camera_frame_02262-02493
    │      │  ├─day1_measurement1_scene_camera_frame_06815-07138
    |      |  ...
    │      ├─camera3
    │      │  ├─day1_measurement1_scene_camera_frame_00523-01000
    │      │  ├─day1_measurement1_scene_camera_frame_06815-07138
    │      │  ├─day1_measurement1_scene_camera_frame_02262-02493
    |      |  ...
    │      ├─lidar
    │      │  ├─day1_measurement1_scene_camera_frame_00523-01000
    │      │  ├─day1_measurement1_scene_camera_frame_02262-02493
    │      │  ├─day1_measurement1_scene_camera_frame_06815-07138
    |      |  ...
    │      └─camera2
    │          ├─day1_measurement1_scene_camera_frame_11757-12355
    │          ├─day1_measurement1_scene_camera_frame_06815-07138
    │          ├─day1_measurement1_scene_camera_frame_00523-01000
    |          ...
    ├─gt_json
    │  ├─near_end
    │  └─far_end
    ├─pointcloud
    └─lidar_extrinsics
```

<!-- ※TODO: 必要であれば、実際の `tree` 出力に置き換えてください。-->
---

## LiDAR-based Tracking



https://github.com/user-attachments/assets/a8ea9b18-ffb7-4376-95dc-6ddfc8811371



This section describes the LiDAR-based tracking pipeline included in the BasketLiDAR dataset.  
It consists of two major steps, both implemented as Jupyter notebooks.

### 1. From raw LiDAR data to BEV detections

The notebook **`pointcloud_to_BEV-detection.ipynb`** demonstrates how to process raw `.lvx2` point cloud files into a bird’s-eye-view (BEV) representation and generate object detection labels.  
This includes:
- Reading `.lvx2` point cloud data  
- Converting point clouds into BEV maps  
- Applying detection models to produce labeled bounding boxes  

If you need more information about the `.lvx2` file structure, please refer to the **official LVX2 format specification** (https://terra-1-g.djicdn.com/65c028cd298f4669a7f0e40e50ba1131/LVX2%20Specifications.pdf).  

### 2. From BEV detections to tracking results

The notebook **`BEV-detection_to_track.ipynb`** takes the detection labels generated in the previous step as input and produces multi-object tracking results.  
This step links detections across frames to maintain object identities over time.  
A detailed step-by-step manual for the tracking configuration and evaluation will be added in future updates.

---

## Camera–Fusion Tracking

<!-- ※OPTIONAL: 融合トラッキング結果の動画やGIFを `assets/visualizations/cam_fusion_demo.mp4` として追加してください。-->

The notebook **`camfusion_postprocess.ipynb`** demonstrates how to perform tracking-by-fusion using both LiDAR and camera information.  
This post-processing step refines LiDAR-based tracks by incorporating visual cues from synchronized RGB frames, improving object continuity and identity preservation.  
As with the LiDAR-based pipeline, a more detailed explanation and reproducibility guide will be released progressively.


## License
 <!-- ※TODO: 正式なライセンスを明記（例: Code: MIT / Data: Custom Research License）-->

### Code License

All source code in this repository is released under the **MIT License**.  
See the [LICENSE](./LICENSE) file for details.

### Dataset License

The dataset (including LiDAR point clouds, camera images, and annotations)  
is released **for research and educational purposes only** under the following terms:

- Redistribution, rehosting, or public sharing of the dataset, in whole or in part, is **strictly prohibited** without explicit permission from the authors.  
- You may use the dataset internally for **non-commercial research** and **academic publications**.  
- When publishing results based on this dataset, please **cite the corresponding paper** once it becomes available.

> **Summary:**  
> - ✅ Code → MIT License  
> - 🚫 Data → Research use only / Redistribution prohibited

---

## Contact
Questions, requests, or collaborations are welcome.

- Project Page: https://keio-csg.github.io/BasketLiDAR/
- Dataset (Hugging Face): https://huggingface.co/datasets/keio-csg/BasketLiDAR
- Email: **hayashi.ryu430@keio.jp**  
- Issues: Please open a GitHub issue with a clear title and description.
