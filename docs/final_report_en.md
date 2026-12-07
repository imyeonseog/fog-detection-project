# FogDet Unified Experimental Report (English Edition)
## Defog-Based Object Detection & Multi-Object Tracking Pipeline: Integrated Evaluation of Zero-Shot COCO (Track A) and Custom-Labeled Warehouse Objects (Track B)

- **Project**: Robot Vision & AI Perception — Perception Pipeline Verification in Foggy Cold-Storage Environments
- **Dataset**: Cold-storage synthetic fog RGB-D sequences (`scene_01`–`08`, `scene_10`: 9 folders / 8,194 RGB-D pairs; corresponding to the 7 core student-release scenarios `S01`–`S07`)
- **Evaluated Defog Conditions (6)**: `identity` (baseline), `clahe`, `dcp` (Guided Filter), **`dcp_clahe` (`DCP → CLAHE` serial combo)**, **`clahe_dcp` (`CLAHE → DCP` reverse combo)**, `learned` (`ResidualDehazeNet`)
- **Detection & Tracking Stack**: `YOLOv8n` (`conf=0.25`, `imgsz=640`, 3-seed repeats `42, 43, 44`) + `SORT` / `ByteTrack`
- **Compute Environment**: Python 3.11 · PyTorch 2.6 · NVIDIA GeForce RTX 4060

---

## 1. Project Background, Problem Statement & Objectives

### 1.1 Background & Problem Statement
In cold-storage logistics warehouses, temperature differentials around entry doors generate persistent condensation and dense fog. Physically, atmospheric scattering **washes out local image contrast and erodes object edges into uniform white airlight**, triggering a cascading failure across the robotic perception stack:
- **Detection Degradation**: Weakened edges and lowered confidence scores sharply increase missed detections (FN); white objects such as styrofoam iceboxes nearly vanish against white fog.
- **Tracking Fragmentation**: Fluctuating frame-to-frame confidence scores break active trajectories and cause missed associations in multi-object tracking (MOT).
- **Closed-Set Vocabulary Gap**: Standard COCO-pretrained detectors lack cold-storage logistics classes (vacuum-packed meat, styrofoam cooler boxes), resulting in `0%` zero-shot recall even after perfect dehazing.

### 1.2 Core Project Objectives
Rather than inventing a new neural network architecture, this project aims to **engineer a modular, reproducible perception pipeline (`Defog → Detection → Tracking → Quantitative Evaluation`) and rigorously verify whether front-end dehazing genuinely improves downstream robotic perception—and at what operational cost**.

1. **Objective 1 — Standardized Modular Pipeline**: Build a strict interface contract (`BGR uint8` frames, COCO JSON detections, MOT tracks) enabling drop-in replacement across four dehazing conditions (`identity`, `clahe`, `dcp`, `learned`).
2. **Objective 2 — Controlled Two-Track Quantitative Verification**: Holding detector weights and confidence thresholds (`conf=0.25`) strictly fixed, measure the true impact of dehazing on both **Track A (Zero-Shot COCO + MOT)** and **Track B (Custom Subset-Labeled Warehouse Logistics)** via `mAP@50`, `mAP@50-95`, `MOTA`, `IDF1`, and `HOTA`.
3. **Objective 3 — Practical Deployment Guidelines**: Quantify the relationship between perceptual restoration (`PSNR`/`SSIM`) and detection (`mAP`), clear-weather over-dehazing penalties, and throughput overhead (`FPS`) to derive a practical **Fog-Aware Adaptive Gating** deployment strategy.

### 1.3 Research Questions
- **RQ1 (Detection Gain)**: To what extent does dehazing improve detection recall (`mAP@50`) and bounding-box localization precision (`mAP@50-95`)?
- **RQ2 (Tracking & Domain Shift)**: Does pairing dehazing with `ByteTrack` two-stage association boost `MOTA`/`HOTA`, and how do physics-based vs. learned dehazers behave under domain shift?
- **RQ3 (Quality, Speed & Clear-Input Trade-offs)**: Does higher `PSNR`/`SSIM` guarantee higher `mAP`, and what are the latency (`FPS`) and clear-weather side effects?

---

## Executive Summary

In cold-storage warehouse environments, dense fog causes severe atmospheric scattering that washes out image contrast and blurs object boundaries. Consequently, object detectors suffer from missed detections (high FN) and degraded confidence scores, which in turn trigger premature track termination in multi-object tracking (MOT). In this report, we present a unified evaluation of a modular **Defog → Detection → Tracking** pipeline comparing four plug-and-play dehazing blocks (`identity`, `clahe`, `dcp`, `learned`) across **two complementary detection tracks**: **Track A (Pretrained COCO Zero-Shot + MOT)** and **Track B (Custom Subset-Labeled Cold-Storage Logistics Fine-Tuning)**.

### Four Core Quantitative Findings
1. **Track A — Pretrained COCO Detection & Tracking (`scene_10` / `S07` Warehouse Entry)**:
   - Under heavy fog, **`DCP (Guided Filter)`** improved `mAP@50` from **`14.81% → 22.88%` (`+8.07 pp`)** and `mAP@50-95` from **`9.77% → 18.19%` (`+8.42 pp`)**, outperforming all other conditions on unseen warehouse-entry imagery.
   - For person tracking, switching from `SORT` to `ByteTrack` alone boosted `MOTA` by `+11.37 pp` (`36.36% → 47.73%`) on raw foggy video, while **`DCP + ByteTrack` achieved the highest overall `HOTA` of `55.30%`** (`+15.79 pp` over `identity + SORT`).
2. **Track B — Custom-Labeled `meat` & `icebox` Detection (Held-Out `scene_03` & `scene_06`)**:
   - Because vacuum-packed `meat` and styrofoam `icebox` objects are absent from COCO's 80 classes (yielding `0%` zero-shot recall), we curated a strictly scene-disjoint 220-frame labeled dataset (`120` Train frames on `scene_01, 02, 04, 05`; `80` logistics Test frames on `scene_03, 06` + `20` entry frames) and fine-tuned `YOLOv8n`.
   - On held-out heavy-fog test scenes, **`Learned (ResidualDehazeNet)` reached `48.30% mAP@50` (`+19.65 pp`, `16.7 FPS`)** and **`DCP` reached `48.15% mAP@50` (`+19.50 pp`, `8.7 FPS`)** over the `28.65%` baseline. Most notably, white styrofoam `icebox` AP—which collapsed from `73.06%` to `14.29%` in white fog—rebounded to **`53.10%` (`+38.81 pp`) with `DCP`** and **`51.80%` (`+37.51 pp`) with `Learned`**.
3. **Discrepancy Between Image Restoration (`PSNR`/`SSIM`) and Detection (`mAP`) Across Domains**:
   - In the unseen domain (`scene_10`, Track A), `DCP` ranked last in `PSNR` (`12.93 dB`) due to dark over-correction on metallic doors yet ranked **#1 in `mAP@50` (`22.88%`)**, confirming that perceptual restoration metrics do not directly predict downstream detection performance (*From Fog to Failure*, arXiv:2502.02027). Conversely, when evaluated in-domain (Track B), `Learned` simultaneously led in `mAP@50` (`48.30%`), `PSNR` (`21.35 dB`), and speed (`2×` faster than `DCP`).
4. **Consistent Degradation on Clear Images & Latency Overhead → Necessity of Adaptive Gating**:
   - Applying dehazing to clear (fog-free) images degraded Track B `mAP@50` across **all three methods (`-3.84` to `-8.16 pp`)** while reducing throughput from `151–203 FPS` to `6.9–56.8 FPS`. Real-world robotic perception must therefore incorporate **fog-aware adaptive gating**, activating dehazing only when dense fog is detected.

![FogDet 1-Page Executive Summary](fogdet_summary_onepage.png)

---

## 2. Pipeline Architecture & Dataset Inspection (Stage 1)

### 2.1 Rationale for the Two-Track Architecture

All four dehazing modules share an identical interface contract (`BGR uint8 (H, W, 3) → BGR uint8 (H, W, 3)`). Downstream evaluation splits into two tracks to isolate **preprocessing efficacy on standard classes** from **domain-specific cold-storage logistics recognition**:

```text
[Input: Cold-Storage Foggy RGB-D Sequences]
        │
        ▼
[Shared Stage 1: Modular Defog Preprocessing (4 Swappable Conditions)]
  ├─ 1. identity : Raw foggy input without preprocessing (Baseline)
  ├─ 2. clahe    : Local contrast enhancement on LAB luminance (clipLimit=2.0, 8×8)
  ├─ 3. dcp      : Dark Channel Prior + Guided Filter edge refinement (patch=15, ω=0.95, r=40)
  └─ 4. learned  : Lightweight ResidualDehazeNet (trained strictly on Train scenes)
        │
        ├──────────────────────────────────────────────┐
        ▼                                              ▼
[Track A: Pretrained COCO Zero-Shot + MOT]      [Track B: Custom-Labeled Warehouse Fine-Tuning]
 • Test Scene: scene_10 (S07 Warehouse Entry)    • Train Scenes: scene_01, 02, 04, 05 (120 imgs)
 • Classes: person, chair, laptop                • Held-Out Test: scene_03 (meat), scene_06 (icebox)
 • Extensions: SORT vs ByteTrack, Fog-Level      • Classes: meat (vacuum-packed), icebox (styrofoam)
               Sweep, Depth-Stratified Recall    • Goal: Overcome zero-shot vocabulary gap
```

### 2.2 Quantitative Dataset Inspection & Scene-Disjoint Split (`configs/scene_split.yaml`)

All sequences are captured at `1280×720` (~`30 fps`) with 1:1 RGB–Depth index alignment (`rgb/000001.png` ↔ `depth/000001.npy`) and maximum header timestamp delta `≤ 0.011 ms`. Specular metallic shelving and textureless cold-room walls leave `41%–53%` of stereo depth pixels invalid (`0`). To prevent adjacent-frame leakage, **Train, Validation, and Test splits are strictly partitioned at the scene level**.

| Folder | Student ID | Scenario Description | Frames | Resolution / FPS | Max Sync Δt | Valid Depth | Fog Level | Assigned Split |
|---|---|---|---:|---|---:|---:|:---:|---|
| `scene_01` | `S01` | Multi-meat · Static camera | 1,054 | 1280×720 / 29.97 | 0.002 ms | 47.87% | heavy | **Train** (Defog + Track B) |
| `scene_02` | `S02` | Single-meat · Static camera | 1,069 | 1280×720 / 30.00 | 0.003 ms | 56.45% | heavy | **Train** (Defog + Track B) |
| `scene_03` | `S03` | Single-meat · Moving camera | 934 | 1280×720 / 29.91 | 0.002 ms | 58.44% | heavy | **Track B Test** (Held-out) |
| `scene_04` | `S04` | Multi-meat · Moving camera | 1,062 | 1280×720 / 29.86 | 0.002 ms | 48.55% | heavy | **Train** (Defog + Track B) |
| `scene_05` | `S05` | Icebox · Static camera | 1,057 | 1280×720 / 29.80 | 0.002 ms | 47.30% | heavy | **Train** (Defog + Track B) |
| `scene_06` | `S06` | Icebox · Moving camera | 992 | 1280×720 / 30.00 | 0.002 ms | 49.22% | heavy | **Track B Test** (Held-out) |
| `scene_10` | `S07` | Warehouse entry (30s full) | 860 | 1280×720 / 29.97 | 0.011 ms | 55.05% | heavy | **Track A Test** (COCO + MOT) |
| `scene_07` | *(Omitted)* | Warehouse entry (20s clip) | 648 | 1280×720 / 29.86 | 0.002 ms | 50.59% | heavy | Inspected (no clear pair) |
| `scene_08` | *(Omitted)* | Warehouse entry (20s clip) | 518 | 1280×720 / 30.00 | 0.002 ms | 53.28% | heavy | Inspected (no clear pair) |

> **Evaluation Transparency Note**: All primary benchmark inferences run strictly on **heavy-fog (`rgb/`)** inputs. Pre-synthesis clear reference videos (`no_fog`) are never mixed into primary inference; they are isolated solely for (1) full-reference `PSNR`/`SSIM` scoring, (2) clear-weather negative-impact control rows, and (3) clean reference bounding-box annotation.

---

## 3. Track A Results — Pretrained COCO Detection & Tracking (`scene_10` / `S07`)

### 3.1 Controlled Experimental Setup
- **Evaluation Sequence**: Held-out `scene_10` (`S07` warehouse entry), `215` frames sampled uniformly (`stride=4`).
- **Fixed Detector**: Off-the-shelf `yolov8n.pt`, `conf=0.25`, `imgsz=640`, target classes `[0: person, 56: chair, 63: laptop]`.
- **Reference GT**: Temporally consistent reference annotations generated via a high-capacity teacher (`yolov8m.pt`, `conf=0.40`) + `ByteTrack` on clean reference frames.
- **Learned Dehazer**: `ResidualDehazeNet` trained for 20 epochs exclusively on `scene_01, 02, 04, 05` (`709` pairs; `scene_10` represents an unseen out-of-distribution scene).

### 3.2 Main Detection & Runtime Comparison (Mean ± Std over 3 Seeds)

| Dehazing Condition | Input Regime | mAP@50 (%) | ΔmAP@50 | mAP@50-95 (%) | ΔmAP@50-95 | Detections | PSNR (dB) | SSIM | Defog Latency | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `identity` (Baseline) | **Heavy Fog** | 14.81 ± 0.00 | Baseline | 9.77 ± 0.00 | Baseline | 27 | 15.59 | 0.7420 | 0.0 ms | **151.6** |
| `CLAHE` | **Heavy Fog** | 16.98 ± 0.00 | +2.17 pp | 12.62 ± 0.00 | +2.85 pp | 32 | 17.35 | 0.7734 | 32.8 ms | 30.8 |
| **`DCP (Guided Filter)`** | **Heavy Fog** | **22.88 ± 0.00** | **+8.07 pp** | **18.19 ± 0.00** | **+8.42 pp** | **51** | 12.93 | 0.5858 | 152.2 ms | 6.9 |
| `Learned (ResidualDehazeNet)` | **Heavy Fog** | 17.57 ± 0.00 | +2.76 pp | 11.32 ± 0.00 | +1.55 pp | 46 | **21.59** | **0.7840** | 78.5 ms | 10.0 |
| `identity` (Baseline) | Clear (Control) | 17.34 ± 0.00 | Baseline | 13.92 ± 0.00 | Baseline | 37 | — | — | 0.0 ms | 151.8 |
| `CLAHE` | Clear (Control) | 15.37 ± 0.00 | **-1.97 pp** | 12.55 ± 0.00 | -1.37 pp | 44 | — | — | 48.1 ms | 19.9 |
| `DCP (Guided Filter)` | Clear (Control) | 18.24 ± 0.00 | +0.90 pp | 15.08 ± 0.00 | +1.16 pp | 44 | — | — | 114.9 ms | 8.1 |
| `Learned (ResidualDehazeNet)` | Clear (Control) | 26.25 ± 0.00 | +8.91 pp | 20.62 ± 0.00 | +6.70 pp | 51 | — | — | 81.2 ms | 8.6 |

> **Table Notes**: (1) Fixed-weight inference on identical inputs is deterministic (`± 0.00` mAP std); 3-seed repeats verify execution determinism and FPS stability. (2) On the dimly lit `scene_10` warehouse-entry Clear control, contrast/brightness stretching by `Learned` and `DCP` acted partially as low-light enhancement (while `CLAHE` still dropped `-1.97 pp`); under uniform lighting in Track B, all three dehazers degraded clear-image accuracy consistently (`-3.84` to `-8.16 pp`).

![Defog Restoration and Guided Filter Halo Comparison](figures/fig1_defog_comparison.png)

![Same-Frame Detection Comparison Across 4 Conditions](figures/fig2_detection_comparison.png)

### 3.3 Sensitivity Across Fog Density Levels (`Clear` → `Light` → `Medium` → `Heavy`)

Evaluated across `80` multi-density quad-view frames of `scene_10`, raw `identity` localization accuracy (`mAP@50-95`) deteriorated steadily from **`31.2% → 30.2% → 25.3% → 23.1%` (`-8.1 pp`)** as fog thickened. Under Heavy Fog, `DCP` (`30.9%`), `Learned` (`28.4%`), and `CLAHE` (`27.9%`) preserved boundary precision by `+4.8` to `+7.8 pp`.

| Dehazing Condition | Clear (`mAP@50 / 50-95`) | Light (`mAP@50 / 50-95`) | Medium (`mAP@50 / 50-95`) | Heavy (`mAP@50 / 50-95`) |
|---|---:|---:|---:|---:|
| `identity` (Baseline) | 36.9% / 31.2% | 39.8% / 30.2% | 33.9% / 25.3% | 34.2% / 23.1% |
| `CLAHE` | 36.3% / 29.6% | 37.9% / 30.0% | **40.1% / 32.6%** | 37.6% / 27.9% |
| **`DCP (Guided Filter)`** | **40.6% / 34.4%** | 37.6% / 28.7% | 37.6% / 29.8% | **40.0% / 30.9%** |
| `Learned (ResidualDehazeNet)` | 37.9% / 29.5% | **40.6% / 32.7%** | 39.6% / 30.2% | 36.9% / 28.4% |

![Fog Density Sweep mAP Curves](figures/fig3_fog_level_map.png)

### 3.4 Extension: Multi-Object Tracking (`SORT` vs `ByteTrack`) & Depth-Stratified Recall

| Dehazing Condition | Tracker | MOTA (%) | IDF1 (%) | HOTA (%) | IDSW | FP | FN (Missed) |
|---|---|---:|---:|---:|---:|---:|---:|
| `identity` (Baseline) | `SORT` | 36.36 | 56.25 | 39.51 | 0 | 2 | 26 |
| `identity` (Baseline) | **`ByteTrack`** | **47.73** | **69.33** | 48.94 | 0 | 5 | **18** |
| `CLAHE` | `SORT` | 40.91 | 61.76 | 47.24 | 0 | 3 | 23 |
| `CLAHE` | `ByteTrack` | 36.36 | 63.16 | 50.87 | 0 | 8 | 20 |
| `DCP (Guided Filter)` | `SORT` | 45.45 | 63.64 | 53.03 | 0 | **1** | 23 |
| **`DCP (Guided Filter)`** | **`ByteTrack`** | 40.91 | 64.86 | **55.30** | 0 | 6 | 20 |
| `Learned (ResidualDehazeNet)` | `SORT` | 38.64 | 60.87 | 46.28 | 0 | 4 | 23 |
| `Learned (ResidualDehazeNet)` | `ByteTrack` *(Failure Case)* | **9.09** | 55.56 | 44.60 | 0 | **21** | 19 |

- **Benefit & Pitfall of Two-Stage Low-Confidence Association**: On unprocessed fog (`identity`), `ByteTrack` recovered fog-attenuated low-score detections, cutting `FN` from `26 → 18` and raising `MOTA` by `+11.37 pp` and `IDF1` by `+13.08 pp`. Combining **`DCP + ByteTrack` yielded the best overall `HOTA` (`55.30%`)**. However, when `Learned` introduced low-confidence false positives on the unseen `scene_10` background, `ByteTrack`'s second-stage association latched onto `21` FPs, collapsing `MOTA` to `9.09%`.
- **Depth-Stratified Analysis (`depth > 0` mean valid ratio `55.06%`)**: For near-range objects (`< 2.5 m`, `N=48`), `Recall@0.5` improved from `41.67% (identity) → 47.92% (CLAHE) → 50.00% (Learned) → 52.08% (DCP, +10.41 pp)`. Far-range (`≥ 2.5 m`) contained `N=0` valid GT depth samples due to stereo depth dropouts on distant reflective structures.

---

## 4. Track B Results — Custom-Labeled Warehouse Detection (`meat` & `icebox`)

### 4.1 Scene-Disjoint Subset Labeling & Fine-Tuning Protocol (`configs/labeling_manifest.yaml`)
Because vacuum-packed `meat` and styrofoam `icebox` classes do not exist in COCO, pretrained `yolov8n.pt` produces zero detections across `scene_01`–`06` regardless of dehazing quality. Following Option 1 of the project manual, we built a **220-frame scene-disjoint labeled dataset** ([labeling_manifest.csv](labeling_manifest.csv)) verified via a custom local web reviewer (`scripts/label_reviewer.py`):

- **Target Classes**: `0: meat` (vacuum-packed meat), `1: icebox` (white styrofoam cooler box), `2: person` (warehouse worker).
- **Leakage-Free Scene Partition**:
  - **Train (`120` frames)**: `scene_01` (25), `scene_02` (25), `scene_04` (40), `scene_05` (30) → used once to fine-tune `yolov8n` for 40 epochs.
  - **Held-Out Test (`80` logistics frames + `20` entry frames)**: `scene_03` (moving meat, 40 frames) + `scene_06` (moving icebox, 40 frames), evaluated with frozen detector weights (`conf=0.25`) across all 4 dehazing conditions × 3 seeds.

### 4.2 Track B Main Results: Held-Out Test (`scene_03` + `scene_06`) `meat` & `icebox` Comparison

> The table below reports `pycocotools` metrics for the target logistics classes (`meat` + `icebox`) on held-out `scene_03` + `scene_06`. (Note: 3-class macro averages including `person` exhibit the exact same ranking and `+68.6%` relative gain: `identity 19.10% → CLAHE 25.03% → DCP 32.10% → Learned 32.20%`.)

| Dehazing Condition | Input Regime | Meat+Icebox mAP@50 | ΔmAP@50 | Meat+Icebox mAP@50-95 | Meat mAP@50 | Icebox mAP@50 | PSNR (dB) | SSIM | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `identity` (Baseline) | **Heavy Fog** | 28.65% | Baseline | 22.02% | 43.01% | 14.29% | 15.25 | 0.7298 | **203.5** |
| `CLAHE` | **Heavy Fog** | 37.54% | +8.89 pp | 31.18% | 39.40% | 35.68% | 16.46 | 0.7628 | 56.8 |
| **`DCP (Guided Filter)`** | **Heavy Fog** | **48.15%** | **+19.50 pp** | **36.40%** | 43.21% | **53.10%** | 12.40 | 0.5656 | 8.7 |
| **`Learned (ResidualDehazeNet)`** | **Heavy Fog** | **48.30%** | **+19.65 pp** | 35.92% | **44.81%** | **51.80%** | **21.35** | **0.7814** | **16.7** |
| `identity` (Baseline) | Clear (Control) | **60.23%** | Baseline | **48.33%** | **47.39%** | **73.06%** | — | — | 128.9 |
| `CLAHE` | Clear (Control) | 52.07% | **-8.16 pp** | 42.66% | 32.94% | 71.19% | — | — | 53.9 |
| `DCP (Guided Filter)` | Clear (Control) | 56.39% | **-3.84 pp** | 44.49% | 43.86% | 68.92% | — | — | 8.0 |
| `Learned (ResidualDehazeNet)` | Clear (Control) | 55.18% | **-5.05 pp** | 42.22% | 41.64% | 68.72% | — | — | 17.5 |

![Track B 4-Condition Comparison on Held-Out Meat and Icebox Scenes](figures/custom_warehouse_4cond_comparison.png)

![Progressive Loss of Meat Detections Across Fog Levels](figures/custom_meat_s01_fog_levels.png)

### 4.3 Key Insights from Track B
1. **Extreme Vulnerability & Recovery of White Objects (`icebox`) in White Fog**: Dark-reddish `meat` retained partial contrast against white fog (`47.39%` clear → `43.01%` heavy fog), whereas white styrofoam `icebox` blended into atmospheric airlight $A$, **collapsing from `73.06%` to `14.29%`**. Removing scattering via **`DCP` (`53.10%`, `+38.81 pp`)** or **`Learned` (`51.80%`, `+37.51 pp`)** dramatically restored missed boxes (`conf=0.91`).
2. **In-Domain Advantage of `Learned` Dehazing**: When evaluated within the cold-storage shelving domain (`scene_03, 06`), `ResidualDehazeNet` achieved **#1 `mAP@50` (`48.30%`), #1 `PSNR` (`21.35 dB`), and `16.7 FPS`** (nearly `2×` faster than `DCP` at `8.7 FPS`).

---

## 5. Extended Study (Feedback Follow-Up): `DCP + CLAHE` Serial Combination, Order Ablation & Video Verification

To mitigate `DCP`'s severe over-darkening on dark metallic doors and shelving, we cascaded `DCP` and `CLAHE` (`clip=1.8`) and evaluated **both ordering directions (`DCP → CLAHE` vs. `CLAHE → DCP`)** across Track A and Track B, accompanied by two 2×2 side-by-side H.264 comparison videos (`docs/videos/`).

| Defog Condition | Track A `mAP@50` / `50-95` | Track A `Person` @50 | `ByteTrack` HOTA / MOTA | Track B `Meat+Icebox` @50 | `Meat` @50 | `Icebox` @50 | Mean Luma (`L`) | Track B PSNR | Track B FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `identity` (Baseline) | 14.81% / 9.77% | 44.43% | 48.94% / 47.73% | 28.81% | 43.05% | 14.56% | 143.1 | 15.18 dB | **203.5** |
| `CLAHE` Only | 16.98% / 12.62% | 50.93% | 50.87% / 36.36% | 38.22% | 40.33% | 36.11% | 138.8 | 16.25 dB | 56.8 |
| `DCP` Only | 22.88% / 18.19% | 53.80% | 55.30% / 40.91% | **49.73%** | **46.26%** | 53.19% | 46.4 *(dark)* | 12.27 dB | 8.7 |
| **`DCP → CLAHE`** | 19.04% / 15.05% | 42.27% | 50.67% / 22.73% | 45.05% | 35.96% | **54.39% (#1)** | **71.8 (+55%)** | **15.63 dB** | 9.7 |
| **`CLAHE → DCP`** | **23.10% / 19.25% (#1)** | **54.46% (#1)** | **57.70% / 47.73% (#1)** | 45.10% | 35.87% | 54.33% | 54.5 | 13.16 dB | 9.9 |
| `Learned` (`ResDehaze`) | 17.57% / 11.32% | 52.70% | 44.60% / 9.09% | 49.13% | 45.93% | 52.33% | 102.8 | **21.29 dB** | 16.7 |

![DCP+CLAHE Serial Combination and Order Comparison](figures/fig_combo_dcp_clahe.png)

### Three Key Findings from Combination & Order Ablation
1. **`DCP → CLAHE` Resolves Over-Darkening & Sets Peak White-Icebox AP (`54.39%`)**: Applying `CLAHE` after `DCP` lifted mean scene luminance by **`+54.7%` (`46.4 → 71.8`)** and `PSNR` by **`+3.36 dB` (`12.27 → 15.63 dB`)**, achieving the **highest white-icebox accuracy across all methods (`54.39%`, `+39.83 pp`)**.
2. **Non-Commutative Ordering — `CLAHE → DCP` Sets New Track A Records Across Detection, MOT & Depth**: When `CLAHE` runs last (`DCP → CLAHE`), local histogram stretching amplifies dark metallic door noise (`ByteTrack FP=14`). Reversing the order (`CLAHE → DCP`) pre-normalizes luminance while letting `DCP + Guided Filter` smooth high-frequency noise at the final stage—achieving **all-time best Track A `mAP@50` (`23.10%`), `mAP@50-95` (`19.25%`), `ByteTrack HOTA` (`57.70%`, `FP=4`), and Near-Range Depth Recall (`54.17%`)**.
3. **Specular Texture Over-Enhancement on `meat` & Double Penalty on Clear Frames (`-10.6 pp`)**: Cascading both contrast operators over-accentuates plastic wrap reflections on `meat` (`35.96%` vs. `46.26%` single `DCP`) and doubles clear-frame degradation (`-10.2` to `-10.6 pp`), reinforcing the necessity of **fog-aware adaptive gating**.
- **Video Deliverables**: `docs/videos/demo_s07_person_tracking_4way.mp4`, `docs/videos/demo_warehouse_meat_icebox_4way.mp4`, and `docs/videos/demo_videos_player.html`.

### 5.2 Two-Track Labeling Expansion — Additional Warehouse Frames vs. Open-License Web Images

To evaluate dataset-scaling strategies for Track B (`meat`, `icebox`) while keeping the held-out Test scenes (`scene_03`, `scene_06`, 100 frames) strictly identical, we trained two expanded 40-epoch `YOLOv8n` models using visually audited labels (`scripts/audit_and_curate_v2_labels.py`):
- **Direction 1 (`v2_orig`, 302 train images):** Added **182 audited frames (1,222 boxes)** sampled strictly from train scenes (`scene_01, 02, 04, 05`), removing 18 empty `scene_04` frames.
- **Direction 1+2 (`v2_orig+web`, 341 train images):** Collected 160 open-license Wikimedia Commons images (`CC0`/`PD`/`CC-BY`, logged in `attribution.csv`), visually filtered out unrelated matches (insects, buildings, cooked meals), and added **39 cleanly boxed web images (`23 meat`, `16 icebox`, 69 boxes)**.

| Heavy Fog Condition | v1 Baseline (120)<br>`mAP@50 (Meat / Icebox)` | Dir 1: `v2_orig` (302)<br>`mAP@50 (Meat / Icebox)` | Dir 1+2: `v2_orig+web` (341)<br>`mAP@50 (Meat / Icebox)` |
|---|---:|---:|---:|
| `identity` (Raw Fog) | 28.65% (`43.01` / `14.29`) | **38.48% (+9.83 pp)** (`42.71` / **`34.25`**) | 29.10% (**`45.19`** / `13.02`) |
| `CLAHE` | 37.54% (`39.40` / `35.68`) | **47.34% (+9.80 pp)** (`44.60` / **`50.08`**) | 43.94% (**`47.47`** / `40.41`) |
| **`DCP (Guided)`** | 48.15% (`43.21` / `53.10`) | **50.29% (+2.14 pp, #1)** (`44.46` / **`56.12`**) | 49.91% (**`45.13`** / `54.69`) |
| **`Learned (ResDehaze)`** | 48.30% (`44.81` / `51.80`) | **49.29% (+0.99 pp)** (`45.46` / **`53.12`**) | 48.35% (**`50.26` #1** / `46.44`) |

![Two-Track Labeling Expansion Comparison](figures/fig_labeling_twotrack_comparison.png)

1. **In-Domain Warehouse Expansion (`v2_orig`) Wins Overall**: Improves every single condition, pushing **`DCP` to `50.29%`** (first Track B model above 50%, `icebox 56.12%`) and lifting raw-fog `identity` by **`+9.83 pp`**, while dramatically reducing clear-frame preprocessing drops (`Clear Learned 61.49%`).
2. **Class-Specific Domain Shift from Web Images (`v2_orig+web`)**: Web imagery consistently boosts texture-rich **`meat` across all 4 conditions (peaking at `50.26%` under `Learned`, #1 overall)**, whereas shape/scale mismatch between web takeout containers and large warehouse coolers reduces `icebox` AP—demonstrating that **in-domain expansion should be the primary axis, with class-selective web augmentation for texture-diverse classes (`meat`)**.

---

## 6. Cross-Track Synthesis & Failure Mode Analysis

### 5.1 Side-by-Side Synthesis of Track A and Track B

| Dimension | Track A: COCO Zero-Shot + MOT (`scene_10`) | Track B: Custom-Labeled Fine-Tuning (`scene_03`, `06`) | Unified Takeaway |
|---|---|---|---|
| **Target Objects** | `person`, `chair`, `laptop` | `meat` (packaged meat), `icebox` (cooler) | Covers both general human safety & warehouse inventory |
| **Domain Regime** | **Out-of-domain** for `Learned` dehazer | **In-domain** (scene-disjoint cold-room racks) | Domain alignment governs learned dehazer efficacy |
| **Best in Heavy Fog** | **`DCP`** (`22.88%`, **`+8.07 pp`**) | **`Learned`** (`48.30%`, **`+19.65 pp`**) ≈ **`DCP`** (`48.15%`) | Physics prior (`DCP`) generalizes best; `Learned` wins in-domain |
| **PSNR vs. mAP** | `DCP` has lowest PSNR (`12.93 dB`) yet **highest mAP** | `Learned` leads in both PSNR (`21.35 dB`) & mAP | Pixel fidelity (`PSNR`/`SSIM`) ≠ detector feature quality |
| **Clear-Input Effect** | `CLAHE` drops `-1.97 pp` (low-light boost confounds `Learned`) | **All 3 methods drop under uniform light** (`-3.84` to `-8.16 pp`) | Never run dehazing unconditionally → **Adaptive Gating** |

### 5.2 Qualitative Failure Modes

![Four Representative Failure Modes](figures/fig4_failure_cases.png)

1. **Failure A & B — Over-Dehazing on Clear Inputs**: Running `DCP` or `Learned` on fog-free frames underestimates transmission $t(x)$ on dark metallic doors and shadows, crushing dark tones and lowering `mAP@50` by up to `-8.16 pp`.
2. **Failure C — Blocky Edge Halos Without Guided Filter**: Using raw patch-wise (`15×15`) Dark Channel erosion without Guided Filter refinement leaves bright halo artifacts along shelf and human silhouettes, degrading `mAP@50-95`.
3. **Failure D — Closed-Set Detector Vocabulary Gap**: Image restoration alone cannot detect classes absent from COCO (`meat`, `icebox`), necessitating domain fine-tuning (Track B).
4. **Failure E — Low-Confidence FP Amplification in `ByteTrack`**: Under domain shift (`Learned + ByteTrack`, `MOTA 9.09%`, `FP=21`), spurious low-score detections are promoted into active tracks during second-stage association.

---

## 6. Practical Deployment Recommendations & Reproducibility

### 6.1 Architectural Guidelines for Cold-Storage Warehouse Robots
1. **Fog-Aware Adaptive Gating**: Compute a lightweight fog indicator (mean Dark Channel intensity or local contrast variance) per frame. Bypass preprocessing (`identity` at `150–200 FPS`) in clear/light conditions and trigger dehazing only under medium/heavy fog.
2. **Domain-Aware & Unpaired Deployment**: Deploy **`DCP + Guided Filter`** (with downsampled transmission estimation for real-time speed) in unseen environments, and **`Learned (ResidualDehazeNet)`** in fixed target warehouse zones where training pairs are available. When paired fog-free warehouse videos are unavailable in deployment (e.g., fog-only student release), train `Learned` on public paired datasets such as **`RESIDE`** (`configs/train_learned_kaggle_reside.yaml`).

### 6.2 Reproducibility Commands
```bash
# 1. Track A (COCO Detection + Fog Sweep + SORT/ByteTrack + Depth Analysis)
.venv/bin/python scripts/run_benchmark.py --learned-ckpt runs/train_learned_local/ckpt_best.pt --stride 4

# 2. Track B (Custom Warehouse YOLOv8n Fine-Tuning + 4-Condition Benchmark)
.venv/bin/python scripts/run_custom_warehouse_benchmark.py --learned-ckpt runs/train_learned_local/ckpt_best.pt --epochs 40 --conf 0.25

# 3. Build Korean & English Unified Final PDF Reports
.venv/bin/python scripts/build_report_pdf.py
```
