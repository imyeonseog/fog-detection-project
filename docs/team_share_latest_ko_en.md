# FogDet 최신 버전 팀원 공유 요약본 (KO / EN)

- **GitHub Repository:** https://github.com/imyeonseog/fog-detection-project (`main` 브랜치)
- **최신 보고서 PDF (9페이지):**
  - 국문: `docs/fogdet_final_report_ko.pdf`
  - 영문: `docs/fogdet_final_report_en.pdf`
- **최신 발표자료 (17장):**
  - HTML (슬라이드 내 영상 재생 지원): `docs/slides/fogdet_slides.html`
  - PDF (배포·인쇄용): `docs/slides/fogdet_slides.pdf`
- **4분할 비교 동영상:**
  - 웹 플레이어: `docs/videos/demo_videos_player.html`
  - S07 작업자 추적: `docs/videos/demo_s07_person_tracking_4way.mp4`
  - S03·S06 고기·아이스박스: `docs/videos/demo_warehouse_meat_icebox_4way.mp4`

---

# 🇰🇷 한국어 요약 (팀원 공유용)

## 1. 어떻게 진행했는가? (방법론)
1. **공통 모듈형 파이프라인 구축 (`fogdet/`):**
   - `Defog → Detection (YOLOv8n, conf=0.25 고정) → Tracking (SORT / ByteTrack) → 정량 평가 (mAP, HOTA, PSNR/SSIM, FPS)` 구조로 입출력 규격(`BGR uint8`)을 통일해 앞단 전처리만 공정하게 교체 비교했습니다.
   - **장면 단위 완전 분리 (`configs/scene_split.yaml`):** 9개 폴더(8,194 RGB-D 쌍 / 학생 배포본 `S01`–`S07` 대응)에서 인접 프레임 누수를 막기 위해 학습 씬(`scene_01, 02, 04, 05`)과 테스트 씬(`scene_03, 06, 10`)을 100% 분리했습니다.
2. **투트랙 통제 실험 (기본 4조건: `identity`, `CLAHE`, `DCP + Guided Filter`, `Learned ResidualDehazeNet`):**
   - **Track A (`scene_10` / `S07`, COCO 제로샷 + MOT + Depth):** 사전학습 `yolov8n.pt`로 작업자·의자·노트북 검출, `SORT` vs `ByteTrack` 추적, 안개 농도별 스윕 및 Depth 거리별 Recall을 측정했습니다.
   - **Track B (`scene_03, 06`, 커스텀 `meat` / `icebox`):** COCO에 없는 포장고기·흰 아이스박스를 자체 라벨링(v1 Train 120장 / Test 100장) 후 40 epoch 파인튜닝하여 평가했습니다.
3. **교수님 피드백 1 — `DCP + CLAHE` 직렬 조합 및 4분할 영상 제작:**
   - 단일 `DCP`의 과암부화 문제를 해결하기 위해 `DCP → CLAHE`와 역순 `CLAHE → DCP`를 모두 구현·비교하고, 동일 프레임 4분할(`Identity | CLAHE | DCP | DCP→CLAHE`) 비교 동영상 2종을 제작했습니다.
4. **교수님 피드백 2 — 라벨링 투트랙 확장 및 시각 검수·정제:**
   - 평가용 Test 씬(`scene_03, 06`, 100장)을 고정한 채 학습 데이터만 두 방향으로 확장해 40 epoch 재학습 비교했습니다.
   - **방향 1 (`v2_orig`, 302장):** 원본 학습 씬(`scene_01, 02, 04, 05`)에서 중복을 피해 추가 추출 후, 빈 프레임(`scene_04` 18장)을 제거한 **182장(1,222박스)** 병합.
   - **방향 1+2 (`v2_orig+web`, 341장):** Wikimedia Commons 공개 라이선스(CC0/PD/CC-BY) 이미지 160장을 수집하고, 시각 컨택트 시트 검수(`scripts/audit_and_curate_v2_labels.py`)로 무관 사진(곤충·건물·조리 음식 등 121장)을 전량 제거한 **정제 39장(`meat 23`, `icebox 16`)** 추가 병합.

## 2. 핵심 정량 결과 요약

### A. 전처리 6조건 비교 (Track A & Track B v1, Heavy Fog)
| 전처리 조건 | Track A `@50 / 50-95` | Person `@50` | ByteTrack `HOTA` | Track B v1 `@50` | Icebox `@50` | 평균 밝기(L) | Track B PSNR | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `identity` (기준선) | 14.81% / 9.77% | 44.43% | 48.94% | 28.81% | 14.56% | 143.1 | 15.18 dB | **203.5** |
| `CLAHE` 단독 | 16.98% / 12.62% | 50.93% | 50.87% | 38.22% | 36.11% | 138.8 | 16.25 dB | 56.8 |
| `DCP` 단독 | 22.88% / 18.19% | 53.80% | 55.30% | **49.73%** | 53.19% | 46.4 (과암부) | 12.27 dB | 8.7 |
| **`DCP → CLAHE`** | 19.04% / 15.05% | 42.27% | 50.67% | 45.05% | **54.39% (1위)** | **71.8 (+55%)** | **15.63 dB** | 9.7 |
| **`CLAHE → DCP`** | **23.10% / 19.25% (1위)** | **54.46% (1위)** | **57.70% (1위)** | 45.10% | 54.33% | 54.5 | 13.16 dB | 9.9 |
| `Learned` (ResDehaze) | 17.57% / 11.32% | 52.70% | 44.60% | 49.13% | 52.33% | 102.8 | **21.29 dB** | 16.7 |

### B. 라벨링 투트랙 확장 비교 (동일 Held-out Test `scene_03, 06`, 40 epochs)
| Heavy Fog 전처리 | v1 기준 (120장) `mAP@50 (M/I)` | 방향 1: `v2_orig` (302장) `mAP@50 (M/I)` | 방향 1+2: `v2_orig+web` (341장) `mAP@50 (M/I)` |
|---|---:|---:|---:|
| `identity` | 28.65% (`43.0` / `14.3`) | **38.48% (+9.83 pp)** (`42.7` / **34.3**) | 29.10% (**45.2** / `13.0`) |
| `CLAHE` | 37.54% (`39.4` / `35.7`) | **47.34% (+9.80 pp)** (`44.6` / **50.1**) | 43.94% (**47.5** / `40.4`) |
| **`DCP`** | 48.15% (`43.2` / `53.1`) | **50.29% (1위, 최초 50% 돌파)** (`44.5` / **56.1**) | 49.91% (**45.1** / `54.7`) |
| **`Learned`** | 48.30% (`44.8` / `51.8`) | **49.29%** (`45.5` / **53.1**) | 48.35% (**50.3 1위** / `46.4`) |

## 3. 한눈에 보는 최종 결론
1. **안개 제거 효과 검증:** 짙은 안개에서 전처리 적용 시 검출과 추적이 크게 향상되며, 특히 흰 배경에 파묻히는 **흰 아이스박스는 `+38.8 ~ +39.8 pp`** 극적으로 복구됩니다.
2. **PSNR ≠ mAP & 결합 순서의 중요성:** `DCP → CLAHE`는 과암부화를 `+55%` 밝히며 흰 아이스박스 1위(`54.39%`)를, 역순 `CLAHE → DCP`는 마지막 Guided Filter의 노이즈 억제 효과로 Track A 검출(`23.10%`)·추적(`HOTA 57.70%`) 역대 1위를 달성했습니다.
3. **라벨링 투트랙 전략:** **원본 도메인 확장(`v2_orig`)**이 전 조건 최고 성능(`DCP 50.29%`)을 내며, **웹 이미지 보강**은 질감 다양성이 중요한 `meat` 클래스(`Learned Meat 50.26%` 1위)에 선별 적용할 때 가장 효과적입니다.
4. **실전 배포 기준:** 맑은 날 상시 전처리는 성능 하락과 속도 저하를 유발하므로 **안개 감지 기반 적응형 게이팅(맑을 땐 `identity` 직결, 짙은 안개 시에만 전처리 호출)**이 필수입니다.

---

# 🇺🇸 English Summary (For Team Sharing)

## 1. Methodology — How We Built & Validated FogDet
1. **Modular Perception Pipeline (`fogdet/`):**
   - Standardized interface (`BGR uint8`) across `Defog → Detection (fixed YOLOv8n, conf=0.25) → Tracking (SORT / ByteTrack) → Evaluation (mAP, HOTA, PSNR/SSIM, FPS)` so only the front-end dehazer changes across runs.
   - **Strict Scene-Disjoint Split (`configs/scene_split.yaml`):** Across 9 cold-storage RGB-D folders (8,194 pairs; matching `S01`–`S07`), Train scenes (`scene_01, 02, 04, 05`) and held-out Test scenes (`scene_03, 06, 10`) are 100% separated with zero frame leakage.
2. **Two-Track Controlled Benchmarks (4 Core Conditions: `identity`, `CLAHE`, `DCP + Guided Filter`, `Learned ResidualDehazeNet`):**
   - **Track A (`scene_10` / `S07`):** Pretrained COCO `YOLOv8n` (`person, chair, laptop`), `SORT` vs. `ByteTrack` MOT, fog-density sweep, and RGB-D near/far depth recall.
   - **Track B (`scene_03, 06`):** Custom-labeled cold-storage logistics (`meat`, `icebox`; v1 120 Train / 100 Test frames) fine-tuned for 40 epochs.
3. **Professor Feedback 1 — Serial `DCP + CLAHE` Combination & 4-Way Comparison Videos:**
   - Implemented and evaluated both serial orders (`DCP → CLAHE` and reverse `CLAHE → DCP`) to fix `DCP`'s severe over-darkening, and rendered two `1280×720` 2×2 side-by-side H.264 comparison videos (`Identity | CLAHE | DCP | DCP→CLAHE`).
4. **Professor Feedback 2 — Two-Track Labeling Expansion & Visual Auditing:**
   - Keeping the 100-frame Test set (`scene_03, 06`) strictly fixed, we compared two 40-epoch expanded datasets after visual contact-sheet auditing (`scripts/audit_and_curate_v2_labels.py`):
   - **Direction 1 (`v2_orig`, 302 train imgs):** Added **182 audited non-empty frames (1,222 boxes)** from Train scenes only (removed 18 empty `scene_04` frames).
   - **Direction 1+2 (`v2_orig+web`, 341 train imgs):** Collected 160 open-license Wikimedia Commons images (`CC0`/`PD`/`CC-BY`, logged in `attribution.csv`), visually removed 121 irrelevant matches (insects, buildings, cooked meals), and merged **39 cleanly boxed web images (`23 meat`, `16 icebox`)**.

## 2. Key Quantitative Results

### A. 6-Condition Dehazing Benchmark (Track A & Track B v1, Heavy Fog)
| Condition | Track A `@50 / 50-95` | Person `@50` | ByteTrack `HOTA` | Track B v1 `@50` | Icebox `@50` | Mean Luma | Track B PSNR | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `identity` (Raw) | 14.81% / 9.77% | 44.43% | 48.94% | 28.81% | 14.56% | 143.1 | 15.18 dB | **203.5** |
| `CLAHE` Only | 16.98% / 12.62% | 50.93% | 50.87% | 38.22% | 36.11% | 138.8 | 16.25 dB | 56.8 |
| `DCP` Only | 22.88% / 18.19% | 53.80% | 55.30% | **49.73%** | 53.19% | 46.4 *(dark)* | 12.27 dB | 8.7 |
| **`DCP → CLAHE`** | 19.04% / 15.05% | 42.27% | 50.67% | 45.05% | **54.39% (#1)** | **71.8 (+55%)** | **15.63 dB** | 9.7 |
| **`CLAHE → DCP`** | **23.10% / 19.25% (#1)** | **54.46% (#1)** | **57.70% (#1)** | 45.10% | 54.33% | 54.5 | 13.16 dB | 9.9 |
| `Learned` (`ResDehaze`) | 17.57% / 11.32% | 52.70% | 44.60% | 49.13% | 52.33% | 102.8 | **21.29 dB** | 16.7 |

### B. Two-Track Labeling Expansion (Identical Held-Out Test `scene_03, 06`, 40 Epochs)
| Heavy Fog Condition | v1 Baseline (120) `mAP@50 (M/I)` | Dir 1: `v2_orig` (302) `mAP@50 (M/I)` | Dir 1+2: `v2_orig+web` (341) `mAP@50 (M/I)` |
|---|---:|---:|---:|
| `identity` | 28.65% (`43.0` / `14.3`) | **38.48% (+9.83 pp)** (`42.7` / **34.3**) | 29.10% (**45.2** / `13.0`) |
| `CLAHE` | 37.54% (`39.4` / `35.7`) | **47.34% (+9.80 pp)** (`44.6` / **50.1**) | 43.94% (**47.5** / `40.4`) |
| **`DCP`** | 48.15% (`43.2` / `53.1`) | **50.29% (#1, >50%)** (`44.5` / **56.1**) | 49.91% (**45.1** / `54.7`) |
| **`Learned`** | 48.30% (`44.8` / `51.8`) | **49.29%** (`45.5` / **53.1**) | 48.35% (**50.3 #1** / `46.4`) |

## 3. Executive Takeaways
1. **Substantial Heavy-Fog Recovery:** Front-end dehazing dramatically recovers lost objects—especially white styrofoam iceboxes buried in white airlight (**`+38.8` to `+39.8 pp`**).
2. **Non-Commutative `DCP + CLAHE` Ordering:** `DCP → CLAHE` eliminates over-darkening (`+55%` luminance, `+3.36 dB` PSNR) and achieves **#1 Icebox AP (`54.39%`)**, whereas `CLAHE → DCP` lets the final Guided Filter suppress noise, setting **all-time Track A records (`mAP@50 23.10%`, `ByteTrack HOTA 57.70%`)**.
3. **Two-Track Labeling Strategy:** **In-domain expansion (`v2_orig`)** yields the strongest overall gains (`DCP 50.29%`, `Icebox 56.12%`), while **curated web images** specifically boost texture-rich **`meat` (`Learned Meat 50.26%`, #1 overall)**—supporting class-selective web augmentation.
4. **Deployment Rule:** Because unconditional dehazing degrades clear-frame accuracy and FPS, **fog-aware adaptive gating** (bypass to `identity` in clear air; trigger dehazing only in dense fog) is essential.

---

## Quick Reproducibility Commands
```bash
# Unit tests (11/11 PASSED)
PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -v

# Rebuild reports (9p KO/EN PDF) & slides (17-slide HTML/PDF)
PYTHONPATH=. .venv/bin/python scripts/build_report_pdf.py
PYTHONPATH=. .venv/bin/python scripts/build_slides.py
```
