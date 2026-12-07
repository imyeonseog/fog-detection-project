# FogDet — 안개 제거(Defog) 기반 객체 검출·추적 성능 검증 파이프라인

안개 낀 냉동창고 RGB-D 영상(`scene_01`~`10`, 8,194쌍)에서 **Defog → Detection → Tracking → 정량 평가** 파이프라인을 구축하고, 안개 제거(`identity`, `CLAHE`, `DCP + Guided Filter`, `DCP→CLAHE`, `CLAHE→DCP`, `ResidualDehazeNet`)가 객체 검출(`mAP@50`, `mAP@50-95`)과 다중 객체 추적(`MOTA`, `IDF1`, `HOTA`, `IDSW`) 성능을 실제로 향상시키는지 검증하는 프로젝트입니다.

![FogDet 1-Page Executive Summary](docs/fogdet_summary_onepage.png)

---

## 1. 핵심 실험 결과 요약

### Track A: COCO 기준선 (`scene_10`, `person` / `chair` / `laptop`)
| Dehazing 조건 | 입력 | mAP@50 (%) | ΔmAP@50 | mAP@50-95 (%) | PSNR (dB) | FPS |
|---|---|---:|---:|---:|---:|---:|
| `identity` (기준선) | 안개 (heavy) | 14.81 | +0.00 pp | 9.77 | 15.59 | 151.6 |
| `CLAHE` | 안개 (heavy) | 16.98 | +2.17 pp | 12.62 | 17.35 | 30.8 |
| **`DCP (Guided Filter)`** | 안개 (heavy) | **22.88** | **+8.07 pp** | **18.19** | 12.93 | 6.9 |
| `Learned (ResidualDehazeNet)` | 안개 (heavy) | 17.57 | +2.76 pp | 11.32 | **21.59** | 10.0 |

- **다중 객체 추적 (`person`, `SORT` → `ByteTrack`)**: `identity + SORT` (`MOTA 36.36% / HOTA 39.51%`) → `identity + ByteTrack` (`47.73% / 48.94%`) → **`DCP + ByteTrack` 최고 `HOTA 55.30%`**

### Track B: 커스텀 고기·아이스박스 (`scene_03` + `scene_06`, `meat` / `icebox`)
| Dehazing 조건 | 입력 | Meat+Icebox mAP@50 | ΔmAP@50 | Meat mAP@50 | Icebox mAP@50 | PSNR (dB) | FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| `identity` (기준선) | 안개 (heavy) | 28.65% | +0.00 pp | 43.01% | 14.29% | 15.25 | 203.5 |
| `CLAHE` | 안개 (heavy) | 37.54% | +8.89 pp | 39.40% | 35.68% | 16.46 | 56.8 |
| **`DCP (Guided Filter)`** | 안개 (heavy) | **48.15%** | **+19.50 pp** | 43.21% | **53.10%** | 12.40 | 8.7 |
| **`Learned (ResidualDehazeNet)`** | 안개 (heavy) | **48.30%** | **+19.65 pp** | **44.81%** | **51.80%** | **21.35** | **16.7** |

### 심화: `DCP + CLAHE` 직렬 조합 (교수님 피드백 반영)
| 조건 | Track A mAP@50 / 50-95 | ByteTrack HOTA | Track B mAP@50 | Icebox @50 | 평균 밝기 | PSNR | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DCP` 단독 | 22.88 / 18.19 | 55.30 | 49.73 | 53.19 | 46.4 | 12.27 | 8.7 |
| `DCP → CLAHE` | 19.04 / 15.05 | 50.67 | 45.05 | **54.39** | **71.8** | **15.63** | 9.7 |
| `CLAHE → DCP` | **23.10 / 19.25** | **57.70** | 45.10 | 54.33 | 54.5 | 13.16 | 9.9 |

- 4분할 비교 영상: `docs/videos/demo_s07_person_tracking_4way.mp4`, `docs/videos/demo_warehouse_meat_icebox_4way.mp4` (플레이어: `docs/videos/demo_videos_player.html`)
- 재현: `PYTHONPATH=. .venv/bin/python scripts/run_combo_experiment_and_videos.py`

### 심화 2: Track B 라벨링 투트랙 확장 (`v1` 120장 vs `v2_orig` 302장 vs `v2_orig+web` 341장)
| Heavy Fog 전처리 | v1 (120장) `mAP@50 (M/I)` | `v2_orig` (302장) `mAP@50 (M/I)` | `v2_orig+web` (341장) `mAP@50 (M/I)` |
|---|---:|---:|---:|
| `identity` | 28.65% (`43.0` / `14.3`) | **38.48% (+9.83 pp)** (`42.7` / **34.3**) | 29.10% (**45.2** / `13.0`) |
| `CLAHE` | 37.54% (`39.4` / `35.7`) | **47.34% (+9.80 pp)** (`44.6` / **50.1**) | 43.94% (**47.5** / `40.4`) |
| **`DCP`** | 48.15% (`43.2` / `53.1`) | **50.29% (1위)** (`44.5` / **56.1**) | 49.91% (**45.1** / `54.7`) |
| **`Learned`** | 48.30% (`44.8` / `51.8`) | **49.29%** (`45.5` / **53.1**) | 48.35% (**50.3 1위** / `46.4`) |

- 상세 가이드 및 검수·재학습 명령: [docs/labeling_v2_guide.md](docs/labeling_v2_guide.md)

> 자세한 분석과 그래프는 국문판([docs/final_report_ko.md](docs/final_report_ko.md), [docs/fogdet_final_report_ko.pdf](docs/fogdet_final_report_ko.pdf)) 및 영문판([docs/final_report_en.md](docs/final_report_en.md), [docs/fogdet_final_report_en.pdf](docs/fogdet_final_report_en.pdf)), 1페이지 요약본([docs/fogdet_summary_onepage.pdf](docs/fogdet_summary_onepage.pdf))에서 확인할 수 있습니다.

---

## 2. 프로젝트 구조

```text
robotvisionai_ws/
├─ fogdet/
│  ├─ dataset.py         # Stage 1-2: RGB-D 로딩, valid_ratio, fill_depth_holes
│  ├─ defog.py           # Stage 1-3: identity | clahe | dcp (Guided Filter) | learned (AOD-Net / ResidualDehazeNet)
│  ├─ detector.py        # Stage 2-1: YoloDetector ((x,y,w,h,score,cls) -> COCO JSON)
│  ├─ tracker.py         # 확장 과제: SORT & ByteTrack (칼만 필터 + 헝가리안 2차 매칭)
│  ├─ evaluate.py        # Stage 2-2: pycocotools mAP, skimage PSNR/SSIM, MOTA/IDF1/HOTA/IDSW
│  ├─ run_defog.py       # Stage 1-3 실행 엔트리 포인트
│  ├─ run.py             # Stage 2-1 (+Tracking) 실행 엔트리 포인트
│  └─ train_defog.py     # LearnedDefog 학습 (장면 분할 쌍 & RESIDE-6K, Kaggle 11h 체크포인트 재개)
├─ configs/
│  ├─ scene_split.yaml                 # 장면 단위 Train/Val/Test 분할표
│  ├─ labeling_manifest.yaml           # 노션 1안 부분집합 라벨링 매니페스트
│  ├─ identity_yolo.yaml / clahe_yolo.yaml / dcp_yolo.yaml / learned_yolo.yaml
│  ├─ defog_dcp.yaml / defog_dcp_kaggle.yaml / dcp_yolo_kaggle.yaml
│  └─ train_learned_local.yaml / train_learned_kaggle_reside.yaml
├─ scripts/
│  ├─ inspect_dataset.py               # Stage 1-2 데이터셋 전수 점검 -> docs/dataset_inspection.md
│  ├─ run_benchmark.py                 # Track A (COCO) 4조건 x 3반복, 추적, 거리별 분석 + 시각화
│  ├─ prepare_labeling_subset.py       # 노션 1안 Train 120장 / Test 100장 부분집합 및 초안 생성
│  ├─ label_reviewer.py                # 로컬 웹 라벨 검수기 (COCO + YOLO Export)
│  ├─ run_custom_warehouse_benchmark.py # Track B 커스텀 고기·아이스박스 학습 및 4조건 평가
│  ├─ build_report_pdf.py              # 8페이지 최종 PDF 보고서 생성
│  └─ build_onepage_summary.py         # 1페이지 요약 PNG/PDF 생성
├─ notebooks/
│  └─ kaggle_runner.ipynb              # Kaggle GPU T4 x2 실행 노트북
├─ docs/
│  ├─ dataset_inspection.md            # Stage 1-2 데이터 점검표
│  ├─ final_report_ko.md               # 국문 통합 최종 보고서 (Track A + Track B)
│  ├─ final_report_en.md               # 영문 통합 최종 보고서 (Track A + Track B)
│  ├─ experiment_report.md             # 국문 통합 실험 보고서 (호환본)
│  ├─ labeling_manifest.csv            # 라벨링 부분집합 프레임 목록
│  ├─ fogdet_final_report_ko.pdf       # 국문 최종 통합 보고서 PDF (9페이지)
│  ├─ fogdet_final_report_en.pdf       # 영문 최종 통합 보고서 PDF (9페이지)
│  ├─ fogdet_final_report.pdf          # 국문 최종 통합 보고서 PDF (기본 호환본)
│  ├─ slides/fogdet_slides.pdf         # 연구실 스타일 발표자료 PDF (17장)
│  ├─ fogdet_summary_onepage.pdf       # 1페이지 요약 PDF
│  ├─ fogdet_summary_onepage.png       # 1페이지 요약 이미지
│  ├─ kaggle_and_github_guide.md       # GitHub 협업 & Kaggle GPU 매뉴얼
│  ├─ videos/                          # 4분할 비교 MP4 2종 + HTML 플레이어
│  └─ figures/                         # 보고서 시각화
├─ tests/
│  └─ test_pipeline.py                 # 블록 계약 및 평가 지표 단위 테스트 (11/11 PASSED)
└─ requirements.txt                    # 재현 가능한 패키지 버전 고정
```

---

## 3. 환경 설치 (로컬 Python 3.11 + NVIDIA GPU)

```bash
# uv 기준 (또는 python3.11 -m venv .venv)
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt
```

> Kaggle 무료 GPU T4 x2 실행 방법은 [docs/kaggle_and_github_guide.md](docs/kaggle_and_github_guide.md) 및 [notebooks/kaggle_runner.ipynb](notebooks/kaggle_runner.ipynb)를 참고하세요.

---

## 4. 재현 명령

### 전체 벤치마크 및 보고서·PDF 재현
```bash
# Track A (COCO scene_10) 전체 벤치마크
.venv/bin/python scripts/run_benchmark.py --learned-ckpt runs/train_learned_local/ckpt_best.pt --stride 4

# Track B (커스텀 고기·아이스박스) 파인튜닝 & 4조건 평가
.venv/bin/python scripts/run_custom_warehouse_benchmark.py --learned-ckpt runs/train_learned_local/ckpt_best.pt --epochs 40

# 최종 PDF & 1페이지 요약본 생성
.venv/bin/python scripts/build_report_pdf.py
.venv/bin/python scripts/build_onepage_summary.py
```

### 단계별 개별 실행
```bash
# Stage 1-2: 데이터 점검표 생성
.venv/bin/python scripts/inspect_dataset.py

# Stage 1-3: 학습 기반 Dehazing 모델 학습 (장면 단위 분할)
.venv/bin/python -m fogdet.train_defog --config configs/train_learned_local.yaml

# Stage 1-3: 단일 조건 Dehazing 실행 (복원 프레임 저장)
.venv/bin/python -m fogdet.run_defog --config configs/defog_dcp.yaml

# Stage 2-1: 단일 조건 Defog + YOLO + ByteTrack 실행 (detections.json, tracks.txt 생성)
.venv/bin/python -m fogdet.run --config configs/dcp_yolo.yaml

# 노션 1안 라벨 검수기 실행
.venv/bin/python scripts/label_reviewer.py --port 8765

# 단위 테스트
PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -v
```
