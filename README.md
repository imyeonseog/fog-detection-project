# FogDet — 안개 제거(Defog) 기반 객체 검출·추적 성능 검증 파이프라인

안개 낀 RGB-D 영상에서 **Defog → Detection → Tracking → 정량 평가** 파이프라인을 구축하고, 안개 제거가 검출(`mAP@50`, `mAP@50-95`)과 추적(`MOTA`, `IDF1`, `HOTA`, `IDSW`) 성능을 실제로 향상시키는지 검증하는 실험 프로젝트입니다.

---

## 1. 프로젝트 구조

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
│  ├─ scene_split.yaml               # 장면 단위 Train/Val/Test 분할표
│  ├─ defog_dcp.yaml                 # 로컬 Stage 1-3 설정
│  ├─ defog_dcp_kaggle.yaml          # Kaggle Stage 1-3 설정
│  ├─ dcp_yolo.yaml                  # 로컬 Stage 2-1 (+ByteTrack) 설정
│  ├─ dcp_yolo_kaggle.yaml           # Kaggle Stage 2-1 설정
│  ├─ train_learned_local.yaml       # 로컬 장면 분할 학습 설정
│  └─ train_learned_kaggle_reside.yaml # Kaggle RESIDE-6K 학습 설정
├─ scripts/
│  ├─ inspect_dataset.py # Stage 1-2 데이터셋 전수 점검 -> docs/dataset_inspection.md
│  └─ run_benchmark.py   # 4조건 x 3반복, 안개/맑음, 안개농도별, 추적, 거리별 분석 + 그림 4장 생성
├─ notebooks/
│  └─ kaggle_runner.ipynb # Kaggle GPU T4 x2 실행 노트북
├─ docs/
│  ├─ dataset_inspection.md      # Stage 1-2 데이터 점검표
│  ├─ experiment_report.md       # Stage 2-2 + 추적 확장 실험 보고서
│  ├─ kaggle_and_github_guide.md # GitHub 협업 & Kaggle GPU 매뉴얼
│  └─ figures/                   # 보고서 시각화 4장
├─ tests/
│  └─ test_pipeline.py   # 블록 계약 및 평가 지표 단위 테스트
└─ requirements.txt      # 재현 가능한 패키지 버전 고정
```

---

## 2. 환경 설치 (로컬 Python 3.11 + NVIDIA GPU)

```bash
# uv 기준 (또는 python3.11 -m venv .venv)
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt
```

> Kaggle 무료 GPU T4 x2 실행 방법은 [docs/kaggle_and_github_guide.md](docs/kaggle_and_github_guide.md) 및 [notebooks/kaggle_runner.ipynb](notebooks/kaggle_runner.ipynb)를 참고하세요.

---

## 3. 재현 명령

### 전체 벤치마크 및 보고서·그림 1줄 재현
```bash
.venv/bin/python scripts/run_benchmark.py --learned-ckpt runs/train_learned_local/ckpt_best.pt --stride 4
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

# 단위 테스트
.venv/bin/pytest -v
```
