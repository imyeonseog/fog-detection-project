# Stage 1-2 데이터셋 점검 보고서

- **데이터셋 경로**: `/home/lys/Desktop/robotvision&ai_perception_dataset`
- **맑은 원본(no_fog) 경로**: `/home/lys/Desktop/robotvision&ai_perception_original_rgb_no_fog` (7개 시나리오 보유)
- **총 장면 수**: 9개 (`scene_01`~`08`, `scene_10`; `S09` 원본 없음)
- **총 RGB-D 대응 쌍**: 8,194쌍

## 1. 장면별 정량 점검표

| 장면 | 코드 | 시나리오 설명 | 프레임 수 | 해상도 | 평균 FPS | RGB-Depth 정합 | 최대 시각오차(ms) | Depth 유효비율(%) | 안개 농도 | 정답 라벨 |
|---|---|---|---:|---|---:|:---:|---:|---:|:---:|:---:|
| scene_01 | S01 | 고기 여러 개 고정 | 1,054 | 1280x720 | 29.97 | OK | 0.0020 | 47.87% | heavy | 없음 |
| scene_02 | S02 | 고기 한 개 고정 | 1,069 | 1280x720 | 30.00 | OK | 0.0030 | 56.45% | heavy | 없음 |
| scene_03 | S03 | 고기 한 개 이동 | 934 | 1280x720 | 29.91 | OK | 0.0020 | 58.44% | heavy | 없음 |
| scene_04 | S04 | 고기 여러 개 이동 | 1,062 | 1280x720 | 29.86 | OK | 0.0020 | 48.55% | heavy | 없음 |
| scene_05 | S05 | 아이스박스 고정 | 1,057 | 1280x720 | 29.80 | OK | 0.0020 | 47.30% | heavy | 없음 |
| scene_06 | S06 | 아이스박스 이동 | 992 | 1280x720 | 30.00 | OK | 0.0020 | 49.22% | heavy | 없음 |
| scene_07 | S07 | 입장 20초 구분 | 648 | 1280x720 | 29.86 | OK | 0.0020 | 50.59% | heavy | 없음 |
| scene_08 | S08 | 입장 20초 구분 | 518 | 1280x720 | 30.00 | OK | 0.0020 | 53.28% | heavy | 없음 |
| scene_10 | S10 | 입장 30초 풀 구분 | 860 | 1280x720 | 29.97 | OK | 0.0110 | 55.05% | heavy | 없음 |

## 2. 핵심 점검 체크리스트 결과

- [x] **장면 수, 프레임 수, 해상도, FPS 표 정리 완료** (전 장면 `1280×720`, ~30.00 fps)
- [x] **RGB–Depth 프레임 번호 정합 확인 완료** (전 장면 `rgb/000001.png` ↔ `depth/000001.npy` 1:1 일치, 시각 오차 `≤ 0.011 ms`)
- [x] **Depth 유효 픽셀 비율 산출 완료** (`47.30%` ~ `58.44%`; 냉동창고 무질감 벽면·금속 선반 반사로 약 절반이 0)
- [x] **안개 농도 분류 확인**: 주 `rgb/` 입력은 모두 **짙음(`heavy`)** 합성 안개이며, 각 장면의 `previews/rgb_fog_levels.mp4`에 원본/약(`light`)/중(`medium`)/강(`heavy`) 비교 영상 포함
- [x] **맑은 장면 확인**: `robotvision&ai_perception_original_rgb_no_fog`에 7개 시나리오의 안개 합성 전 원본 MP4 존재 → 맑은 입력 기준선 및 PSNR/SSIM 평가에 활용
- [x] **정답 라벨 유무 및 전략 확정 (노션 1안 채택)**: `labels_available: false` (정답 라벨 미포함)
  - **채택 전략 (1안 — 평가용/학습용 부분집합 직접 라벨링)**:
    - 클래스 체계: `0: meat` (진공포장 고기), `1: icebox` (스티로폼 아이스박스), `2: person` (사람)
    - 장면 단위 분할을 엄수하여 Train 장면(`scene_01, 02, 04, 05`)과 완전 분리된 Test 장면(`scene_03` 고기 이동, `scene_06` 아이스박스 이동, `scene_10` 창고 입장)에서 **부분집합 프레임(약 200~240프레임)**을 추출하고, 맑은 원본 기반 초안(Pre-annotation)을 사람이 직접 검수·수정해 정식 COCO JSON / MOT GT를 구축함.
    - 라벨링 대상 프레임 목록(매니페스트)을 저장소 `docs/labeling_manifest.csv` 및 `configs/labeling_manifest.yaml`에 기록하여 재현성을 보장함.
- [x] **Depth 홀 처리 정책**: 거리별 분석 시 `depth > 0` 유효 픽셀만 집계하는 방식을 기본으로 하고, 경계 보존이 필요한 시각화/보간에는 `fill_depth_holes(..., method='inpaint')` 적용 (`fogdet/dataset.py`).
- [x] **장면 단위 분할표 저장소 기록 완료**: `configs/scene_split.yaml` 참조
  - **Train**: `scene_01`, `scene_02`, `scene_04`, `scene_05`
  - **Val**: `scene_03`, `scene_06`
  - **Test (완전 분리 평가)**: `scene_10` (주 정량/추적 평가), `scene_07`, `scene_08` (보조 정성/추적 평가)
