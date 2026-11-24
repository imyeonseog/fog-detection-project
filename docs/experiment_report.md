# 안개 제거(Defog) 기반 객체 검출·추적 성능 비교 실험 보고서

## 1. 실험 설계 및 통제 변수

- **평가 장면**: `scene_10` (장면 단위 분할표 `configs/scene_split.yaml`의 완전 분리 테스트 장면, `215`프레임, stride=4)
- **검출기 고정 통제 변수**: `yolov8n.pt` (COCO 사전학습), `conf = 0.25`, 평가 클래스 `[0: person, 56: chair, 63: laptop]`, `imgsz = 640`, 시드 3회 반복(`42, 43, 44`)
- **라벨 정책 (투명 고지)**: 배포 데이터셋(`robotvision&ai_perception_dataset`)은 `labels_available: false`입니다. 본 정량 비교는 `scene_10`의 안개 합성 전 원본 영상(`original_rgb_no_fog.mp4`)에서 Teacher 모델(`yolov8m.pt`, `conf=0.40`) + ByteTrack으로 생성한 **참조 라벨(Reference GT)**을 기준으로 측정했으며, 수동 라벨 또는 추후 공식 GT JSON 배포 시 동일 스크립트로 즉시 재평가할 수 있습니다.
- **학습 기반 모델(`learned`)**: 데이터 누수를 막기 위해 `scene_01, 02, 04, 05`(Train) / `scene_03, 06`(Val)로만 학습한 `ResidualDehazeNet`을 한 번도 보지 못한 `scene_10`(창고 입구 도메인)에 평가했습니다. (학습 도메인: 고기/아이스박스 선반 → 평가 도메인: 창고 입구/사람 — 도메인 시프트 존재)

## 2. 주 실험 결과 (Stage 2-2 보고 양식, 3회 반복 평균 ± 표준편차)

> 참고: 고정 가중치·고정 입력의 추론(inference)은 결정론적(deterministic)이므로 검출 수치 표준편차는 `± 0.00`이며, 3회 반복은 실행 안정성 및 FPS 편차 검증 목적입니다.

| Dehazing 조건 | 입력 | mAP@50 (%) | ΔmAP@50 (pp) | mAP@50-95 (%) | ΔmAP@50-95 (pp) | PSNR (dB) | SSIM | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| identity (기준선) | 안개 (heavy) | 14.81 ± 0.00 | +0.00 pp | 9.77 ± 0.00 | +0.00 pp | 15.59 | 0.7420 | 151.6 |
| CLAHE | 안개 (heavy) | 16.98 ± 0.00 | +2.17 pp | 12.62 ± 0.00 | +2.85 pp | 17.35 | 0.7734 | 30.8 |
| DCP (Guided Filter) | 안개 (heavy) | 22.88 ± 0.00 | +8.07 pp | 18.19 ± 0.00 | +8.42 pp | 12.93 | 0.5858 | 6.9 |
| 학습 기반 (ResidualDehazeNet) | 안개 (heavy) | 17.57 ± 0.00 | +2.76 pp | 11.32 ± 0.00 | +1.55 pp | 21.59 | 0.7840 | 10.0 |
| identity (기준선) | 맑음 (clear) | 17.34 ± 0.00 | +0.00 pp | 13.92 ± 0.00 | +0.00 pp | — | — | 151.8 |
| CLAHE | 맑음 (clear) | 15.37 ± 0.00 | -1.97 pp | 12.55 ± 0.00 | -1.37 pp | — | — | 19.9 |
| DCP (Guided Filter) | 맑음 (clear) | 18.24 ± 0.00 | +0.90 pp | 15.08 ± 0.00 | +1.16 pp | — | — | 8.1 |
| 학습 기반 (ResidualDehazeNet) | 맑음 (clear) | 26.25 ± 0.00 | +8.91 pp | 20.62 ± 0.00 | +6.70 pp | — | — | 8.6 |

## 3. 안개 농도별(Clear / Light / Medium / Heavy) 검출 성능 변화

| 조건 | Clear mAP@50 / 50-95 | Light mAP@50 / 50-95 | Medium mAP@50 / 50-95 | Heavy mAP@50 / 50-95 |
|---|---:|---:|---:|---:|
| identity (기준선) | 36.9 / 31.2 | 39.8 / 30.2 | 33.9 / 25.3 | 34.2 / 23.1 |
| CLAHE | 36.3 / 29.6 | 37.9 / 30.0 | 40.1 / 32.6 | 37.6 / 27.9 |
| DCP (Guided Filter) | 40.6 / 34.4 | 37.6 / 28.7 | 37.6 / 29.8 | 40.0 / 30.9 |
| 학습 기반 (ResidualDehazeNet) | 37.9 / 29.5 | 40.6 / 32.7 | 39.5 / 30.2 | 36.9 / 28.4 |

## 4. 확장 과제: 다중 객체 추적(Tracking) 성능 비교 (SORT vs ByteTrack)

선정 핵심 MOT 지표: **MOTA, IDF1, HOTA, IDSW** (4개 모두 산출, 사람(`person`) 클래스 대상)

| Dehazing 조건 | 추적기 | MOTA (%) | IDF1 (%) | HOTA (%) | IDSW | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|
| identity (기준선) | SORT | 36.36 | 56.25 | 39.51 | 0 | 2 | 26 |
| identity (기준선) | BYTETRACK | 47.73 | 69.33 | 48.94 | 0 | 5 | 18 |
| CLAHE | SORT | 40.91 | 61.76 | 47.24 | 0 | 3 | 23 |
| CLAHE | BYTETRACK | 36.36 | 63.16 | 50.87 | 0 | 8 | 20 |
| DCP (Guided Filter) | SORT | 45.45 | 63.64 | 53.03 | 0 | 1 | 23 |
| DCP (Guided Filter) | BYTETRACK | 40.91 | 64.86 | 55.30 | 0 | 6 | 20 |
| 학습 기반 (ResidualDehazeNet) | SORT | 38.64 | 60.87 | 46.28 | 0 | 4 | 23 |
| 학습 기반 (ResidualDehazeNet) | BYTETRACK | 9.09 | 55.56 | 44.60 | 0 | 21 | 19 |

## 5. Depth 거리별 분석 (유효 Depth 픽셀만 사용, 평균 유효율 55.06%)

기준 거리: 근거리 `< 2.5 m` vs 원거리 `>= 2.5 m` (무효 픽셀=0 영역은 보간 추정 오류를 피하기 위해 분석에서 제외; `scene_10`의 유효 참조 GT 객체가 모두 2.5 m 이내에 위치하여 원거리 표본은 `N=0`임)

| Dehazing 조건 | 근거리 Recall@0.5 (%) | 원거리 Recall@0.5 (%) |
|---|---:|---:|
| identity (기준선) | 41.67% (N=48) | 0.00% (N=0) |
| CLAHE | 47.92% (N=48) | 0.00% (N=0) |
| DCP (Guided Filter) | 52.08% (N=48) | 0.00% (N=0) |
| 학습 기반 (ResidualDehazeNet) | 50.00% (N=48) | 0.00% (N=0) |

## 6. 확장 실험 (노션 1안): 커스텀 고기(`meat`)·아이스박스(`icebox`) 라벨링 및 4조건 평가

`scene_01~06`의 진공포장 고기와 스티로폼 아이스박스는 COCO 80클래스에 존재하지 않으므로, 노션 「1-2」 1안에 따라 장면 단위 분할된 부분집합(`docs/labeling_manifest.csv`, Train 120장 / Test 100장)을 구축하고 Train 장면(`scene_01, 02, 04, 05`)으로만 `yolov8n`을 40 epoch 파인튜닝한 뒤, 완전 분리된 Test 장면(`scene_03` 고기 이동 + `scene_06` 아이스박스 이동)에서 고정 가중치(`conf=0.25`)로 4조건 × 3회 반복 평가했습니다.

| Dehazing 조건 | 입력 | Meat+Icebox mAP@50 | ΔmAP@50 | Meat+Icebox mAP@50-95 | Meat mAP@50 | Icebox mAP@50 | PSNR (dB) | SSIM | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| identity (기준선) | 안개 (heavy) | 28.65% | +0.00 pp | 22.02% | 43.01% | 14.29% | 15.25 | 0.7298 | 203.5 |
| CLAHE | 안개 (heavy) | 37.54% | +8.89 pp | 31.18% | 39.40% | 35.68% | 16.46 | 0.7628 | 56.8 |
| **DCP (Guided Filter)** | 안개 (heavy) | **48.15%** | **+19.50 pp** | **36.40%** | 43.21% | **53.10%** | 12.40 | 0.5656 | 8.7 |
| **학습 기반 (ResidualDehazeNet)** | 안개 (heavy) | **48.30%** | **+19.65 pp** | **35.92%** | **44.81%** | **51.80%** | **21.35** | **0.7814** | **16.7** |
| identity (기준선) | 맑음 (clear) | **60.23%** | +0.00 pp | **48.33%** | **47.39%** | **73.06%** | — | — | 128.9 |
| CLAHE | 맑음 (clear) | 52.07% | -8.16 pp | 42.66% | 32.94% | 71.19% | — | — | 53.9 |
| DCP (Guided Filter) | 맑음 (clear) | 56.39% | -3.84 pp | 44.49% | 43.86% | 68.92% | — | — | 8.0 |
| 학습 기반 (ResidualDehazeNet) | 맑음 (clear) | 55.18% | -5.05 pp | 42.22% | 41.64% | 68.72% | — | — | 17.5 |

- **흰색 아이스박스의 극적 복구**: 흰 스티로폼 박스는 흰 안개(대기광 $A$)에 파묻혀 `73.06% → 14.29%`로 붕괴했으나, **DCP(`+38.81 pp`)와 학습 기반(`+37.51 pp`)**이 극적으로 회복시켰습니다.
- **안개 `+19.65 pp` vs 맑음 `-3.84 ~ -8.16 pp` 트레이드오프**: 세 전처리 모두 안개에서는 크게 향상됐지만 맑은 입력에서는 일제히 성능이 하락하여, 실전 로봇 파이프라인에서 **안개 감지 기반 조건부 게이팅**이 필수임을 정량 증명했습니다.
- **시각화**: `docs/figures/custom_meat_s01_fog_levels.png` (안개 농도별 고기 13→5 소실), `docs/figures/custom_meat_s03_fog_levels.png`, `docs/figures/custom_warehouse_4cond_comparison.png` (4조건 고기·아이스박스 복구 비교)

## 7. 시각화 결과 (전체 7장)

1. **조건별 복원 전후 비교 및 DCP Guided Filter Halo 비교**: `docs/figures/fig1_defog_comparison.png`
2. **동일 프레임 조건별 검출 결과 비교 (COCO `scene_10`)**: `docs/figures/fig2_detection_comparison.png`
3. **안개 농도별 mAP@50 및 mAP@50-95 변화 그래프**: `docs/figures/fig3_fog_level_map.png`
4. **실패 사례 분석**: `docs/figures/fig4_failure_cases.png`
5. **안개 농도별 고기 인식 변화 (`scene_01` / `scene_03`)**: `docs/figures/custom_meat_s01_fog_levels.png`, `docs/figures/custom_meat_s03_fog_levels.png`
6. **Heavy Fog 4조건 고기·아이스박스 검출 비교 (`scene_03`, `scene_06`)**: `docs/figures/custom_warehouse_4cond_comparison.png`

## 8. 핵심 분석 및 실패 사례 고찰 (실험 수치 근거)

1. **PSNR/SSIM(복원 품질)과 mAP(검출 성능)의 뚜렷한 괴리**:
   - **학습 기반(`ResidualDehazeNet`)**은 `PSNR 21.59 dB / SSIM 0.7840`으로 복원 품질 1위였으나, 안개 검출 성능은 `mAP@50 17.57% (+2.76 pp)` / `mAP@50-95 11.32% (+1.55 pp)`에 그쳤습니다.
   - 반면 **DCP(Guided Filter)**는 냉동창고의 무채색 금속 문이 어둡게 과보정되면서 `PSNR 12.93 dB / SSIM 0.5858`로 복원 지표는 가장 낮았지만, 객체 경계 대비가 극대화되어 **안개 검출 성능 `mAP@50 22.88% (+8.07 pp)` / `mAP@50-95 18.19% (+8.42 pp)`로 압도적 1위**를 기록했습니다 (`fig1`, `fig2`).
   - 이는 *"사람 눈에 자연스러운 복원(PSNR/SSIM)"과 "검출기가 잘 찾는 특징(mAP)"이 일치하지 않는다*는 *From Fog to Failure* (arXiv:2502.02027)의 핵심 논점과 정확히 부합합니다.
2. **안개 농도별 경계 정밀도(`mAP@50-95`) 방어 효과 (`fig3`)**:
   - `identity` 기준선은 안개가 짙어질수록 `mAP@50-95`가 `31.2% → 30.2% → 25.3% → 23.1%`로 크게 하락했습니다.
   - Heavy Fog 구간에서 **DCP(`30.9%`)**, **Learned(`28.4%`)**, **CLAHE(`27.9%`)** 모두 기준선 대비 `+4.8 ~ +7.8 pp`의 경계 정밀도 회복을 보였습니다.
3. **맑은 입력(Clear)에서의 역효과 및 속도 대가(FPS)**:
   - **CLAHE**는 안개에서 `+2.17 pp` 향상되었으나 맑은 입력에서는 **`-1.97 pp` 하락** (`17.34% → 15.37%`)하여 평상시 성능을 해칠 수 있음을 확인했습니다.
   - 처리 속도 역시 `identity` `151.6 FPS` 대비 `CLAHE 30.8 FPS`, `Learned 10.0 FPS`, `DCP 6.9 FPS`로 전처리 비용이 크므로, 실제 로봇 파이프라인에서는 **안개 감지 기반 조건부 게이팅(adaptive gating)**과 경량화가 필수입니다.
4. **확장 과제(추적) — ByteTrack 2차 매칭의 효과와 실패 조건**:
   - 무처리 안개(`identity`)에서 **SORT → ByteTrack** 전환만으로 **MOTA `36.36% → 47.73% (+11.37 pp)`**, **IDF1 `56.25% → 69.33% (+13.08 pp)`**, **HOTA `39.51% → 48.94% (+9.43 pp)`**로 크게 향상되었으며, 놓친 프레임(FN)이 `26 → 18`로 줄었습니다.
   - **DCP + ByteTrack** 조합은 전체 최고 **HOTA `55.30%`**(`identity + SORT` 대비 `+15.79 pp`)를 달성했습니다.
   - **실패 사례 (`Learned + ByteTrack`)**: 학습 모델이 미학습 창고 입구 도메인(`scene_10`)에서 일부 저신뢰 오검출을 유발하자, ByteTrack의 저신뢰 2차 매칭에서 `FP=21`이 누적되며 MOTA가 `9.09%`로 급락했습니다. 저신뢰 매칭을 쓸 때는 전처리기의 오검출(FP) 억제가 반드시 동반되어야 합니다.
5. **도메인 및 센싱 한계 (`fig4`)**:
   - **DCP Guided Filter 유무**: Guided Filter를 생략하면 금속 선반·사람 경계에 강한 후광(halo)이 발생합니다 (`fig1`, `fig4` Failure C).
   - **Zero-shot COCO 도메인 한계**: `scene_01~06`의 진공포장 고기·아이스박스는 COCO 80클래스에 없어 제로샷 YOLO가 전혀 검출하지 못합니다 (`fig4` Failure D).
   - **Depth 유효율 한계**: `scene_10`의 평균 유효 depth 비율은 `55.06%`이며, 근거리(`< 2.5 m`) 객체에서 Defog 적용 시 Recall@0.5가 `41.67% → 52.08% (DCP)`로 개선되었으나 원거리(`>= 2.5 m`)는 스테레오 무효 픽셀 증가로 유효 GT 표본이 확보되지 않았습니다.
