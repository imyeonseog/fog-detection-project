# FogDet Project Full Context Handoff (for AI Platforms / Presentation Prep)

> 이 문서는 **Perception Team 1**의 **FogDet** 프로젝트 전체 맥락, 실험 설계, 검증된 모든 정량 수치, 최종 발표 구성(9장 PPTX), Q&A 방어 논리를 한 파일에 정리한 컨텍스트입니다. 다른 AI 플랫폼(ChatGPT, Claude 등)에 그대로 첨부하거나 붙여넣어 발표 연습, 영문 대본 다듬기, 예상 Q&A 연습 등에 바로 활용할 수 있습니다.

---

## 1. 기본 정보 & 최종 제출 조건
- **프로젝트명:** FogDet (Fog Detection & Dehazing Evaluation for Cold-Storage Warehouse Robots)
- **팀명 / 팀원 (6명):** **Perception Team 1** — Yeonseok Lee (이연석), Byeongheon Chae (채병헌), Seoyeon Kim (김서연), Manel, Thomas, Maxence
- **GitHub 저장소:** `https://github.com/imyeonseog/fog-detection-project` (`main` 브랜치)
- **실행 환경:** Ubuntu 24.04.5 LTS · Python 3.11.18 · PyTorch 2.6.0+cu124 (CUDA 12.4) · NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM) · Ultralytics YOLOv8n (8.4.216) · OpenCV 5.1.0 · 단위 테스트 11/11 PASSED
- **코스 평가 기준 (총 40점):**
  1. **최종발표 (30점, 마감 12/14 월 12:59, 영어 10분 발표):** Presentation 10점 + Methodology 10점 + Results 10점. `.pptx`에 결과 영상 임베드 + `02_영상/` 원본 별도 포함. 목차 엄수: **Cover + Introduction (1장) + Problem Formulation (1장) + Methodology (3장) + Verification (3장)**.
  2. **실행 매뉴얼 & 코드원본 (10점, 마감 12/15 화 12:00):** `01_실행매뉴얼.docx` (필수 목차 5종: 동작 환경, 설치 절차, 데이터 준비+폴더 그림, 1줄 실행 명령, 결과 확인 방법) + `02_코드원본.zip` (`results/` 3회 반복 원본 JSON 포함).

---

## 2. 문제 정의 & 데이터셋
- **물리 모델:** $I(x) = J(x)\,t(x) + A\,(1 - t(x))$
  - 냉동창고 문 개폐 시 수증기(안개)로 인해 투과율 $t(x)$가 급감하고 하얀 대기광 $A$가 물체를 덮어 대비가 붕괴함.
  - 최악 사례: **흰 스티로폼 아이스박스**가 하얀 안개와 합쳐져 `AP@50`이 **`73.1% → 14.3%`**로 추락.
  - 자체 파인튜닝한 고기 검출기도 `scene_01`에서 `Clear 13/13 → Heavy Fog 5/13 (-62%)`로 급락.
  - 사전학습 COCO 80클래스 모델에는 포장고기(`meat`)와 아이스박스(`icebox`) 클래스가 없어 제로샷 검출 `0%`.
- **데이터셋:** 냉동창고 안개 RGB-D **9개 폴더, 8,194쌍** (`1280×720`, ~30 fps; 학생 배포본 `S01`–`S07` 대응) + 맑은 참조 영상(`no_fog`) 7편.
  - RGB–Depth 시각 오차 `≤ 0.011 ms`로 정합 우수하나, 금속 선반·무질감 벽면 반사로 Stereo Depth 픽셀의 **41~53% 결측(`0`)**.
- **장면 단위 완전 분리 (데이터 누수 0%, `configs/scene_split.yaml`):**
  - **Train 전용:** `scene_01 (S01)`, `scene_02 (S02)`, `scene_04 (S04)`, `scene_05 (S05)`
  - **Held-Out Test 전용 (0% 누수):** `scene_03 (S03, 이동 고기)`, `scene_06 (S06, 이동 흰 아이스박스)`, `scene_10 (S07, 창고 진입 30초 작업자)`

---

## 3. 파이프라인 & 안개 제거 6종
- **모듈형 4단계 구조:** `RGB-D Input → Swappable Defog (BGR uint8 통일) → Fixed YOLOv8n (conf=0.25) + Tracker (SORT/ByteTrack) → Quantitative Eval (3회 반복 seeds 42, 43, 44)`
- **안개 제거 6조건:**
  1. `identity`: 무처리 원본 기준선 (`150–203 FPS`)
  2. `CLAHE`: LAB 색공간 L-채널 국소 히스토그램 평활화 (`30–57 FPS`)
  3. `DCP + Guided Filter`: Dark Channel Prior (`15×15` 패치) + 경계 후광(Halo) 제거용 Guided Filter (`~9 FPS`). 단점: 금속 문·선반 과암부화 (평균 밝기 `143.1 → 46.4`).
  4. `Learned (ResidualDehazeNet)`: 장면 분리 Train 쌍(709쌍, 20 epoch)으로 학습한 경량 멀티스케일 잔차 CNN (~85K params, `10–17 FPS`).
     - **`AOD-Net` (~1.7K params) 동일 조건 20-epoch 직접 비교 (`results/aodnet_vs_resdehaze.json`):** `ResidualDehazeNet`이 `AOD-Net` 대비 Val PSNR `+1.35 dB` (`21.46` vs `20.11 dB`), Track A `17.57%` vs `17.28%`, **Track B v1 `+6.60 pp` (`48.30%` vs `41.70%`)**, **Track B v2 `+2.41 pp` (`49.29%` vs `46.88%`)**로 전 구간 압승해 대표 모델로 채택.
  5. **`DCP → CLAHE` (교수님 피드백 — 정순 직렬 조합):** `DCP`로 안개 제거 후 어두워진 암부를 `CLAHE(clip=1.8)`로 복원.
  6. **`CLAHE → DCP` (교수님 피드백 — 역순 직렬 조합):** `CLAHE`로 대비를 먼저 정리하고 마지막 단 `DCP + Guided Filter`가 `CLAHE` 노이즈 증폭을 억제.

---

## 4. 검증된 정량 실험 결과 (100% 실제 측정 수치)

### 4-1. 전처리 6조건 통합 비교 (Heavy Fog, 3회 반복 seeds 42·43·44)
| 전처리 조건 | Track A `@50 / 50-95` | Person `@50` | ByteTrack `HOTA` | Track B v1 `@50` | Icebox `@50` | 평균 밝기(L) | Track B PSNR | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `identity` (기준선) | 14.81% / 9.77% | 44.43% | 48.94% | 28.81% | 14.56% | 143.1 | 15.18 dB | **203.5** |
| `CLAHE` 단독 | 16.98% / 12.62% | 50.93% | 50.87% | 38.22% | 36.11% | 138.8 | 16.25 dB | 56.8 |
| `DCP` 단독 | 22.88% / 18.19% | 53.80% | 55.30% | **49.73%** | 53.19% | 46.4 *(과암부)* | 12.27 dB | 8.7 |
| **`DCP → CLAHE`** | 19.04% / 15.05% | 42.27% | 50.67% | 45.05% | **54.39% (#1)** | **71.8 (+55%)** | **15.63 dB** | 9.7 |
| **`CLAHE → DCP`** | **23.10% / 19.25% (#1)** | **54.46% (#1)** | **57.70% (#1)** | 45.10% | 54.33% | 54.5 | 13.16 dB | 9.9 |
| `Learned` (`ResDehaze`) | 17.57% / 11.32% | 52.70% | 44.60% | 49.13% | 52.33% | 102.8 | **21.29 dB** | 16.7 |

- **핵심 인사이트 1 (`PSNR ≠ mAP`):** `Learned`는 PSNR 1등(`21.3–21.6 dB`)이지만 처음 보는 창고 입구(Track A)에서는 도메인 시프트로 물리 기반 `DCP` / `CLAHE→DCP`가 검출 1등.
- **핵심 인사이트 2 (`DCP+CLAHE` 비대칭 순서 효과):** `DCP→CLAHE`는 밝기 `+55%`·PSNR `+3.36 dB` 개선 및 **흰 아이스박스 1위(`54.39%`, `+39.83 pp`)**. 역순 `CLAHE→DCP`는 마지막 Guided Filter의 노이즈 억제로 **`ByteTrack FP=4`**, **Track A `23.10%` · `HOTA 57.70%` · 근거리 Depth Recall `54.17%` 역대 1위**.
- **핵심 인사이트 3 (추적기 양면성):** `SORT → ByteTrack` 전환만으로 `identity` MOTA가 `36.36% → 47.73% (+11.37 pp)` 상승. 단, 미학습 도메인 오검출이 있는 `Learned`에 `ByteTrack` 결합 시 저신뢰 오검출(`FP=21`)이 트랙으로 유입돼 `MOTA 9.09%`로 붕괴.
- **핵심 인사이트 4 (맑은 날 역효과):** 균일 조명 맑은 대조군(Track B)에서 단일 전처리 3종은 `-3.84 ~ -8.16 pp`, 이중 조합(`DCP+CLAHE`)은 `-10.2 ~ -10.6 pp` 하락 → **적응형 안개 게이팅 필수**.

### 4-2. Track B 라벨링 투트랙 확장 비교 (동일 Held-Out Test 100장, 40 epochs)
- **시각 컨택트 시트 검수(`scripts/audit_and_curate_v2_labels.py`):**
  - 방향 1(`v2_orig`): Train 씬 추가 200장 중 빈 프레임(`scene_04` 18장) 제거 → **+182장(1,222박스) → 총 302장**.
  - 방향 1+2(`v2_orig+web`): Wikimedia Commons 공개 라이선스(CC0/PD/CC-BY, `attribution.csv` 기록) 160장 중 무관 사진(곤충·건물·조리 음식 등 121장) 전량 폐기 → **+39장(`meat 23`, `icebox 16`) → 총 341장**.

| Heavy Fog 전처리 | v1 기준 (120장) `mAP@50 (M/I)` | 방향 1: `v2_orig` (302장) `mAP@50 (M/I)` | 방향 1+2: `v2_orig+web` (341장) `mAP@50 (M/I)` |
|---|---:|---:|---:|
| `identity` | 28.65% (`43.0` / `14.3`) | **38.48% (+9.83 pp)** (`42.7` / **34.3**) | 29.10% (**45.2** / `13.0`) |
| `CLAHE` | 37.54% (`39.4` / `35.7`) | **47.34% (+9.80 pp)** (`44.6` / **50.1**) | 43.94% (**47.5** / `40.4`) |
| **`DCP`** | 48.15% (`43.2` / `53.1`) | **50.29% (#1, 첫 50% 돌파)** (`44.5` / **56.1**) | 49.91% (**45.1** / `54.7`) |
| **`Learned`** | 48.30% (`44.8` / `51.8`) | **49.29%** (`45.5` / **53.1**) | 48.35% (**50.3 #1** / `46.4`) |

- **결론:** 원본 확장(`v2_orig`)이 전 조건 최고 성능(`DCP 50.29%`, `Icebox 56.12%`, 맑은 날 `Clear Learned 61.49%`)을 달성. 웹 이미지는 질감 다양성이 중요한 `meat`에서 전 조건 상승(`Learned Meat 50.26%` 역대 1위)했으나 형태 차이로 `icebox`는 소폭 하락 → **원본 확장을 기본으로, 웹 데이터는 `meat` 클래스에 선별 적용**이 최적.

---

## 5. 최종 발표자료(9장 PPTX) 구성 & 산출물 경로
1. **Slide 1 (Cover):** `Perception Team 1` + 팀원 6명 영문 성함 + 날짜 + GitHub
2. **Slide 2 (1. Introduction):** 문제 동기, 모듈형 테스트베드, 2-Track 범위, 환경 요약
3. **Slide 3 (2. Problem Formulation):** 대기 산란 물리식, 흰 아이스박스 `73.1%→14.3%` 붕괴, `scene_01` 고기 소실 그림, RQ 3개
4. **Slide 4 (3. Methodology 1/3):** 4단계 파이프라인 흐름도, 7개 씬 장면 분리표(누수 0%), 3회 반복 원본 증빙(`results/`)
5. **Slide 5 (3. Methodology 2/3):** 기본 4종(`ResidualDehazeNet` vs `AOD-Net +6.6 pp`) + 교수님 피드백 `DCP+CLAHE` 정순/역순 + Guided Filter 비교 그림
6. **Slide 6 (3. Methodology 3/3):** 라벨링 투트랙(`v1` 120 vs `v2_orig` 302 vs `v2_orig+web` 341) & 시각 검수 내역 + 40-epoch 통제 규칙
7. **Slide 7 (4. Verification 1/3):** 대형 KPI 3개(`54.4%`, `57.7%`, `-10.6 pp`) + 6조건 비교표 + 5열 시각 비교 그림
8. **Slide 8 (4. Verification 2/3):** 라벨링 투트랙 40-epoch 막대그래프 + 비교표 + 방향 1·2 결론
9. **Slide 9 (4. Verification 3/3):** **임베드된 4분할 MP4 영상 2종** (S07 작업자 추적 & S03·S06 고기·아이스박스) + 최종 결론(**Fog-Aware Adaptive Gating**: 맑을 땐 `identity 150–200 FPS`, 짙은 안개 시에만 `CLAHE→DCP` 또는 `DCP→CLAHE / Learned` 활성화)

### 주요 로컬 파일 경로
- 최종발표 PPTX: `/home/lys/robotvisionai_ws/deliverables/final_submission/01_발표자료.pptx`
- 실행 매뉴얼 DOCX: `/home/lys/robotvisionai_ws/deliverables/final_submission/01_실행매뉴얼.docx`
- 제출용 ZIP 2종: `/home/lys/robotvisionai_ws/deliverables/final_submission/Perception_팀장이름_최종발표.zip`, `Perception_팀장이름_코드매뉴얼.zip`
- 10분 영어 발표 대본: `/home/lys/robotvisionai_ws/docs/english_presentation_script_8slides.md`
- 1장 요약 이미지 PNG: `/home/lys/robotvisionai_ws/docs/figures/presentation_summary_8slides.png`
- 3회 반복 원본 JSON 증빙: `/home/lys/robotvisionai_ws/results/` (`benchmark_summary.json`, `repeat_evidence_per_seed.json`, `aodnet_vs_resdehaze.json`, `raw_seed_detections/`)
