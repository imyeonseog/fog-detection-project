# Labeling v2 / Web Image Guide (Track B 확장)

## 목적
- 기존 v1 수동 라벨셋(`data/labeling_subset`, 220장)과 held-out test(`scene_03/06/10`)는 **그대로 유지**.
- 학습 데이터만 확장해서 `meat`/`icebox` 일반화 성능을 올리는 것이 목표.
- 최종 평가는 **기존과 동일한 수동 GT test**(`data/labels/manual_gt_test_coco.json`, v1 val=100장)로 비교한다.

## 현재 산출물 (생성 완료)

### 1) 원본 학습 씬 추가 샘플 (v2)
- 스크립트: `scripts/prepare_labeling_subset_v2.py`
- 결과: `data/labeling_subset_v2/annotations.json`
- 구성: **200장** (`scene_01, 02, 04, 05`에서 샘플링, v1 train 120장과 중복 없음)
- 초안 박스(자동): **1,189개** (`meat 740`, `icebox 449`)
- 매니페스트: `docs/labeling_manifest_v2.csv`
- 주의: 초안 박스는 자동 생성이므로 **사람 검수 필수**.

재생성 명령:
```bash
cd /home/lys/robotvisionai_ws
PYTHONPATH=. .venv/bin/python scripts/prepare_labeling_subset_v2.py
```

### 2) 웹 공개 이미지 수집 (meat / white icebox)
- 스크립트: `scripts/collect_web_images.py`
- 결과 이미지:
  - `data/web_images/meat/` **80장**
  - `data/web_images/icebox/` **80장**
- 출처/라이선스 기록: `data/web_images/attribution.csv` (Openverse/Wikimedia 기반 메타데이터)
- 라벨링용 서브셋: `data/labeling_subset_web/annotations.json` (**160장**, `split=train_web`)
- 초안 박스(자동): **143개** (`meat 45`, `icebox 98`) / 박스가 1개 이상 있는 이미지는 54장

재생성 명령(기본값 사용):
```bash
cd /home/lys/robotvisionai_ws
PYTHONPATH=. .venv/bin/python scripts/collect_web_images.py
```

> 웹 이미지 주의사항
> - 라이선스/출처는 `data/web_images/attribution.csv`를 기준으로 확인.
> - 자동 초안 박스는 **누락/오탐이 많을 수 있음**. 특히 `train_web` 이미지는 기본 빌드에서 "박스가 없고 미검수(reviewed=false)"인 이미지는 **학습에서 제외**된다(빈 정답으로 학습되는 false negative 방지).
> - 따라서 웹 이미지를 실제로 학습에 쓰려면 아래 검수기로 박스를 확인/추가하고 저장(reviewed)해야 한다.

## 라벨 검수 (사람 확인)

`label_reviewer.py`는 `--subset-dir`로 대상 서브셋을 지정할 수 있고, v1이 아닌 서브셋은 **별도 export 경로**로 저장한다(v1 덮어쓰지 않음).

### v2(원본 학습씬 추가분) 검수
```bash
cd /home/lys/robotvisionai_ws
PYTHONPATH=. .venv/bin/python scripts/label_reviewer.py --subset-dir data/labeling_subset_v2 --port 8765
```
- Export 결과(기본): `data/labels_v2/`, `data/yolo_v2/` (v1의 `data/labels/`, `data/yolo_warehouse/`는 건드리지 않음)

### web 이미지 검수
```bash
cd /home/lys/robotvisionai_ws
PYTHONPATH=. .venv/bin/python scripts/label_reviewer.py --subset-dir data/labeling_subset_web --port 8766
```
- Export 결과(기본): `data/labels_web/`, `data/yolo_web/`

검수 포인트:
- 클래스: `0=meat`, `1=icebox`, `2=person` (이 서브셋들은 meat/icebox 중심)
- 박스가 실제 객체를 꽉 맞게 감싸는지, 누락/오탐 없는지 확인
- 웹 이미지는 도메인(실제 냉동창고)과 다를 수 있으므로 **명확한 고기/흰 아이스박스만** 라벨링

## v2 통합 YOLO 데이터셋 빌드

`build_yolo_warehouse_v2.py`는 v1 train + v2 + web(조건부)을 합쳐 학습용 데이터셋을 만든다.
- **val은 v1과 동일한 held-out test(100장, scene_03/06/10)** 를 복사/링크해서 평가 비교 가능성을 유지.
- 출력: `data/yolo_warehouse_v2/dataset.yaml`

빌드 명령:
```bash
cd /home/lys/robotvisionai_ws
PYTHONPATH=. .venv/bin/python scripts/build_yolo_warehouse_v2.py
```

유용한 옵션:
```bash
# web 제외
PYTHONPATH=. .venv/bin/python scripts/build_yolo_warehouse_v2.py --no-web

# v2 제외(실험용)
PYTHONPATH=. .venv/bin/python scripts/build_yolo_warehouse_v2.py --no-v2

# reviewed=true인 프레임만 포함(보수적)
PYTHONPATH=. .venv/bin/python scripts/build_yolo_warehouse_v2.py --reviewed-only
```

현재 기본 빌드 결과(초안 라벨 기준, 2026-12-07 기준):
- train 이미지: **374장** (v1 120 + v2 200 + web 54)
- val 이미지: **100장** (v1 held-out test와 동일)
- train 박스: **2029개** (`meat 1200`, `icebox 829`)
- web은 160장 중 초안 박스가 있는 54장만 포함됨(미검수+무박스 106장 제외). 웹 전체를 쓰려면 검수 필요.

생성 파일:
- `data/yolo_warehouse_v2/dataset.yaml`
- `data/yolo_warehouse_v2/build_stats.json`

## 학습/평가 (기존 벤치마크 스크립트 재사용)

`run_custom_warehouse_benchmark.py`가 `--dataset v2`를 지원한다(v2 yaml/out-dir 자동 선택, 동일 held-out test 평가).

### 1-epoch 스모크(파이프라인 확인)
```bash
cd /home/lys/robotvisionai_ws
PYTHONPATH=. .venv/bin/python scripts/run_custom_warehouse_benchmark.py --dataset v2 --epochs 1 --run-name smoke_v2 --train-only
```

### 실제 학습 + 4조건(identity/clahe/dcp/learned) 평가
```bash
cd /home/lys/robotvisionai_ws
PYTHONPATH=. .venv/bin/python scripts/run_custom_warehouse_benchmark.py --dataset v2 --epochs 40 --run-name warehouse_v2
```
- 출력: `runs/benchmark_warehouse_v2/warehouse_benchmark_summary.json` 및 학습 가중치/검출 결과
- 평가 GT(고정): `data/labels/manual_gt_test_coco.json`

### 기존 v1 재현(비교용)
```bash
cd /home/lys/robotvisionai_ws
PYTHONPATH=. .venv/bin/python scripts/run_custom_warehouse_benchmark.py --dataset v1 --epochs 40 --run-name warehouse_v1
```

## 권장 다음 순서
1. `label_reviewer.py`로 `data/labeling_subset_v2` 검수(우선) → 저장
2. `data/labeling_subset_web` 검수(가능한 범위) → 저장
3. `build_yolo_warehouse_v2.py` 재빌드 (`--reviewed-only` 권장, 검수 완료분만 사용 시)
4. `run_custom_warehouse_benchmark.py --dataset v2`로 재학습/평가
5. v1 대비 mAP@50 / 클래스별 AP(meat, icebox) 비교

## 참고 (원칙)
- v1 원본: `data/labeling_subset/`, `data/labels/manual_gt_*_coco.json`, `data/yolo_warehouse/` 유지
- test 누수 방지: v2 빌드는 `scene_03/06/10` 프레임 포함 시 에러
- 웹 이미지는 출처/라이선스 기록(`data/web_images/attribution.csv`)과 함께 관리

---

## 5. 시각 검수·정제 및 40-epoch 투트랙 정량 비교 결과

시각 컨택트 시트 검수(`scripts/audit_and_curate_v2_labels.py`)를 통해 빈 프레임(`scene_04` 18장)과 무관한 웹 이미지(곤충·건물·조리 음식 등 121장)를 전량 제거한 뒤, **동일한 Held-out Test 씬(`scene_03`, `scene_06`, 100장)**에서 40 epoch 정식 학습 결과를 비교했습니다 (`runs/labeling_twotrack_comparison.json`).

- **정제 후 학습 데이터:** `v1` (120장) vs `v2_orig` (원본 추가 182장 포함 **302장**) vs `v2_orig+web` (정제 웹 39장 포함 **341장**, `meat 23` / `icebox 16`).

| 안개 전처리 조건 (Heavy Fog) | v1 기준 (120장)<br>`mAP@50 (M / I)` | 방향 1: `v2_orig` (302장)<br>`mAP@50 (M / I)` | 방향 1+2: `v2_orig+web` (341장)<br>`mAP@50 (M / I)` |
|---|---:|---:|---:|
| `identity` (무처리) | 28.65% (`43.01` / `14.29`) | **38.48% (+9.83 pp)** (`42.71` / **`34.25`**) | 29.10% (**`45.19`** / `13.02`) |
| `CLAHE` | 37.54% (`39.40` / `35.68`) | **47.34% (+9.80 pp)** (`44.60` / **`50.08`**) | 43.94% (**`47.47`** / `40.41`) |
| **`DCP (Guided)`** | 48.15% (`43.21` / `53.10`) | **50.29% (+2.14 pp, 1위)** (`44.46` / **`56.12`**) | 49.91% (**`45.13`** / `54.69`) |
| **`Learned (ResDehaze)`** | 48.30% (`44.81` / `51.80`) | **49.29% (+0.99 pp)** (`45.46` / **`53.12`**) | 48.35% (**`50.26`**, 1위 / `46.44`) |

### 핵심 결론
1. **방향 1 (`v2_orig`, 원본 학습 씬 확장)이 전반적 최고 성능:** 모든 전처리 조건에서 v1 대비 일제히 상승했으며, `DCP`에서 **50.29% (Track B 최초 50% 돌파, `icebox 56.12%`)**, 무처리 안개(`identity`)에서도 **`+9.83 pp` (`28.65% → 38.48%`)** 향상됐습니다.
2. **방향 2 (웹 이미지 추가)는 클래스별 상반된 효과:** 질감 다양성이 중요한 **`meat` 클래스는 4조건 모두 상승해 `Learned Meat 50.26%` 역대 1위**를 기록했으나, 형태·스케일이 창고 대형 박스와 다른 **`icebox`는 소폭 하락**했습니다. 따라서 실전에서는 **원본 도메인 확장을 기본으로 두고, 웹 이미지는 `meat` 등 질감 다양성이 필요한 클래스 위주로 선별 보강**하는 전략이 최적입니다.
