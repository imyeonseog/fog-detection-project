# GitHub 협업 및 Kaggle GPU 실행 가이드

노션 「1단계: 환경 준비」 매뉴얼에 맞춰 로컬 GitHub 개발과 Kaggle T4 x2 실행을 연결하는 실전 가이드입니다.

---

## 1. GitHub 저장소 관리 규칙

코드의 단일 원본(Single Source of Truth)은 항상 **GitHub 저장소**입니다. Kaggle 노트북 안에서 코드를 직접 수정하면 세션 종료 시 유실되기 쉬우므로, **로컬 PC에서 수정 → commit/push → Kaggle에서 `git pull` 후 실행** 흐름을 지킵니다.

### 최초 원격 저장소 연결 및 푸시
```bash
# 1. GitHub에서 새 저장소 생성 (예: robotvisionai_ws, Private 권장)
# 2. 로컬 저장소에 원격 연결 후 push
git remote add origin https://github.com/<계정>/<저장소>.git
git branch -M main
git push -u origin main
```

### Git에 올릴 파일 vs 제외할 파일 (`.gitignore` 적용済み)
- **Git에 포함**: `fogdet/`, `configs/`, `scripts/`, `tests/`, `notebooks/`, `docs/`(보고서·분할표·그림), `requirements.txt`, `README.md`
- **Git에서 제외**: `.venv/`, `data/`, `runs/`, `*.pt`, `*.pth`, `*.mp4`, `*.npy`, `*.zip` (대용량 데이터·체크포인트는 절대 커밋하지 않음)

---

## 2. Kaggle GPU T4 x2 사용 가이드

### 2.1 계정 및 노트북 준비 체크리스트
- [ ] 팀원 각자 [kaggle.com](https://www.kaggle.com) 가입 (1인 1계정 준수, 계정 공유 금지)
- [ ] `Profile → Settings → Phone Verification` 완료 (`+82` 국가번호 포함, VPN 해제)
- [ ] 새 노트북 생성 후 오른쪽 `Settings` 패널에서:
  - **Accelerator**: `GPU T4 x2`
  - **Internet**: `ON`
- [ ] `notebooks/kaggle_runner.ipynb`를 업로드하거나 셀을 그대로 실행

### 2.2 비공개 저장소 토큰 등록 (팀원 각자)
비공개 GitHub 저장소를 Kaggle에서 clone하려면 코드를 직접 적지 말고 Kaggle Secrets를 사용합니다.
1. GitHub `Settings → Developer settings → Personal access tokens (Fine-grained)`에서 읽기 권한 토큰 발급
2. Kaggle 노트북 메뉴 `Add-ons → Secrets → Add a new secret`
3. Label: `GITHUB_TOKEN`, Value: 발급한 토큰 저장

### 2.3 데이터셋 업로드 및 공유
| 데이터 | Kaggle 업로드/연결 방법 | 비고 |
|---|---|---|
| 제공 데이터셋 (`robotvision&ai_perception_dataset`) | 팀원 1명이 **Private Dataset**으로 zip 업로드 | 절대 Public 전환 금지 |
| RESIDE-6K (학습용) | 공개 데이터셋 `kmljts/reside-6k`를 `Add Input`으로 직접 연결 | 1.63 GB, DehazeFormer 논문 구성 |

- **주의**: 노트북을 공유해도 **비공개 데이터셋 권한은 별도**입니다. 데이터셋 페이지의 `Settings → Sharing`에서 팀원을 `Can view` 이상으로 추가하세요.
- **경로 규칙**: `/kaggle/input/...`는 읽기 전용입니다. 출력(`out_dir`)은 반드시 `/kaggle/working/...` 아래에 저장하세요 (`configs/*_kaggle.yaml` 이미 반영됨).

### 2.4 12시간 세션 제한 & 체크포인트 자동 재개
`fogdet/train_defog.py`는 매 epoch마다 `ckpt_last.pt`(모델, optimizer, scheduler, epoch, best_psnr)를 저장하며, 시작 후 **11시간(`time_limit_hours: 11.0`)**이 지나면 12시간 강제 종료 전에 스스로 멈춥니다.
1. 장시간 학습은 `Save Version → Save & Run All`로 백그라운드 실행합니다.
2. 11시간 후 중단되면, 다음 노트북 버전에서 `Add Input`으로 이전 버전의 Output을 연결하고:
   ```bash
   python -m fogdet.train_defog \
     --config configs/train_learned_kaggle_reside.yaml \
     --resume /kaggle/input/<이전버전출력>/runs/train_reside6k/ckpt_last.pt
   ```
   로 이어서 학습합니다.

### 2.5 주간 GPU 쿼터 관리 & 트러블슈팅
- **세션 종료 필수**: 작업이 끝나면 브라우저 탭만 닫지 말고 세션 메뉴에서 **Stop session**을 반드시 누르세요.
- **GPU 사용량 분산**: 주간 30시간 한도는 실행한 계정에서 차감되므로 팀원끼리 실행을 분담합니다.

| 증상 | 원인 | 해결 방법 |
|---|---|---|
| Accelerator에 GPU 안 보임 | 휴대전화 미인증 | 계정 Settings에서 Phone Verification 완료 |
| `pip install` / `git clone` 실패 | Internet 꺼짐 | Settings 패널에서 Internet ON |
| `Read-only file system` | `/kaggle/input`에 쓰기 시도 | `out_dir`을 `/kaggle/working/...`로 변경 |
| `FileNotFoundError` | input 하위 경로 추측 | `glob.glob("/kaggle/input/**/scene_10", recursive=True)`로 확인 |
| GPU 세션 추가 실행 불가 | 계정당 대화형 GPU 세션 1개 제한 | 다른 탭 세션 Stop 또는 Save & Run All 사용 |
