#!/usr/bin/env python3
"""Generate an interactive annotated HTML breakdown + plain-text summary of the
teammate's 4-slide S07 English presentation.

Outputs:
    docs/slides/s07_4slide_annotated_guide.html
    docs/slides/s07_4slide_analysis_summary.txt
"""

from __future__ import annotations

import base64
from pathlib import Path
import cv2


ROOT = Path(__file__).resolve().parents[1]
FIG_PATH = ROOT / "docs" / "figures" / "fig1_defog_comparison.png"
OUT_HTML = ROOT / "docs" / "slides" / "s07_4slide_annotated_guide.html"
OUT_TXT = ROOT / "docs" / "slides" / "s07_4slide_analysis_summary.txt"


def img_uri(path: Path, quality: int = 88) -> str:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed to encode {path}")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


TEXT_SUMMARY = """================================================================================
S07 4장 영어 발표자료 — 데이터셋 기반 · 진행 방식 · 수치 원인 총정리
================================================================================

[0. 전체 데이터셋 중 이 4장이 다루는 정확한 위치]
- 배포 데이터셋: robotvision&ai_perception_dataset_for_stu (7개 시나리오 S01~S07, 총 7,028 RGB-D 쌍)
  · S01~S04: 진공포장 고기 (meat) 4개 장면  --> 이번 4장 발표에서 미포함 (우리 Track B 영역)
  · S05~S06: 스티로폼 아이스박스 (icebox) 2개 장면 --> 이번 4장 발표에서 미포함 (우리 Track B 영역)
  · S07_warehouse_entry_30s (= 제작본 scene_10): 창고 진입 30초, RGB 860장 + Depth 860장
    --> ★ 이번 4장 발표는 오직 S07 1개 시나리오만 기반으로 진행됨!
- 왜 S07만 골랐는가?
  · 7개 시나리오 중 사전학습 YOLOv8n(COCO 80클래스)이 별도 재학습 없이 검출할 수 있는
    '사람(person)'이 등장하는 유일한 시나리오이기 때문.
- S07(860프레임) 중 실제로 평가에 쓴 프레임 구간:
  · 1~51프레임 (51장, 약 1.7초): 사람이 뚜렷이 등장하는 구간 → 수동 주석 + 보간으로 잠정 GT(51박스) 제작
    ==> 검출(mAP@50) 평가에 사용 (51 positive frames)
  · 68~100프레임 (33장): 사람이 화면에서 사라진 구간 (음성 프레임)
    ==> 추적(HOTA/MOTA/IDF1) 평가 시 1~51에 합쳐 총 84프레임으로 사용 (오검출 FP 확인 목적)
  · 52~67프레임 및 101~860프레임: 이번 4장 정량 평가에서 제외됨.
  · FPS 측정: GPU에서 100프레임 × 3회 반복 측정 (영상 디스크 입출력 I/O 제외).

--------------------------------------------------------------------------------
[슬라이드 1 | 01 / INTRODUCTION — Why Does Fog Matter for Visual Perception?]
--------------------------------------------------------------------------------
1) 슬라이드 내용 요약
   - 문제 동기: 안개는 영상 대비를 낮추고 객체 경계를 가려 검출 누락과 추적 불안정을 유발할 수 있음.
   - 목표: 안개 낀 RGB 프레임을 전처리(Identity / CLAHE / DCP / Learned)해 인지 성능을 개선.
   - 우측 이미지: S07 동일 프레임(Frame 36, 41, 45, 75)에 4가지 전처리를 적용한 비교 몽타주.

2) 기존 데이터셋 기반 & 진행 방식
   - S07의 합성 강한 안개(heavy synthetic fog) RGB 프레임 중 동일 시점 4장을 뽑아
     Identity(원본), CLAHE, DCP, Learned 출력을 나란히 배치.
   - 같은 프레임·같은 구도를 써야 시각적 공정 비교가 성립함.

3) 왜 저렇게 보이나? (시각적 원인)
   - Identity: 백색 대기광(airlight)이 전체 화면에 덮여 금속 문과 사람 윤곽이 뿌옇게 흐려짐.
   - CLAHE: 밝기 히스토그램 대비만 올려 약간 선명해지나 안개 막 자체는 남아 있음.
   - DCP: 물리적 대기 산란 모델로 안개를 강하게 걷어내 윤곽이 가장 뚜렷하지만,
     금속 문·어두운 옷 영역의 투과율 t(x)가 과소 추정되어 화면이 전반적으로 어두워짐(과암부화).
   - Learned: 딥러닝 복원으로 색감은 가장 자연스럽지만 경계 대비 강도는 DCP보다 부드러움.

4) 주의할 점 / 체크포인트
   - 이 단계는 '일반적 문제 동기'이므로 S07에서 이미 증명됐다고 말하면 안 됨.
   - 우측 하단 페이지 번호가 '1 / 4'에서 줄바꿈('1/\n4') 되는 사소한 PPT 텍스트박스 폭 버그 수정 권장.

--------------------------------------------------------------------------------
[슬라이드 2 | 02 / PROBLEM FORMULATION — Can Defogging Improve Detection and Tracking?]
--------------------------------------------------------------------------------
1) 슬라이드 내용 요약
   - Q1 Detection: 전처리가 사람 검출 정확도를 높이는가? → mAP@50, mAP@50:95
   - Q2 Tracking: 놓친 트랙을 줄이고 추적 품질을 높이는가? → MOTA, IDF1, HOTA
   - Q3 Efficiency: 정확도 향상을 위해 속도를 얼마나 희생하는가? → FPS

2) 왜 이렇게 설계했는가?
   - 막연한 "안개 제거가 좋다"를 측정 가능한 3개 축(검출 / 추적 / 속도)으로 분리해
     슬라이드 4의 3개 결과(mAP@50 그래프 / HOTA 그래프 / 하단 FPS 바)와 1:1 매칭.
   - 성능 수치를 슬라이드 2에 미리 넣지 않고 슬라이드 4로 넘겨 역할 분리.

3) 주의할 점 / 숨겨진 한계
   - Q2 추적에서 이번 S07 GT는 '사람 1명(single person)'만 등장하므로 ID Switch(IDSW)가 원래 0임.
     따라서 발표 시 "ID 스위치가 줄어서 추적이 좋아졌다"고 말하면 틀림!
     ("놓치던 프레임(FN)이 줄어서 검출 연속성과 MOTA/HOTA가 올랐다"가 정확한 설명)
   - 맑은 날(Clear) 전처리 역효과 검증과 S01~S06 물류 객체(고기·아이스박스)는 이 4장의 질문 범위 밖임.

--------------------------------------------------------------------------------
[슬라이드 3 | 03 / METHODOLOGY — One Pipeline, Four Preprocessing Methods]
--------------------------------------------------------------------------------
1) 슬라이드 내용 요약
   - 5단계 흐름: S07 RGB (Synthetic fog) → Preprocess (Identity/CLAHE/DCP/Learned)
     → Detect (YOLOv8n, Person) → Track (SORT / ByteTrack) → Evaluate (Accuracy + FPS)
   - 데이터/평가 범위: 860 RGB + 860 Depth | 잠정 GT: 사람 박스 51개
     · 검출 평가: 51 positive frames (1~51)
     · 추적 평가: 84 evaluation frames (1~51 + 사람 없는 68~100)
   - Depth: 주 입력이 아닌 보조 거리·유효 픽셀 분석용.

2) 기존 데이터셋에서 어떻게 진행했는가?
   - 학생 배포본 S07에는 정답 라벨(GT)이 없으므로(labels_available: false),
     발표자가 초반 1~51프레임에 대해 일부 수동 라벨링 + 프레임 간 선형 보간으로 51개 사람 박스(잠정 GT)를 직접 제작.
   - 검출기(YOLOv8n) 가중치를 재학습 없이 완전 고정해 공정 비교 조건(Control)을 맞춤.
   - 추적기 평가에서는 사람이 없는 68~100프레임(33장)을 추가로 넣어, 빈 화면에서 오검출(FP)이
     유령 트랙을 만들어내는지까지 확인.

3) 왜 51프레임과 84프레임이 다른가?
   - 검출 mAP는 정답 박스가 있는 1~51프레임(51장)만 대상으로 산출.
   - 추적 지표(MOTA/HOTA)는 빈 구간(68~100)의 False Positive까지 페널티로 잡기 위해 84장으로 확장.
   - 따라서 두 수치를 '완전히 동일한 프레임 집합에서 나온 값'이라고 말하면 안 됨.

4) Depth가 보조 위치인 이유
   - YOLOv8n은 3채널 RGB만 입력받음. Depth(.npy)는 GT 박스 내부 거리와 유효 픽셀 비율(약 55%) 확인용.
   - Depth 결측(0)은 금속 반사·질감 부족 영향도 크므로 "Depth 결측 = 안개 농도"라고 단정하면 안 됨.

--------------------------------------------------------------------------------
[슬라이드 4 | 04 / VERIFICATION — DCP Improves Accuracy, but Reduces Speed]
--------------------------------------------------------------------------------
1) 슬라이드 핵심 수치
   - Detection mAP@50 (%):
     · Identity 73.44% | CLAHE 87.79% (+14.35 pp) | DCP 93.36% (+19.92 pp) | Learned 85.54% (+12.10 pp)
   - Tracking HOTA (%, ByteTrack 기준):
     · Identity 60.55% | CLAHE 70.84% (+10.29 pp) | DCP 78.87% (+18.32 pp) | Learned 72.94% (+12.39 pp)
     · (참고 전체 표: DCP MOTA 90.20%, IDF1 94.85%)
   - 처리 속도 (FPS, GPU 100프레임×3회, I/O 제외):
     · Identity 76.88 FPS | CLAHE 38.37 FPS | Learned 34.99 FPS | DCP 7.96 FPS (-89.65%)

2) ★ 왜 저런 수치가 나왔는가? (핵심 원인 4가지)
   ① 왜 DCP가 mAP@50 93.36% (+19.92 pp)로 압도적 1등인가?
      - 안개가 짙은 S07에서 사람(어두운 외투)과 안개 낀 회색 배경의 대비가 무너져 Identity는
        여러 프레임에서 사람을 놓침(73.44%).
      - DCP는 대기 산란광 A를 추정해 빼주므로, 화면이 다소 어두워지더라도 사람 실루엣의
        고주파 경계 대비(edge contrast)가 가장 강하게 살아나 YOLOv8n의 검출 신뢰도가 급상승함.
   ② 왜 우리 Track A 결과(14.81% → 22.88%)보다 팀원 S07 수치(73.44% → 93.36%)가 훨씬 높은가?
      - [중요! 발표·팀 논의 시 꼭 알아야 할 차이]
      - 첫째, 평가 클래스 차이: 팀원 S07은 크고 잘 보이는 'person 1개 클래스'만 평가했고,
        우리 Track A는 작고 가려진 'chair, laptop'까지 3클래스 평균을 냈기 때문에 절대 mAP가 다름.
      - 둘째, 평가 구간·GT 차이: 팀원 S07은 사람이 뚜렷한 초반 1~51프레임(51장, 수동+보간 잠정 GT)만
        평가했고, 우리 Track A는 전체 860프레임(stride=4, 215장, Teacher 참조 GT) 전체를 평가함.
      - ★ 하지만 핵심 경향('미학습 도메인 S07에서 DCP 1위 > Learned/CLAHE > Identity')은 100% 일치!
   ③ 왜 HOTA가 60.55% → 78.87% (+18.32 pp)로 같이 뛰었는가?
      - HOTA는 검출 정확도(DetA)와 연결 정확도(AssA)의 기하평균임.
      - 단일 사람(IDSW=0) 조건에서 DCP가 놓치던 사람(FN)을 대폭 줄여주자 DetA가 급상승했고,
        끊기던 트랙이 이어지면서 ByteTrack HOTA가 +18.32 pp 동반 상승함.
   ④ 왜 DCP 속도만 7.96 FPS로 폭락(-89.65%)했는가?
      - DCP는 1280×720 고해상도 전체에 패치 최소값(erosion) + Guided Filter(다중 박스 필터)를
        CPU 연산으로 수행해 프레임당 ~120ms 이상 소요됨.
      - 반면 CLAHE(38.37 FPS)는 OpenCV C++ LUT 기반, Learned(34.99 FPS)는 GPU 병렬 연산이라
        정확도와 속도의 절충안이 됨.

3) 이 결과의 한계 & 교수님 Q&A 방어 포인트
   - 한계 1: 합성 안개 + 단일 사람 + 51프레임(약 1.7초) 잠정 GT → 실제 안개·다중 객체 일반화 미검증.
   - 한계 2: 맑은 입력(Clear)에서의 전처리 역효과와 S01~S06 물류 객체(고기·아이스박스)는 미포함.
   - ★ Q&A 보완 답변 (우리 Track B 연결):
     "나머지 S01~S06(고기·아이스박스)은 조원 병행 트랙(Track B, 220장 장면 분리 자체 라벨링)으로 검증했으며,
      흰 아이스박스에서 +38.81 pp 복구 및 맑은 입력 -3.84~-8.16 pp 역효과를 확인해
      최종 시스템에는 안개 감지 기반 조건부 게이팅(Adaptive Gating)을 적용할 계획입니다."
================================================================================
"""


def build_html(montage_uri: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>S07 4장 발표자료 — 슬라이드별 데이터 출처 · 진행 방식 · 수치 원인 오버레이 해설</title>
<style>
  :root {{
    --page-bg: #F3F5F8;
    --card-bg: #FFFFFF;
    --ink: #111827;
    --body: #334155;
    --muted: #64748B;
    --line: #E2E8F0;
    --accent: #1B4FD8;
    --accent-soft: #EEF3FE;
    --teal: #0F766E;
    --teal-soft: #F0FDFA;
    --amber: #B45309;
    --amber-soft: #FFFBEB;
    --red: #B91C1C;
    --red-soft: #FEF2F2;
    --slide-bg: #0D223A;
    --slide-card: #1C3952;
    --slide-teal: #2DD4BF;
    --slide-gold: #F5B041;
    --sans: "NanumBarunGothic", "NanumSquare_ac", "Noto Sans CJK KR", sans-serif;
    --display: "NanumSquare_ac", "NanumBarunGothic", sans-serif;
    --mono: "DejaVu Sans Mono", "NanumGothicCoding", monospace;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: var(--sans);
    background: var(--page-bg);
    color: var(--ink);
    line-height: 1.66;
    letter-spacing: -0.012em;
    word-break: keep-all;
    padding-bottom: 64px;
  }}
  code {{
    font-family: var(--mono);
    font-size: 0.88em;
    background: #F1F5F9;
    color: #0F172A;
    padding: 1px 5px;
    border-radius: 3px;
    letter-spacing: 0;
  }}
  /* Sticky top toolbar */
  .topbar {{
    position: sticky;
    top: 0;
    z-index: 100;
    background: rgba(255, 255, 255, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--line);
    padding: 12px 28px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
  }}
  .topbar-title {{
    font-family: var(--display);
    font-weight: 800;
    font-size: 16px;
    color: var(--ink);
  }}
  .topbar-nav {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .nav-link {{
    text-decoration: none;
    font-size: 13px;
    font-weight: 700;
    color: var(--body);
    padding: 5px 11px;
    border-radius: 6px;
    border: 1px solid var(--line);
    background: #FFF;
  }}
  .nav-link:hover {{ border-color: var(--accent); color: var(--accent); }}
  .toggle-btn {{
    cursor: pointer;
    font-family: var(--sans);
    font-size: 13px;
    font-weight: 700;
    padding: 6px 13px;
    border-radius: 6px;
    border: none;
    background: var(--accent);
    color: #FFF;
  }}
  .toggle-btn.off {{ background: #475569; }}

  .container {{
    max-width: 1140px;
    margin: 28px auto 0;
    padding: 0 24px;
  }}

  /* Dataset Overview Banner */
  .hero {{
    background: var(--card-bg);
    border: 1px solid var(--line);
    border-top: 4px solid var(--accent);
    border-radius: 10px;
    padding: 26px 30px;
    margin-bottom: 28px;
  }}
  .hero .kicker {{
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: 0.06em;
    margin-bottom: 6px;
  }}
  .hero h1 {{
    font-family: var(--display);
    font-size: 25px;
    font-weight: 800;
    line-height: 1.3;
    margin-bottom: 10px;
  }}
  .hero p {{
    font-size: 14.5px;
    color: var(--body);
    margin-bottom: 18px;
  }}

  /* Visual dataset map */
  .ds-map {{
    display: grid;
    grid-template-columns: 1.15fr 1.65fr;
    gap: 18px;
    margin-top: 8px;
  }}
  .ds-box {{
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 15px 18px;
    background: #FAFBFC;
  }}
  .ds-box h3 {{
    font-family: var(--display);
    font-size: 14.5px;
    font-weight: 800;
    margin-bottom: 10px;
    color: var(--ink);
  }}
  .scene-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 10px;
  }}
  .sp {{
    font-family: var(--mono);
    font-size: 12px;
    padding: 4px 8px;
    border-radius: 5px;
    border: 1px solid var(--line);
    background: #FFF;
    color: var(--muted);
  }}
  .sp.active {{
    background: var(--accent);
    border-color: var(--accent);
    color: #FFF;
    font-weight: 700;
  }}
  .timeline {{
    display: flex;
    height: 30px;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid #CBD5E1;
    margin: 8px 0 10px;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
  }}
  .tl-seg {{
    display: flex;
    align-items: center;
    justify-content: center;
    white-space: nowrap;
    padding: 0 6px;
  }}
  .tl-pos {{ background: #1B4FD8; color: #FFF; width: 22%; }}
  .tl-gap {{ background: #E2E8F0; color: #475569; width: 10%; }}
  .tl-neg {{ background: #0F766E; color: #FFF; width: 18%; }}
  .tl-rest {{ background: #F1F5F9; color: #64748B; width: 50%; }}
  .ds-legend {{
    font-size: 12.8px;
    color: var(--body);
    line-height: 1.58;
  }}

  /* Slide Section Wrapper */
  .slide-section {{
    background: var(--card-bg);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 26px 28px;
    margin-bottom: 32px;
    box-shadow: 0 2px 12px rgba(15, 23, 42, 0.04);
  }}
  .sec-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1.5px solid var(--ink);
    padding-bottom: 10px;
    margin-bottom: 18px;
  }}
  .sec-header h2 {{
    font-family: var(--display);
    font-size: 20px;
    font-weight: 800;
  }}
  .sec-badge {{
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
    color: var(--accent);
    background: var(--accent-soft);
    padding: 3px 10px;
    border-radius: 99px;
  }}

  /* Faithful 16:9 Dark Slide Canvas with Overlay Pins */
  .slide-stage {{
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    background: var(--slide-bg);
    color: #F8FAFC;
    border-radius: 8px;
    overflow: hidden;
    padding: 4.5% 5.5% 3.5%;
    display: flex;
    flex-direction: column;
    box-shadow: 0 10px 28px rgba(13, 34, 58, 0.25);
    margin-bottom: 20px;
  }}
  .sl-kicker {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 13px;
    font-weight: 700;
    color: var(--slide-teal);
    letter-spacing: 0.08em;
    margin-bottom: 10px;
  }}
  .sl-kicker::before {{
    content: "";
    width: 4px;
    height: 22px;
    background: var(--slide-teal);
    display: inline-block;
  }}
  .sl-title {{
    font-size: 30px;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 22px;
    letter-spacing: -0.015em;
  }}
  .sl-foot {{
    margin-top: auto;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    color: #94A3B8;
  }}
  .sl-card {{
    background: var(--slide-card);
    border-radius: 10px;
    padding: 15px 20px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
  }}

  /* Interactive Overlay Pins right ON TOP of the slide */
  .pin-layer {{ transition: opacity 0.2s ease; }}
  body.hide-pins .pin-layer {{ opacity: 0; pointer-events: none; }}
  .pin {{
    position: absolute;
    z-index: 15;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(255, 251, 235, 0.96);
    color: #78350F;
    border: 2px solid #F59E0B;
    border-radius: 999px;
    padding: 4px 11px 4px 5px;
    font-size: 12px;
    font-weight: 800;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
    max-width: 310px;
    line-height: 1.3;
  }}
  .pin.blue {{
    background: rgba(238, 243, 254, 0.96);
    color: #1E3A8A;
    border-color: #3B82F6;
  }}
  .pin.red {{
    background: rgba(254, 242, 242, 0.96);
    color: #991B1B;
    border-color: #EF4444;
  }}
  .pin.teal {{
    background: rgba(240, 253, 250, 0.96);
    color: #115E59;
    border-color: #14B8A6;
  }}
  .pin-num {{
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background: #F59E0B;
    color: #FFF;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-family: var(--mono);
    font-size: 11px;
    flex-shrink: 0;
  }}
  .pin.blue .pin-num {{ background: #2563EB; }}
  .pin.red .pin-num {{ background: #DC2626; }}
  .pin.teal .pin-num {{ background: #0D9488; }}

  /* Slide-specific interior layouts */
  .s1-grid {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 28px; flex: 1; align-items: center; }}
  .s1-text p {{ font-size: 20px; line-height: 1.48; color: #E2E8F0; margin-bottom: 16px; }}
  .s1-goal {{ margin-top: 22px; color: var(--slide-teal); font-weight: 700; font-size: 15px; }}
  .s1-imgbox {{ background: #FFF; padding: 8px; border-radius: 4px; }}
  .s1-imgbox img {{ width: 100%; display: block; }}
  .s1-imgcap {{ font-size: 12px; color: #94A3B8; margin-top: 6px; }}

  .s2-rows {{ display: flex; flex-direction: column; gap: 14px; }}
  .s2-row {{ display: grid; grid-template-columns: 56px 140px 1fr; align-items: center; }}
  .s2-q {{ font-size: 20px; font-weight: 800; color: var(--slide-teal); }}
  .s2-name {{ font-size: 19px; font-weight: 800; color: #FFF; }}
  .s2-desc {{ font-size: 16px; color: #E2E8F0; }}
  .s2-metrics {{ margin-top: 20px; font-size: 16px; font-weight: 800; color: var(--slide-gold); }}

  .s3-flow {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; margin-bottom: 20px; }}
  .s3-step {{ background: var(--slide-card); border-radius: 10px; padding: 16px 14px; min-height: 112px; }}
  .s3-step h4 {{ color: var(--slide-teal); font-size: 16px; margin-bottom: 8px; }}
  .s3-step p {{ color: #E2E8F0; font-size: 13px; line-height: 1.45; }}

  .s4-charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 36px; margin-bottom: 22px; }}
  .s4-col h4 {{ color: var(--slide-teal); font-size: 16px; margin-bottom: 14px; }}
  .s4-bar-row {{ display: grid; grid-template-columns: 78px 1fr 56px; align-items: center; gap: 12px; margin-bottom: 16px; font-size: 14px; font-weight: 700; }}
  .s4-track {{ height: 18px; background: rgba(255,255,255,0.06); border-radius: 4px; overflow: hidden; }}
  .s4-fill {{ height: 100%; background: var(--slide-teal); border-radius: 4px; }}
  .s4-fill.win {{ background: var(--slide-gold); }}
  .s4-banner {{ color: var(--slide-gold); font-size: 15.5px; font-weight: 800; text-align: center; }}

  /* Breakdown cards beneath each slide */
  .breakdown-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 14px;
  }}
  .bd-card {{
    border: 1px solid var(--line);
    border-top: 3px solid var(--accent);
    border-radius: 8px;
    padding: 15px 18px;
    background: #FAFBFC;
  }}
  .bd-card.why {{ border-top-color: var(--teal); background: var(--teal-soft); }}
  .bd-card.warn {{ border-top-color: var(--amber); background: var(--amber-soft); }}
  .bd-card.diff {{ border-top-color: var(--red); background: var(--red-soft); }}
  .bd-card h3 {{
    font-family: var(--display);
    font-size: 14.5px;
    font-weight: 800;
    margin-bottom: 8px;
    color: var(--ink);
  }}
  .bd-card ul {{ padding-left: 17px; font-size: 13.6px; color: var(--body); }}
  .bd-card li {{ margin-bottom: 5px; }}

  /* Comparison table */
  .cmp-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
    margin-top: 12px;
  }}
  .cmp-table th {{
    text-align: left;
    padding: 8px 10px;
    border-top: 2px solid var(--ink);
    border-bottom: 1px solid var(--ink);
    background: #F8FAFC;
    font-weight: 800;
  }}
  .cmp-table td {{
    padding: 8px 10px;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
  }}
  .cmp-table tr.hl td {{ background: var(--accent-soft); font-weight: 700; }}
</style>
</head>
<body>

<div class="topbar">
  <div class="topbar-title">S07 4-Slide 발표자료 · 슬라이드별 오버레이 해설서</div>
  <div class="topbar-nav">
    <a class="nav-link" href="#dataset-map">데이터 범위</a>
    <a class="nav-link" href="#slide1">Slide 1</a>
    <a class="nav-link" href="#slide2">Slide 2</a>
    <a class="nav-link" href="#slide3">Slide 3</a>
    <a class="nav-link" href="#slide4">Slide 4</a>
    <a class="nav-link" href="#compare">Track A/B 대조</a>
    <button id="togglePinsBtn" class="toggle-btn" onclick="togglePins()">슬라이드 위 주석 핀 숨기기</button>
  </div>
</div>

<div class="container">

  <!-- 0. Dataset Provenance Map -->
  <section id="dataset-map" class="hero">
    <div class="kicker">00 · DATASET PROVENANCE &amp; SCOPE</div>
    <h1>이 4장 발표자료는 기존 데이터셋의 정확히 어디를 어떻게 쓴 것인가?</h1>
    <p>
      학생 배포본(<code>robotvision&amp;ai_perception_dataset_for_stu</code>)의 7개 시나리오(<code>S01</code>~<code>S07</code>, 총 7,028쌍) 중,
      <strong>오직 <code>S07_warehouse_entry_30s</code> (= 제작본 <code>scene_10</code>) 1개 장면만 추출</strong>해 진행한 독립 실험입니다.
      나머지 6개 장면(<code>S01</code>~<code>S06</code> 포장고기·아이스박스)은 COCO 사전학습 <code>YOLOv8n</code>이 인식하지 못하므로 이 4장에서는 제외되었고,
      오직 <strong>사람(<code>person</code>) 1명이 걸어 들어오는 초반 구간</strong>만 수동+보간 잠정 GT로 정량 평가했습니다.
    </p>

    <div class="ds-map">
      <div class="ds-box">
        <h3>① 7개 시나리오 중 사용 범위</h3>
        <div class="scene-pills">
          <span class="sp">S01 고기(복수·고정)</span>
          <span class="sp">S02 고기(단수·고정)</span>
          <span class="sp">S03 고기(단수·이동)</span>
          <span class="sp">S04 고기(복수·이동)</span>
          <span class="sp">S05 아이스박스(고정)</span>
          <span class="sp">S06 아이스박스(이동)</span>
          <span class="sp active">★ S07 창고 진입 30s (유일 사용)</span>
        </div>
        <div class="ds-legend">
          • <b>S01–S06 (미포함):</b> COCO에 클래스 없음 → 우리 <b>Track B</b>에서 220장 자체 라벨링으로 별도 해결.<br/>
          • <b>S07 (사용):</b> 유일하게 COCO 기본 클래스(<code>person</code>)가 등장하는 860프레임 합성 안개 시퀀스.
        </div>
      </div>

      <div class="ds-box">
        <h3>② S07 전체 860프레임 내부 구간 분해</h3>
        <div class="timeline">
          <div class="tl-seg tl-pos">1–51 (51f · 양성)</div>
          <div class="tl-seg tl-gap">52–67</div>
          <div class="tl-seg tl-neg">68–100 (33f · 음성)</div>
          <div class="tl-seg tl-rest">101–860 (760f · 미평가)</div>
        </div>
        <div class="ds-legend">
          • <b style="color:#1B4FD8;">1–51프레임 (51장, 약 1.7초):</b> 사람이 뚜렷이 보이는 구간. 일부 수동 주석 + 보간으로 잠정 GT(51박스) 제작 → <b>검출 mAP@50 평가 범위</b>.<br/>
          • <b style="color:#0F766E;">68–100프레임 (33장):</b> 사람이 사라진 빈 구간 → 앞의 51장과 합쳐 <b>총 84프레임으로 추적(HOTA/MOTA) 평가</b> (오검출 FP 체크).<br/>
          • <b>FPS 측정:</b> GPU에서 100프레임 × 3회 반복 측정 (영상 디스크 입출력 제외).
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 1 ==================== -->
  <section id="slide1" class="slide-section">
    <div class="sec-header">
      <h2>Slide 1 · 01 / INTRODUCTION — Why Does Fog Matter for Visual Perception?</h2>
      <span class="sec-badge">도입 · 동일 프레임 4조건 시각 비교</span>
    </div>

    <div class="slide-stage">
      <div class="sl-kicker">01 / INTRODUCTION</div>
      <div class="sl-title">Why Does Fog Matter for Visual Perception?</div>
      <div class="s1-grid">
        <div class="s1-text">
          <p>Fog reduces image contrast and obscures object boundaries.</p>
          <p>This can cause missed detections and unstable tracking.</p>
          <div class="sl-card s1-goal">Goal &nbsp; Improve perception by preprocessing foggy RGB frames</div>
        </div>
        <div>
          <div class="s1-imgbox"><img src="{montage_uri}" alt="S07 preprocessing montage" /></div>
          <div class="s1-imgcap">S07 preprocessing examples (source report)</div>
        </div>
      </div>
      <div class="sl-foot">
        <span>S07 synthetic fog · Independent experiment · YOLOv8n + ByteTrack</span>
        <span>1 / 4</span>
      </div>

      <!-- Overlay Pins -->
      <div class="pin-layer">
        <div class="pin blue" style="top: 28%; left: 31%;"><span class="pin-num">1</span>일반적 문제 동기 (아직 증명 전!)</div>
        <div class="pin teal" style="top: 23%; right: 6%;"><span class="pin-num">2</span>S07 동일 프레임 4조건 (DCP는 어두워짐 주의)</div>
        <div class="pin red" style="bottom: 10%; right: 5%;"><span class="pin-num">3</span>원본 PPT '1/\n4' 줄바꿈 버그 수정 필요</div>
      </div>
    </div>

    <div class="breakdown-grid">
      <div class="bd-card">
        <h3>① 기존 데이터셋 기반 &amp; 진행 방식</h3>
        <ul>
          <li><code>S07_warehouse_entry_30s</code>의 합성 강한 안개 RGB 프레임(원본 PPT 기준 Frame 36, 41, 45, 75)에 <code>Identity / CLAHE / DCP / Learned</code> 4종을 동일 적용.</li>
          <li>같은 프레임·같은 시야를 나란히 두어 전처리 간 시각 차이를 공정하게 비교.</li>
        </ul>
      </div>
      <div class="bd-card why">
        <h3>② 왜 저렇게 보이는가? (시각적 원인)</h3>
        <ul>
          <li><b>Identity:</b> 백색 대기 산란광이 전체 프레임을 덮어 금속 문과 사람 경계가 흐려짐.</li>
          <li><b>CLAHE:</b> 밝기 히스토그램 대비만 올려 약간 나아지나 안개 막은 그대로 남음.</li>
          <li><b>DCP:</b> 물리 모델로 안개를 강하게 제거해 윤곽이 가장 선명하지만, 금속 문·어두운 옷이 과하게 어두워지는 부작용(over-darkening) 발생.</li>
          <li><b>Learned:</b> 색감은 가장 자연스럽지만 경계 대비 강도는 DCP보다 부드러움.</li>
        </ul>
      </div>
      <div class="bd-card warn" style="grid-column: 1 / -1;">
        <h3>③ 발표·수정 시 주의 포인트</h3>
        <ul>
          <li>왼쪽 문구("missed detections and unstable tracking")는 <b>연구 동기</b>이지 S07에서 미리 증명된 결과가 아님. 또한 DCP가 선명해 보인다고 "무조건 최고"라고 단정하지 말 것.</li>
          <li>원본 PPT 우측 하단 페이지 번호 박스가 좁아 <code>1/</code>과 <code>4</code>가 두 줄로 깨져 있으므로 텍스트 박스 폭을 넓혀 한 줄(<code>1 / 4</code>)로 수정 권장.</li>
        </ul>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 2 ==================== -->
  <section id="slide2" class="slide-section">
    <div class="sec-header">
      <h2>Slide 2 · 02 / PROBLEM FORMULATION — Can Defogging Improve Detection and Tracking?</h2>
      <span class="sec-badge">연구 질문 Q1~Q3 · 평가 지표 매핑</span>
    </div>

    <div class="slide-stage">
      <div class="sl-kicker">02 / PROBLEM FORMULATION</div>
      <div class="sl-title">Can Defogging Improve Detection and Tracking?</div>
      <div class="s2-rows">
        <div class="sl-card s2-row"><span class="s2-q">Q1</span><span class="s2-name">Detection</span><span class="s2-desc">Does preprocessing increase person detection accuracy?</span></div>
        <div class="sl-card s2-row"><span class="s2-q">Q2</span><span class="s2-name">Tracking</span><span class="s2-desc">Does it reduce missed tracks and improve tracking quality?</span></div>
        <div class="sl-card s2-row"><span class="s2-q">Q3</span><span class="s2-name">Efficiency</span><span class="s2-desc">How much speed is lost for each accuracy gain?</span></div>
      </div>
      <div class="s2-metrics">Metrics: mAP@50 / mAP@50:95 &nbsp;•&nbsp; MOTA / IDF1 / HOTA &nbsp;•&nbsp; FPS</div>
      <div class="sl-foot">
        <span>S07 synthetic fog · Independent experiment · YOLOv8n + ByteTrack</span>
        <span>2 / 4</span>
      </div>

      <div class="pin-layer">
        <div class="pin blue" style="top: 28%; right: 6%;"><span class="pin-num">1</span>사람(person) 1개 클래스로 한정</div>
        <div class="pin red" style="top: 47%; right: 6%;"><span class="pin-num">2</span>단일 사람 GT → IDSW=0 (놓침 감소가 핵심!)</div>
        <div class="pin" style="bottom: 18%; right: 6%;"><span class="pin-num">3</span>Slide 4의 3개 결과와 1:1 정확히 대응</div>
      </div>
    </div>

    <div class="breakdown-grid">
      <div class="bd-card">
        <h3>① 진행 방식 &amp; 설계 의도</h3>
        <ul>
          <li>"안개 제거가 좋은가?"를 측정 가능한 3개 차원(<b>Q1 검출 → mAP</b>, <b>Q2 추적 → MOTA/IDF1/HOTA</b>, <b>Q3 효율 → FPS</b>)으로 분리.</li>
          <li>이 장에 결과 수치를 미리 쓰지 않고 Slide 4로 분리해 논리 흐름을 명확히 유지.</li>
        </ul>
      </div>
      <div class="bd-card why">
        <h3>② 왜 Q2 문구를 "reduce missed tracks"로 썼는가?</h3>
        <ul>
          <li>S07 초반 GT에는 <b>사람이 딱 1명</b>뿐이라 서로 교차하며 ID가 뒤바뀔(ID Switch) 상대가 없음(전 조건 <code>IDSW = 0</code>).</li>
          <li>따라서 추적 성능 개선의 원인은 ID 스위치 감소가 아니라 <b>검출 누락(FN) 감소에 따른 트랙 끊김 완화</b>임.</li>
        </ul>
      </div>
      <div class="bd-card warn" style="grid-column: 1 / -1;">
        <h3>③ 빠진 축(Q&amp;A 대비 포인트)</h3>
        <ul>
          <li>맑은 날(Clear) 전처리 역효과 검증, <code>PSNR/SSIM</code> 화질 비교, <code>S01–S06</code> 고기·아이스박스 검출은 이 4장에 없으므로 질의응답 시 우리 Track A/B 통합 보고서 수치로 보완 답변 준비 필요.</li>
        </ul>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 3 ==================== -->
  <section id="slide3" class="slide-section">
    <div class="sec-header">
      <h2>Slide 3 · 03 / METHODOLOGY — One Pipeline, Four Preprocessing Methods</h2>
      <span class="sec-badge">5단계 파이프라인 · 51f vs 84f 표본 분리</span>
    </div>

    <div class="slide-stage">
      <div class="sl-kicker">03 / METHODOLOGY</div>
      <div class="sl-title">One Pipeline, Four Preprocessing Methods</div>
      <div class="s3-flow">
        <div class="s3-step"><h4>S07 RGB</h4><p>Synthetic fog</p></div>
        <div class="s3-step"><h4>Preprocess</h4><p>Identity / CLAHE<br/>DCP / Learned</p></div>
        <div class="s3-step"><h4>Detect</h4><p>YOLOv8n<br/>Person</p></div>
        <div class="s3-step"><h4>Track</h4><p>SORT / ByteTrack</p></div>
        <div class="s3-step"><h4>Evaluate</h4><p>Accuracy + FPS</p></div>
      </div>
      <div class="sl-card" style="margin-bottom:14px;">
        <div style="font-size:15.5px; font-weight:800; color:#FFF; margin-bottom:6px;">Dataset: 860 RGB + 860 Depth frames &nbsp;|&nbsp; Provisional GT: 51 person boxes</div>
        <div style="font-size:14.5px; color:#CBD5E1;">Detection: 51 positive frames &nbsp;|&nbsp; Tracking: 84 evaluation frames</div>
      </div>
      <div style="font-size:13.5px; color:#94A3B8;">Depth used for auxiliary distance and valid-pixel analysis.</div>
      <div class="sl-foot">
        <span>S07 synthetic fog · Independent experiment · YOLOv8n + ByteTrack</span>
        <span>3 / 4</span>
      </div>

      <div class="pin-layer">
        <div class="pin blue" style="top: 23%; left: 26%;"><span class="pin-num">1</span>유일한 변경 변수 (검출기 가중치 고정)</div>
        <div class="pin red" style="top: 56%; right: 6%;"><span class="pin-num">2</span>검출(1–51) ≠ 추적(1–51 + 68–100 빈 구간)</div>
        <div class="pin teal" style="bottom: 13%; right: 16%;"><span class="pin-num">3</span>Depth는 모델 입력 X, 거리 보조 분석만</div>
      </div>
    </div>

    <div class="breakdown-grid">
      <div class="bd-card">
        <h3>① 기존 데이터셋에서 어떻게 GT와 평가를 만들었나?</h3>
        <ul>
          <li>배포본 S07은 <code>labels_available: false</code>이므로, 발표자가 사람이 뚜렷한 <b>1~51프레임</b>에 대해 일부 수동 라벨링 + 프레임 간 보간으로 <b>51개 사람 박스(잠정 GT)</b>를 직접 제작.</li>
          <li><code>YOLOv8n</code> 가중치는 재학습 없이 고정하고 앞단 전처리 4종만 교체해 공정 비교.</li>
        </ul>
      </div>
      <div class="bd-card why">
        <h3>② 왜 검출은 51프레임, 추적은 84프레임인가?</h3>
        <ul>
          <li><b>검출 51장(1–51):</b> 정답 사람 박스가 존재하는 양성 프레임에서만 <code>mAP@50</code> 산출.</li>
          <li><b>추적 84장(1–51 + 68–100):</b> 사람이 사라진 빈 구간 33장을 더해, 빈 화면에서 오검출(FP)로 유령 트랙이 생기는지까지 검증.</li>
          <li><b>Depth 위치:</b> YOLOv8n은 RGB 3채널만 받으며, Depth는 GT 박스 내부 거리·유효율 확인용 보조 자료(결측=안개 농도로 단정 금지).</li>
        </ul>
      </div>
    </div>
  </section>

  <!-- ==================== SLIDE 4 ==================== -->
  <section id="slide4" class="slide-section">
    <div class="sec-header">
      <h2>Slide 4 · 04 / VERIFICATION — DCP Improves Accuracy, but Reduces Speed</h2>
      <span class="sec-badge">핵심 결과 · 왜 저 수치가 나왔는가</span>
    </div>

    <div class="slide-stage">
      <div class="sl-kicker">04 / VERIFICATION</div>
      <div class="sl-title">DCP Improves Accuracy, but Reduces Speed</div>
      <div class="s4-charts">
        <div class="s4-col">
          <h4>Detection mAP@50 (%)</h4>
          <div class="s4-bar-row"><span>Identity</span><div class="s4-track"><div class="s4-fill" style="width:73.44%"></div></div><span>73.44</span></div>
          <div class="s4-bar-row"><span>CLAHE</span><div class="s4-track"><div class="s4-fill" style="width:87.79%"></div></div><span>87.79</span></div>
          <div class="s4-bar-row"><span>DCP</span><div class="s4-track"><div class="s4-fill win" style="width:93.36%"></div></div><span>93.36</span></div>
          <div class="s4-bar-row"><span>Learned</span><div class="s4-track"><div class="s4-fill" style="width:85.54%"></div></div><span>85.54</span></div>
        </div>
        <div class="s4-col">
          <h4>Tracking HOTA (%)</h4>
          <div class="s4-bar-row"><span>Identity</span><div class="s4-track"><div class="s4-fill" style="width:60.55%"></div></div><span>60.55</span></div>
          <div class="s4-bar-row"><span>CLAHE</span><div class="s4-track"><div class="s4-fill" style="width:70.84%"></div></div><span>70.84</span></div>
          <div class="s4-bar-row"><span>DCP</span><div class="s4-track"><div class="s4-fill win" style="width:78.87%"></div></div><span>78.87</span></div>
          <div class="s4-bar-row"><span>Learned</span><div class="s4-track"><div class="s4-fill" style="width:72.94%"></div></div><span>72.94</span></div>
        </div>
      </div>
      <div class="sl-card s4-banner">DCP: +19.92 pp mAP@50, +18.32 pp HOTA &nbsp;|&nbsp; 7.96 FPS vs 76.88 FPS baseline</div>
      <div class="sl-foot">
        <span>S07 synthetic fog · Independent experiment · YOLOv8n + ByteTrack</span>
        <span>4 / 4</span>
      </div>

      <div class="pin-layer">
        <div class="pin" style="top: 52%; left: 32%;"><span class="pin-num">1</span>DCP 경계 대비 극대화 → +19.92 pp 1위</div>
        <div class="pin teal" style="top: 52%; right: 6%;"><span class="pin-num">2</span>FN 감소 → DetA 상승 → HOTA +18.32 pp</div>
        <div class="pin red" style="bottom: 11%; right: 7%;"><span class="pin-num">3</span>CPU Guided Filter 연산 → 속도 -89.65% 폭락</div>
      </div>
    </div>

    <div class="breakdown-grid">
      <div class="bd-card why">
        <h3>① 왜 DCP가 검출(93.36%)과 추적(78.87%) 1위인가?</h3>
        <ul>
          <li><b>검출 (+19.92 pp):</b> S07은 짙은 백색 안개 속에 어두운 외투의 작업자가 등장함. <code>DCP</code>가 대기 산란광을 강하게 빼내면서 사람 실루엣과 배경 사이의 경계 대비가 극대화되어 <code>YOLOv8n</code>의 미검출이 대폭 감소.</li>
          <li><b>추적 (+18.32 pp):</b> <code>HOTA</code>는 검출 정확도(DetA)와 연결 정확도(AssA)의 결합 지표. <code>IDSW=0</code> 조건에서 미검출(FN)이 줄자 트랙이 끊기지 않아 <code>MOTA 90.20% / IDF1 94.85% / HOTA 78.87%</code>로 동반 상승.</li>
        </ul>
      </div>
      <div class="bd-card diff">
        <h3>② 왜 DCP 속도만 7.96 FPS(-89.65%)로 느려졌나?</h3>
        <ul>
          <li><code>DCP</code>는 매 프레임 <code>1280×720</code> 전체 픽셀에 <code>15×15</code> 최소값 필터 + 다중 박스 필터 기반 <code>Guided Filter</code>를 CPU로 계산해 프레임당 120ms 이상 소요.</li>
          <li>반면 <code>CLAHE (38.37 FPS)</code>는 C++ LUT 연산, <code>Learned (34.99 FPS)</code>는 GPU 병렬 연산이라 속도를 고려하면 현실적 대안이 됨.</li>
        </ul>
      </div>
      <div class="bd-card warn" style="grid-column: 1 / -1;">
        <h3>③ 한계 고지 (발표 시 반드시 짚어야 할 선 긋기)</h3>
        <ul>
          <li><code>%p(pp)</code>는 퍼센트 값의 단순 차이이지 상대 증가율이 아님(<code>73.44 → 93.36</code>은 <code>+19.92 pp</code>).</li>
          <li>이 결과는 <b>합성 안개 + 단일 사람 + 51프레임 잠정 GT</b> 기준이므로, 실제 실측 안개·다중 객체·실시간 카메라 환경 일반화는 아직 검증되지 않았음을 솔직히 밝혀야 함.</li>
        </ul>
      </div>
    </div>
  </section>

  <!-- ==================== COMPARISON WITH OUR TRACK A/B ==================== -->
  <section id="compare" class="slide-section">
    <div class="sec-header">
      <h2>핵심 비교 · 왜 팀원 S07 수치(93.36%)와 우리 Track A 수치(22.88%)가 다른가?</h2>
      <span class="sec-badge">팀 내부 정렬 &amp; 교수 Q&amp;A 대비</span>
    </div>
    <p style="font-size:14.2px; color:var(--body); margin-bottom:12px;">
      같은 <code>S07 (= scene_10)</code> 영상을 썼는데 절대 숫자가 크게 다른 이유는 <strong>실험이 틀려서가 아니라 평가 대상 클래스·프레임 범위·GT 정의가 다르기 때문</strong>입니다.
      오히려 <strong>두 독립 실험 모두 "미학습 도메인 S07에서 DCP가 검출·추적 1위이며 속도 대가가 크다"는 동일한 결론</strong>에 도달했습니다.
    </p>

    <table class="cmp-table">
      <thead>
        <tr>
          <th style="width:18%;">비교 항목</th>
          <th style="width:27%;">팀원 S07 독립 실험 (이번 4장)</th>
          <th style="width:27%;">우리 Track A (<code>scene_10</code>)</th>
          <th style="width:28%;">우리 Track B (<code>scene_03, 06</code>)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><b>대상 시나리오</b></td>
          <td><code>S07</code> 1개 (초반 1–51f / 추적 84f)</td>
          <td><code>scene_10 (=S07)</code> 전체 (stride=4, 215f)</td>
          <td><code>S01–S06</code> (Train 120f → Test <code>S03, S06</code> 80f)</td>
        </tr>
        <tr>
          <td><b>평가 클래스</b></td>
          <td><code>person</code> <b>1개 클래스</b> (크고 잘 보임)</td>
          <td><code>person, chair, laptop</code> <b>3클래스 평균</b></td>
          <td><code>meat, icebox</code> <b>자체 라벨링 2클래스</b></td>
        </tr>
        <tr>
          <td><b>GT 생성 방식</b></td>
          <td>초반 51장 수동 + 보간 잠정 GT</td>
          <td>맑은 원본 Teacher(<code>yolov8m</code>)+ByteTrack</td>
          <td>장면 분리 220장 부분집합 + 웹 검수기</td>
        </tr>
        <tr class="hl">
          <td><b>Heavy Fog mAP@50</b></td>
          <td><code>73.44% → DCP 93.36% (+19.92 pp)</code></td>
          <td><code>14.81% → DCP 22.88% (+8.07 pp)</code></td>
          <td><code>28.65% → Learned 48.30% / DCP 48.15%</code></td>
        </tr>
        <tr class="hl">
          <td><b>Tracking HOTA</b></td>
          <td><code>60.55% → DCP 78.87% (+18.32 pp)</code></td>
          <td><code>39.51% (SORT) → DCP+ByteTrack 55.30%</code></td>
          <td>흰 아이스박스 단독 <code>14.29% → 53.10% (+38.81 pp)</code></td>
        </tr>
        <tr>
          <td><b>핵심 공통 결론</b></td>
          <td colspan="3"><b>① 미학습 도메인(S07)에서 DCP가 검출·추적 1위지만 FPS 손실이 가장 큼 (~7–8 FPS).</b><br/>
          <b>② Track B 추가 증명:</b> 동일 창고 도메인에선 <code>Learned</code>가 2배 빠르면서 1위이며, 맑은 날 역효과 때문에 <b>조건부 게이팅(Adaptive Gating)</b>이 필수!</td>
        </tr>
      </tbody>
    </table>
  </section>

</div>

<script>
function togglePins() {{
  const body = document.body;
  const btn = document.getElementById('togglePinsBtn');
  body.classList.toggle('hide-pins');
  const hidden = body.classList.contains('hide-pins');
  btn.textContent = hidden ? '슬라이드 위 주석 핀 다시 보기' : '슬라이드 위 주석 핀 숨기기';
  btn.classList.toggle('off', hidden);
}}
</script>
</body>
</html>
"""


def main() -> None:
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    montage_uri = img_uri(FIG_PATH)
    OUT_HTML.write_text(build_html(montage_uri), encoding="utf-8")
    OUT_TXT.write_text(TEXT_SUMMARY.strip() + "\n", encoding="utf-8")
    print(f"Generated HTML: {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    print(f"Generated TXT:  {OUT_TXT} ({OUT_TXT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
