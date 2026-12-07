#!/usr/bin/env python3
"""Build a clean, minimalist engineering/research-lab 16:9 presentation (HTML + PDF).

Design philosophy:
- Swiss-grid typography, crisp white canvas (#FFFFFF), deep graphite ink (#111318),
  single deep cobalt accent (#1B4FD8), hairline rules instead of bubbly rounded cards.
- Booktabs-style tables, large readable figures, natural concise Korean wording.

Usage:
    .venv/bin/python scripts/build_slides.py
Outputs:
    docs/slides/fogdet_slides.html
    docs/slides/fogdet_slides.pdf
"""

from __future__ import annotations

import base64
import subprocess
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
SLIDE_DIR = ROOT / "docs" / "slides"
OUT_HTML = SLIDE_DIR / "fogdet_slides.html"
OUT_PDF = SLIDE_DIR / "fogdet_slides.pdf"


def img_uri(filename: str, quality: int = 90) -> str:
    path = FIG_DIR / filename
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed to encode {path}")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


CSS = """
@page { size: 1280px 720px; margin: 0; }
:root {
  --bg: #FFFFFF;
  --surface: #F7F8FA;
  --ink: #111318;
  --body: #2D333B;
  --muted: #646D7A;
  --rule: #DCE1E8;
  --rule-strong: #111318;
  --accent: #1B4FD8;
  --accent-bg: #EEF3FE;
  --pos: #0F766E;
  --neg: #B91C1C;
  --neg-bg: #FEF2F2;
  --sans: "NanumBarunGothic", "NanumSquare_ac", "Noto Sans CJK KR", sans-serif;
  --display: "NanumSquare_ac", "NanumBarunGothic", sans-serif;
  --mono: "DejaVu Sans Mono", "NanumGothicCoding", monospace;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: #E5E8EE; }
body {
  font-family: var(--sans);
  color: var(--ink);
  letter-spacing: -0.012em;
  word-break: keep-all;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}

.slide {
  width: 1280px;
  height: 720px;
  background: var(--bg);
  position: relative;
  overflow: hidden;
  padding: 46px 68px 48px;
  page-break-after: always;
  break-after: page;
  display: flex;
  flex-direction: column;
}
@media screen {
  .slide { margin: 20px auto; box-shadow: 0 4px 24px rgba(17, 19, 24, 0.08); }
}

/* Top header strip */
.slide-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  border-bottom: 1px solid var(--rule);
  padding-bottom: 10px;
  margin-bottom: 16px;
}
.sec-label {
  font-size: 12.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--accent);
  text-transform: uppercase;
}
.sec-sub {
  font-size: 12px;
  color: var(--muted);
  font-family: var(--mono);
}

h1 {
  font-family: var(--display);
  font-size: 46px;
  font-weight: 800;
  line-height: 1.25;
  letter-spacing: -0.025em;
  color: var(--ink);
}
h2 {
  font-family: var(--display);
  font-size: 26.5px;
  font-weight: 800;
  line-height: 1.32;
  letter-spacing: -0.02em;
  color: var(--ink);
  margin-bottom: 18px;
}
h3 {
  font-family: var(--display);
  font-size: 16.5px;
  font-weight: 800;
  color: var(--ink);
  margin-bottom: 9px;
  letter-spacing: -0.015em;
}
p, li {
  font-size: 15px;
  line-height: 1.66;
  color: var(--body);
}
strong, b { font-weight: 800; color: var(--ink); }
code {
  font-family: var(--mono);
  font-size: 0.86em;
  letter-spacing: 0;
  color: var(--ink);
  background: var(--surface);
  padding: 1.5px 5px;
  margin: 0 1px;
  border-radius: 2.5px;
}
.muted { color: var(--muted); }
.accent { color: var(--accent); }
.pos { color: var(--pos); font-weight: 800; }
.neg { color: var(--neg); font-weight: 800; }

/* Minimal bullet list */
ul.clean { list-style: none; }
ul.clean li {
  position: relative;
  padding-left: 16px;
  margin-bottom: 8px;
}
ul.clean li::before {
  content: "–";
  position: absolute;
  left: 0;
  top: 0;
  color: var(--accent);
  font-weight: 800;
}

/* Footer */
.foot {
  position: absolute;
  left: 68px;
  right: 68px;
  bottom: 20px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  border-top: 1px solid var(--rule);
  padding-top: 8px;
  font-size: 11.5px;
  color: var(--muted);
}
.foot .pg {
  font-family: var(--mono);
  font-weight: 700;
  color: var(--ink);
}

/* Cover slide */
.cover {
  padding: 0 76px;
  justify-content: center;
}
.cover-bar {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 6px;
  background: var(--accent);
}
.cover-kicker {
  font-family: var(--mono);
  font-size: 13px;
  font-weight: 700;
  color: var(--accent);
  letter-spacing: 0.08em;
  margin-bottom: 22px;
}
.cover h1 {
  font-size: 48px;
  max-width: 960px;
  margin-bottom: 20px;
}
.cover-desc {
  font-size: 19px;
  line-height: 1.6;
  color: var(--muted);
  max-width: 820px;
  margin-bottom: 52px;
}
.cover-meta {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 24px;
  border-top: 2px solid var(--ink);
  padding-top: 18px;
  max-width: 1080px;
}
.cover-meta .m-k {
  font-size: 11.5px;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.06em;
  margin-bottom: 4px;
}
.cover-meta .m-v {
  font-size: 14.5px;
  font-weight: 700;
  color: var(--ink);
}

/* Layout helpers */
.cols-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 36px; flex: 1; min-height: 0; }
.cols-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 28px; }
.cols-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; }
.cols-asym-l { display: grid; grid-template-columns: 1.65fr 1fr; gap: 30px; flex: 1; min-height: 0; }
.cols-asym-r { display: grid; grid-template-columns: 1fr 1.65fr; gap: 30px; flex: 1; min-height: 0; }

/* Hairline structural blocks (no bubbly cards) */
.block {
  border-top: 2px solid var(--ink);
  padding-top: 14px;
}
.block.subtle {
  border-top: 1px solid var(--rule);
  padding-top: 12px;
}
.block.accent-top {
  border-top: 2.5px solid var(--accent);
  padding-top: 14px;
}
.note-strip {
  background: var(--surface);
  border-left: 3px solid var(--accent);
  padding: 11px 16px;
  font-size: 14px;
  line-height: 1.55;
  color: var(--body);
}
.note-strip.warn {
  background: var(--neg-bg);
  border-left-color: var(--neg);
}

/* KPI numbers strip */
.stat-strip {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 24px;
  border-top: 2px solid var(--ink);
  border-bottom: 1px solid var(--rule);
  padding: 14px 0;
  margin-bottom: 20px;
}
.stat-item .s-k { font-size: 12px; color: var(--muted); font-weight: 700; margin-bottom: 4px; }
.stat-item .s-v { font-size: 30px; font-weight: 800; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; line-height: 1.1; }
.stat-item .s-d { font-size: 12.5px; color: var(--muted); margin-top: 4px; }

/* Booktabs academic tables */
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13.8px;
  font-variant-numeric: tabular-nums;
}
thead tr {
  border-top: 2px solid var(--rule-strong);
  border-bottom: 1px solid var(--rule-strong);
}
th {
  text-align: left;
  font-weight: 800;
  font-size: 12.5px;
  color: var(--ink);
  padding: 8px 10px;
  white-space: nowrap;
}
td {
  padding: 7.5px 10px;
  border-bottom: 1px solid var(--rule);
  color: var(--body);
  vertical-align: middle;
}
tbody tr:last-child { border-bottom: 1.5px solid var(--rule-strong); }
th.num, td.num { text-align: right; white-space: nowrap; }
tr.hl td { background: var(--accent-bg); color: var(--ink); font-weight: 700; }
tr.hl td:first-child { box-shadow: inset 3px 0 0 var(--accent); }
tr.bad td { background: var(--neg-bg); }
tr.sep td { border-top: 1.5px solid #9AA3B0; }

/* Figures */
.fig-wrap {
  display: flex;
  flex-direction: column;
  min-height: 0;
}
.fig-frame {
  border: 1px solid var(--rule);
  background: #FFFFFF;
  padding: 6px;
  flex: 1;
  min-height: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
}
.fig-frame img {
  max-width: 100%;
  max-height: 100%;
  object-fit: contain;
  display: block;
}
.fig-cap {
  font-size: 12px;
  color: var(--muted);
  margin-top: 7px;
  line-height: 1.45;
}

/* Architecture diagram (clean technical boxes) */
.arch {
  display: grid;
  grid-template-columns: 185px 26px 260px 26px 1fr;
  align-items: center;
  margin: 8px 0 22px;
}
.arch-box {
  border: 1.5px solid var(--ink);
  padding: 14px 16px;
  background: #FFFFFF;
}
.arch-box.primary {
  border-color: var(--accent);
  background: var(--accent-bg);
}
.arch-box .a-tag { font-family: var(--mono); font-size: 11px; color: var(--muted); font-weight: 700; margin-bottom: 4px; }
.arch-box .a-title { font-size: 16px; font-weight: 800; margin-bottom: 6px; }
.arch-box .a-sub { font-size: 12.8px; color: var(--body); line-height: 1.45; }
.arch-arrow { text-align: center; font-size: 20px; color: var(--muted); font-weight: 700; }
.track-stack { display: flex; flex-direction: column; gap: 12px; }

/* Minimal horizontal bars */
.bar-row { margin-bottom: 12px; }
.bar-meta { display: flex; justify-content: space-between; font-size: 13.5px; margin-bottom: 4px; }
.bar-track { height: 10px; background: #ECEFF4; width: 100%; }
.bar-fill { height: 100%; background: #8B95A5; }
.bar-fill.win { background: var(--accent); }
.bar-fill.dcp { background: #0F766E; }
.footnote { font-size: 11.8px; color: var(--muted); margin-top: 8px; line-height: 1.45; }
.live-vid { width: 100%; height: 100%; object-fit: contain; background: #000; display: block; }
.print-poster { display: none; width: 100%; height: 100%; object-fit: contain; }
@media print {
  .live-vid { display: none !important; }
  .print-poster { display: block !important; }
}
"""


def footer(num: int, total: int = 17) -> str:
    return (
        f'<div class="foot">'
        f'<span>FogDet · 냉동창고 안개 인지 파이프라인 정량 검증</span>'
        f'<span class="pg">{num:02d} / {total:02d}</span>'
        f'</div>'
    )


def head(sec: str, tag: str) -> str:
    return (
        f'<div class="slide-head">'
        f'<span class="sec-label">{sec}</span>'
        f'<span class="sec-sub">{tag}</span>'
        f'</div>'
    )


def build_html() -> str:
    f1 = img_uri("fig1_defog_comparison.png")
    f2 = img_uri("fig2_detection_comparison.png")
    f3 = img_uri("fig3_fog_level_map.png")
    f4 = img_uri("fig4_failure_cases.png")
    f_meat = img_uri("custom_meat_s01_fog_levels.png")
    f_wh = img_uri("custom_warehouse_4cond_comparison.png")
    f_combo = img_uri("fig_combo_dcp_clahe.png")
    f_tt = img_uri("fig_labeling_twotrack_comparison.png")
    p_s07 = img_uri("video_poster_s07.jpg")
    p_wh = img_uri("video_poster_warehouse.jpg")

    slides = f"""
<!-- 01. Cover -->
<section class="slide cover">
  <div class="cover-bar"></div>
  <div class="cover-kicker">ROBOT VISION &amp; AI PERCEPTION · FINAL REPORT</div>
  <h1>안개 환경 냉동창고 인지 파이프라인<br/>정량 검증 (FogDet)</h1>
  <p class="cover-desc">
    공통 안개 제거 전처리(Defog 4종)가 사전학습 COCO 검출·추적(Track A)과<br/>
    자체 라벨링 물류 객체 검출(Track B) 성능에 미치는 효과를 동일 조건에서 비교 검증
  </p>
  <div class="cover-meta">
    <div><div class="m-k">Dataset</div><div class="m-v">냉동창고 RGB-D (8,194쌍 / S01–S07)</div></div>
    <div><div class="m-k">Pipeline</div><div class="m-v">Defog → YOLOv8n → SORT/ByteTrack</div></div>
    <div><div class="m-k">Evaluation</div><div class="m-v">mAP@50 · mAP@50-95 · HOTA · FPS</div></div>
    <div><div class="m-k">Repository</div><div class="m-v">imyeonseog/fog-detection-project</div></div>
  </div>
</section>

<!-- 02. Project Background & Objectives -->
<section class="slide">
  {head("01 · 프로젝트 배경 및 핵심 목표", "OBJECTIVES & SCOPE")}
  <h2>냉동창고 안개 환경에서 전처리의 실제 인지 효용과 실전 배포 기준을 정량 검증</h2>

  <div class="note-strip" style="margin-bottom:22px;">
    <b>문제 배경:</b> 저온 수증기·결로로 발생하는 안개는 물리적 대기 산란으로 <b>영상 대비를 무너뜨리고 객체 경계를 지워</b> 검출 누락(FN)과 추적 단절을 유발합니다. 특히 COCO 80클래스에 없는 창고 물류 객체(포장고기·아이스박스)는 제로샷 검출이 전혀 불가능(0%)합니다.
  </div>

  <div class="cols-3" style="margin-bottom:24px;">
    <div class="block accent-top">
      <h3>목표 1 · 표준 모듈형 파이프라인</h3>
      <p>새 모델 발명이 아니라, 입출력 계약을 고정한 <code>Defog → Detection → Tracking</code> 테스트베드를 구축해 전처리 4종을 공정 비교.</p>
    </div>
    <div class="block accent-top">
      <h3>목표 2 · 투트랙 통제 정량 검증</h3>
      <p>검출기 가중치를 고정한 채 <b>Track A(COCO 제로샷 + 추적)</b>와 <b>Track B(자체 라벨링 고기·아이스박스)</b>에서 <code>mAP</code>·<code>HOTA</code> 상승을 증명.</p>
    </div>
    <div class="block accent-top">
      <h3>목표 3 · 실전 로봇 배포 기준 도출</h3>
      <p>화질(<code>PSNR/SSIM</code>)과 검출(<code>mAP</code>)의 괴리, 맑은 날 역효과, 속도(<code>FPS</code>) 대가를 분석해 <b>적응형 안개 게이팅</b> 아키텍처 제시.</p>
    </div>
  </div>

  <div class="block subtle">
    <h3>핵심 검증 질문 (Research Questions)</h3>
    <div class="cols-3" style="margin-top:8px;">
      <p style="font-size:14px;"><b>RQ1 (검출):</b> 안개 제거가 <code>mAP@50</code>과 경계 정밀도(<code>mAP@50-95</code>)를 실제로 얼마나 높이는가?</p>
      <p style="font-size:14px;"><b>RQ2 (추적·도메인):</b> <code>ByteTrack</code> 결합 효과와 미학습·인도메인 간 전처리기 차이는 어떠한가?</p>
      <p style="font-size:14px;"><b>RQ3 (화질·대가):</b> 높은 <code>PSNR</code>이 높은 <code>mAP</code>를 보장하는가? 맑음 역효과와 <code>FPS</code> 비용은?</p>
    </div>
  </div>
  {footer(2)}
</section>

<!-- 03. Architecture & 2-Track -->
<section class="slide">
  {head("02 · 파이프라인 구조 및 2-Track 설계", "ARCHITECTURE")}
  <h2>동일한 Defog 앞단 위에서 COCO 기준선(Track A)과 물류 객체(Track B)를 투트랙 검증</h2>

  <div class="arch">
    <div class="arch-box">
      <div class="a-tag">INPUT</div>
      <div class="a-title">안개 RGB-D</div>
      <div class="a-sub">1280×720, ~30fps<br/>Heavy Fog RGB + Depth</div>
    </div>
    <div class="arch-arrow">→</div>
    <div class="arch-box primary">
      <div class="a-tag">STAGE 1 · COMMON DEFOG</div>
      <div class="a-title">전처리 4조건 교체</div>
      <div class="a-sub">
        1. <code>identity</code> (원본 기준선)<br/>
        2. <code>clahe</code> (지역 대비 보정)<br/>
        3. <code>dcp</code> (물리 모델 + Guided Filter)<br/>
        4. <code>learned</code> (ResidualDehazeNet)
      </div>
    </div>
    <div class="arch-arrow">→</div>
    <div class="track-stack">
      <div class="arch-box">
        <div class="a-tag">TRACK A · ZERO-SHOT COCO + MOT</div>
        <div class="a-title">창고 진입 장면 (<code>scene_10</code> / <code>S07</code>)</div>
        <div class="a-sub">사전학습 <code>yolov8n.pt</code> 고정 · <code>person, chair, laptop</code> · <code>SORT</code>/<code>ByteTrack</code> · Depth 거리 분석</div>
      </div>
      <div class="arch-box">
        <div class="a-tag">TRACK B · CUSTOM WAREHOUSE FINE-TUNING</div>
        <div class="a-title">냉동창고 선반 (<code>scene_01~06</code> / <code>S01~S06</code>)</div>
        <div class="a-sub">COCO에 없는 <b>진공포장 고기(<code>meat</code>)·아이스박스(<code>icebox</code>)</b> 220장 장면 분리 라벨링 후 파인튜닝 검증</div>
      </div>
    </div>
  </div>

  <div class="cols-3">
    <div class="block">
      <h3>통제 1 · 단일 입출력 규격</h3>
      <p>전처리 4종 모두 <code>BGR uint8 (H, W, 3)</code> 입출력 계약을 준수해 검출·추적 코드 수정 없이 플러그인 교체.</p>
    </div>
    <div class="block">
      <h3>통제 2 · 고정 검출기 및 3회 반복</h3>
      <p><code>YOLOv8n (imgsz=640, conf=0.25)</code> 가중치를 완전 고정하고 시드 3회 반복(<code>42, 43, 44</code>)으로 재현성 검증.</p>
    </div>
    <div class="block">
      <h3>통제 3 · 장면 단위 완전 분리</h3>
      <p>인접 프레임 누수를 차단하기 위해 학습 장면(<code>01, 02, 04, 05</code>)과 평가 장면(<code>03, 06, 10</code>)을 엄격히 분리.</p>
    </div>
  </div>
  {footer(3)}
</section>

<!-- 03. Dataset & Scene Split -->
<section class="slide">
  {head("03 · 데이터셋 점검 및 분할", "STAGE 1-2 · SCENE SPLIT")}
  <h2>인접 프레임 누수를 차단하기 위해 장면(Scene) 단위로 Train과 Test를 완전 분리</h2>

  <div class="stat-strip">
    <div class="stat-item"><div class="s-k">전체 점검 규모</div><div class="s-v">9 scenes</div><div class="s-d">8,194쌍 (배포본 S01–S07 7종 대응)</div></div>
    <div class="stat-item"><div class="s-k">RGB–Depth 정합</div><div class="s-v">≤ 0.011 ms</div><div class="s-d">전 구간 1:1 프레임 인덱스 일치</div></div>
    <div class="stat-item"><div class="s-k">Depth 유효 픽셀률</div><div class="s-v">47.3–58.4%</div><div class="s-d">금속 선반·무질감 벽면 결측(0)</div></div>
    <div class="stat-item"><div class="s-k">제공 정답 라벨</div><div class="s-v accent">0건</div><div class="s-d">Track A 참조 GT / Track B 220장 구축</div></div>
  </div>

  <table>
    <thead>
      <tr>
        <th>분할</th><th>장면 (배포 코드)</th><th>시나리오 내용</th><th class="num">프레임 수</th><th class="num">Depth 유효율</th><th>실험 활용 역할</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><strong>Train</strong></td><td><code>scene_01</code> (S01), <code>02</code> (S02)</td><td>포장고기 복수·단수 고정</td><td class="num">2,123</td><td class="num">47.9% / 56.5%</td><td>Defog 학습 + Track B YOLO 학습 (50장)</td></tr>
      <tr><td><strong>Train</strong></td><td><code>scene_04</code> (S04), <code>05</code> (S05)</td><td>포장고기 이동 · 아이스박스 고정</td><td class="num">2,119</td><td class="num">48.6% / 47.3%</td><td>Defog 학습 + Track B YOLO 학습 (70장)</td></tr>
      <tr class="hl"><td><strong>Test (B)</strong></td><td><code>scene_03</code> (S03), <code>06</code> (S06)</td><td>고기 이동 · 아이스박스 이동</td><td class="num">1,926</td><td class="num">58.4% / 49.2%</td><td><b>Track B 완전 분리 평가</b> (각 40장)</td></tr>
      <tr class="hl"><td><strong>Test (A)</strong></td><td><code>scene_10</code> (S07)</td><td>작업자 창고 진입 30초 풀버전</td><td class="num">860</td><td class="num">55.1%</td><td><b>Track A 주 평가</b> (COCO 검출·MOT·Depth)</td></tr>
      <tr><td class="muted">점검 전용</td><td class="muted"><code>scene_07</code>, <code>08</code></td><td class="muted">창고 진입 20초 컷</td><td class="num muted">1,166</td><td class="num muted">50.6% / 53.3%</td><td class="muted">맑은 대조본 없음 (학생 배포본 제외)</td></tr>
    </tbody>
  </table>
  <p class="footnote">※ 주 평가는 전 구간 <b>강한 안개(heavy fog)</b> 입력으로 수행. 맑은 참조 영상은 추론 입력에 섞지 않고 화질 채점(PSNR/SSIM)과 평상시 역효과 대조군 측정에만 분리 사용.</p>
  {footer(4)}
</section>

<!-- 04. Stage 1 Defog Visual Comparison -->
<section class="slide">
  {head("04 · 안개 제거 4조건 복원 비교", "STAGE 1-3 · DEFOG")}
  <h2>시각적 자연스러움은 Learned가 1위, Guided Filter는 DCP 경계 후광 제거에 필수</h2>

  <div class="cols-asym-l">
    <div class="fig-wrap">
      <div class="fig-frame"><img src="{f1}" alt="Defog comparison" /></div>
      <div class="fig-cap">동일 안개 프레임(<code>scene_10</code>) 조건별 복원 비교. 상단 우측(Guided Filter 생략)과 하단 좌측(적용)의 경계 후광 차이 확인.</div>
    </div>
    <div style="display:flex; flex-direction:column; gap:14px;">
      <div class="block">
        <h3><code>CLAHE</code> (지역 히스토그램 평활화)</h3>
        <p>LAB 밝기 채널만 보정해 <b>30.8 FPS</b>로 빠르나, 짙은 대기 산란 자체를 제거하지는 못함.</p>
      </div>
      <div class="block accent-top">
        <h3><code>DCP + Guided Filter</code></h3>
        <p>물리 산란 모델로 경계 대비를 강하게 복원. Guided Filter 생략 시 금속 문·사람 외곽에 블록형 <b>후광(Halo)</b> 발생.</p>
      </div>
      <div class="block">
        <h3><code>ResidualDehazeNet</code> (Learned)</h3>
        <p><code>PSNR 21.61 dB / SSIM 0.853</code>으로 사람 눈에 가장 자연스러운 복원. 단, 학습 도메인(선반)과 다른 입구 씬에선 도메인 시프트 존재.</p>
      </div>
    </div>
  </div>
  {footer(5)}
</section>

<!-- 05. Track A Quantitative Table -->
<section class="slide">
  {head("05 · Track A — COCO 제로샷 검출 결과", "SCENE_10 (S07) · 215 FRAMES")}
  <h2>미학습 도메인에서는 PSNR 최하위인 DCP가 mAP@50 +8.07 pp로 검출 1위 달성</h2>

  <table>
    <thead>
      <tr>
        <th>Dehazing 조건</th><th>입력 환경</th><th class="num">mAP@50 (%)</th><th class="num">ΔmAP@50</th>
        <th class="num">mAP@50-95 (%)</th><th class="num">ΔmAP@50-95</th><th class="num">검출 수</th>
        <th class="num">PSNR (dB)</th><th class="num">SSIM</th><th class="num">Defog 지연</th><th class="num">FPS</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>identity</code> (기준선)</td><td>안개 (heavy)</td><td class="num">14.81 ± 0.00</td><td class="num muted">기준선</td><td class="num">9.77 ± 0.00</td><td class="num muted">기준선</td><td class="num">27</td><td class="num">15.59</td><td class="num">0.7420</td><td class="num">0.0 ms</td><td class="num"><b>151.6</b></td></tr>
      <tr><td><code>CLAHE</code></td><td>안개 (heavy)</td><td class="num">16.98 ± 0.00</td><td class="num pos">+2.17 pp</td><td class="num">12.62 ± 0.00</td><td class="num pos">+2.85 pp</td><td class="num">32</td><td class="num">17.35</td><td class="num">0.7734</td><td class="num">32.8 ms</td><td class="num">30.8</td></tr>
      <tr class="hl"><td><code>DCP (Guided Filter)</code></td><td>안개 (heavy)</td><td class="num">22.88 ± 0.00</td><td class="num pos">+8.07 pp</td><td class="num">18.19 ± 0.00</td><td class="num pos">+8.42 pp</td><td class="num">51</td><td class="num neg">12.93</td><td class="num">0.5858</td><td class="num">152.2 ms</td><td class="num">6.9</td></tr>
      <tr><td><code>Learned</code> (ResDehaze)</td><td>안개 (heavy)</td><td class="num">17.57 ± 0.00</td><td class="num pos">+2.76 pp</td><td class="num">11.32 ± 0.00</td><td class="num pos">+1.55 pp</td><td class="num">46</td><td class="num pos">21.59</td><td class="num pos">0.7840</td><td class="num">78.5 ms</td><td class="num">10.0</td></tr>
      <tr class="sep"><td><code>identity</code> (기준선)</td><td>맑음 (대조군)</td><td class="num">17.34 ± 0.00</td><td class="num muted">기준선</td><td class="num">13.92 ± 0.00</td><td class="num muted">기준선</td><td class="num">37</td><td class="num">—</td><td class="num">—</td><td class="num">0.0 ms</td><td class="num">151.8</td></tr>
      <tr class="bad"><td><code>CLAHE</code></td><td>맑음 (대조군)</td><td class="num">15.37 ± 0.00</td><td class="num neg">-1.97 pp</td><td class="num">12.55 ± 0.00</td><td class="num neg">-1.37 pp</td><td class="num">44</td><td class="num">—</td><td class="num">—</td><td class="num">48.1 ms</td><td class="num">19.9</td></tr>
      <tr><td><code>DCP (Guided Filter)</code></td><td>맑음 (대조군)</td><td class="num">18.24 ± 0.00</td><td class="num pos">+0.90 pp</td><td class="num">15.08 ± 0.00</td><td class="num pos">+1.16 pp</td><td class="num">44</td><td class="num">—</td><td class="num">—</td><td class="num">114.9 ms</td><td class="num">8.1</td></tr>
      <tr><td><code>Learned</code> (ResDehaze)</td><td>맑음 (대조군)</td><td class="num">26.25 ± 0.00</td><td class="num pos">+8.91 pp</td><td class="num">20.62 ± 0.00</td><td class="num pos">+6.70 pp</td><td class="num">51</td><td class="num">—</td><td class="num">—</td><td class="num">81.2 ms</td><td class="num">8.6</td></tr>
    </tbody>
  </table>

  <div class="cols-2" style="margin-top:16px; flex:0;">
    <div class="note-strip">
      <b>PSNR/SSIM ≠ mAP 괴리 확인:</b> <code>DCP</code>는 금속 문 과암부화로 PSNR(12.93 dB)은 최하위였으나 경계 대비 극대화로 검출 1위(<code>+8.07 pp</code>)를 기록.
    </div>
    <div class="note-strip">
      <b>표 주석:</b> 고정 가중치 결정론적 추론으로 mAP 편차는 <code>±0.00</code>. 어두운 <code>scene_10</code> 맑음 대조군에서는 저조도 보정 효과가 일부 혼재(Track B에선 3종 모두 하락).
    </div>
  </div>
  {footer(6)}
</section>

<!-- 06. Track A Visual & Fog Sweep -->
<section class="slide">
  {head("06 · Track A — 검출 복구 사례 및 안개 농도별 추이", "DETECTION RECOVERY & FOG SWEEP")}
  <h2>안개가 짙어질수록 기준선의 경계 정밀도(mAP@50-95)가 급락하며, 전처리가 이를 방어</h2>

  <div class="cols-2">
    <div class="fig-wrap">
      <div class="fig-frame"><img src="{f2}" alt="Same-frame detection comparison" /></div>
      <div class="fig-cap"><b>동일 프레임 검출 비교:</b> 무처리(<code>IDENTITY</code>)에서 작업자 검출 실패(<code>dets=0</code>) → <code>CLAHE(0.60)</code>, <code>LEARNED(0.42)</code>, <b><code>DCP(0.85)</code></b> 모두 회복.</div>
    </div>
    <div class="fig-wrap">
      <div class="fig-frame"><img src="{f3}" alt="Fog density mAP curves" /></div>
      <div class="fig-cap"><b>농도별 추이 (Clear→Heavy, 80프레임):</b> 기준선 <code>mAP@50-95</code>가 <code>31.2% → 23.1% (-8.1 pp)</code>로 붕괴할 때 Heavy 구간에서 <code>DCP(30.9%)</code> 등 3종 모두 <code>+4.8~+7.8 pp</code> 방어.</div>
    </div>
  </div>
  {footer(7)}
</section>

<!-- 07. Track A Tracking & Depth -->
<section class="slide">
  {head("07 · 확장 과제 — 다중 객체 추적(MOT) 및 Depth 분석", "SORT vs BYTETRACK · RGB-D")}
  <h2>DCP + ByteTrack이 최고 HOTA(55.30%) 달성 — 단, 저신뢰 FP 누적 시 역효과 주의</h2>

  <div class="cols-asym-l">
    <div style="display:flex; flex-direction:column;">
      <table>
        <thead>
          <tr><th>Defog 조건</th><th>추적기</th><th class="num">MOTA</th><th class="num">IDF1</th><th class="num">HOTA</th><th class="num">IDSW</th><th class="num">FP</th><th class="num">FN</th></tr>
        </thead>
        <tbody>
          <tr><td><code>identity</code></td><td>SORT</td><td class="num">36.36%</td><td class="num">56.25%</td><td class="num">39.51%</td><td class="num">0</td><td class="num">2</td><td class="num">26</td></tr>
          <tr><td><code>identity</code></td><td><b>ByteTrack</b></td><td class="num pos">47.73%</td><td class="num pos">69.33%</td><td class="num">48.94%</td><td class="num">0</td><td class="num">5</td><td class="num pos">18</td></tr>
          <tr><td><code>CLAHE</code></td><td>SORT</td><td class="num">40.91%</td><td class="num">61.76%</td><td class="num">47.24%</td><td class="num">0</td><td class="num">3</td><td class="num">23</td></tr>
          <tr><td><code>CLAHE</code></td><td>ByteTrack</td><td class="num">36.36%</td><td class="num">63.16%</td><td class="num">50.87%</td><td class="num">0</td><td class="num">8</td><td class="num">20</td></tr>
          <tr><td><code>DCP</code></td><td>SORT</td><td class="num">45.45%</td><td class="num">63.64%</td><td class="num">53.03%</td><td class="num">0</td><td class="num pos">1</td><td class="num">23</td></tr>
          <tr class="hl"><td><code>DCP</code></td><td><b>ByteTrack</b></td><td class="num">40.91%</td><td class="num">64.86%</td><td class="num accent">55.30%</td><td class="num">0</td><td class="num">6</td><td class="num">20</td></tr>
          <tr><td><code>Learned</code></td><td>SORT</td><td class="num">38.64%</td><td class="num">60.87%</td><td class="num">46.28%</td><td class="num">0</td><td class="num">4</td><td class="num">23</td></tr>
          <tr class="bad"><td><code>Learned</code></td><td>ByteTrack</td><td class="num neg">9.09%</td><td class="num">55.56%</td><td class="num">44.60%</td><td class="num">0</td><td class="num neg">21</td><td class="num">19</td></tr>
        </tbody>
      </table>
      <p class="footnote">대상: <code>scene_10</code> 작업자(<code>person</code>, GT=44). <code>IDSW</code>는 전 조건 0 유지.</p>
    </div>

    <div style="display:flex; flex-direction:column; gap:16px;">
      <div class="block accent-top">
        <h3>ByteTrack 2차 매칭의 양면성</h3>
        <ul class="clean">
          <li><b>효과:</b> 무처리 안개에서 <code>SORT → ByteTrack</code>만으로 <code>FN 26→18</code> 감소, <code>MOTA +11.37 pp</code>.</li>
          <li><b>최고 조합:</b> <code>DCP + ByteTrack</code>이 <b>HOTA 55.30%</b> (<code>+15.79 pp</code>).</li>
          <li><b>실패 사례:</b> 미학습 도메인 오검출이 있는 <code>Learned</code>에 결합 시 <b>FP=21</b>이 유입되어 <code>MOTA 9.09%</code>로 급락.</li>
        </ul>
      </div>
      <div class="block">
        <h3>Depth 거리별 Recall (유효율 55.06%)</h3>
        <table style="font-size:12.8px; margin-top:6px;">
          <thead><tr><th>조건</th><th class="num">근거리 (&lt;2.5m, N=48)</th><th class="num">원거리 (≥2.5m)</th></tr></thead>
          <tbody>
            <tr><td><code>identity</code></td><td class="num">41.67%</td><td class="num muted">N=0 (결측)</td></tr>
            <tr><td><code>CLAHE</code> / <code>Learned</code></td><td class="num">47.92% / 50.00%</td><td class="num muted">N=0 (결측)</td></tr>
            <tr class="hl"><td><code>DCP</code></td><td class="num pos">52.08% (+10.41 pp)</td><td class="num muted">N=0 (결측)</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
  {footer(8)}
</section>

<!-- 08. Track B Motivation & Custom Labeling -->
<section class="slide">
  {head("08 · Track B — 자체 부분집합 라벨링 설계", "CUSTOM WAREHOUSE · MEAT & ICEBOX")}
  <h2>COCO에 없는 포장고기·아이스박스를 장면 분리 220장 라벨링으로 별도 검증</h2>

  <div class="cols-asym-r">
    <div style="display:flex; flex-direction:column; gap:16px;">
      <div class="block">
        <h3>왜 Track B가 필요한가?</h3>
        <ul class="clean">
          <li>사전학습 COCO 80클래스에는 진공포장 고기(<code>meat</code>)와 스티로폼 아이스박스(<code>icebox</code>)가 없음.</li>
          <li><code>scene_01~06</code>에 기본 <code>yolov8n.pt</code> 적용 시 안개를 걷어내도 <b>검출 0건</b>.</li>
        </ul>
      </div>
      <div class="block accent-top">
        <h3>부분집합 라벨링 및 학습 통제</h3>
        <ul class="clean">
          <li><b>구축 규모:</b> 220장 (<code>docs/labeling_manifest.csv</code>) 및 로컬 웹 검수기(<code>label_reviewer.py</code>) 제작.</li>
          <li><b>Train (120장):</b> <code>scene_01, 02, 04, 05</code>로 <code>yolov8n</code> 40 epoch 1회 파인튜닝.</li>
          <li><b>Held-out Test (80장):</b> 학습에 전혀 쓰지 않은 <code>scene_03</code>(이동 고기 40장) + <code>scene_06</code>(이동 아이스박스 40장) 고정 평가.</li>
        </ul>
      </div>
    </div>
    <div class="fig-wrap">
      <div class="fig-frame"><img src="{f_meat}" alt="Meat detection loss across fog levels" /></div>
      <div class="fig-cap"><b>안개 농도 증가에 따른 고기 검출 소실(<code>scene_01</code>):</b> <code>Clear (13/13)</code> → <code>Light (13/13)</code> → <code>Medium (12/13)</code> → <b><code>Heavy (5/13)</code></b>로 하단 8덩어리 소실.</div>
    </div>
  </div>
  {footer(9)}
</section>

<!-- 09. Track B Quantitative Results -->
<section class="slide">
  {head("09 · Track B — 고기·아이스박스 4조건 정량 결과", "HELD-OUT TEST · SCENE_03 + SCENE_06")}
  <h2>흰 아이스박스가 +38.81 pp 극적 복구되며, 동일 도메인에서는 Learned가 1위 (16.7 FPS)</h2>

  <div class="cols-asym-l">
    <div style="display:flex; flex-direction:column;">
      <table style="font-size:13px;">
        <thead>
          <tr><th>조건</th><th>입력</th><th class="num">mAP@50</th><th class="num">ΔmAP@50</th><th class="num">Meat</th><th class="num">Icebox</th><th class="num">PSNR</th><th class="num">FPS</th></tr>
        </thead>
        <tbody>
          <tr><td><code>identity</code></td><td>안개</td><td class="num">28.65%</td><td class="num muted">기준선</td><td class="num">43.01%</td><td class="num neg">14.29%</td><td class="num">15.25</td><td class="num"><b>203.5</b></td></tr>
          <tr><td><code>CLAHE</code></td><td>안개</td><td class="num">37.54%</td><td class="num pos">+8.89 pp</td><td class="num">39.40%</td><td class="num">35.68%</td><td class="num">16.46</td><td class="num">56.8</td></tr>
          <tr class="hl"><td><code>DCP</code></td><td>안개</td><td class="num">48.15%</td><td class="num pos">+19.50 pp</td><td class="num">43.21%</td><td class="num accent">53.10%</td><td class="num">12.40</td><td class="num">8.7</td></tr>
          <tr class="hl"><td><code>Learned</code></td><td>안개</td><td class="num accent">48.30%</td><td class="num pos">+19.65 pp</td><td class="num accent">44.81%</td><td class="num">51.80%</td><td class="num pos">21.35</td><td class="num pos">16.7</td></tr>
          <tr class="sep"><td><code>identity</code></td><td>맑음</td><td class="num"><b>60.23%</b></td><td class="num muted">기준선</td><td class="num">47.39%</td><td class="num">73.06%</td><td class="num">—</td><td class="num">128.9</td></tr>
          <tr class="bad"><td><code>CLAHE</code></td><td>맑음</td><td class="num">52.07%</td><td class="num neg">-8.16 pp</td><td class="num">32.94%</td><td class="num">71.19%</td><td class="num">—</td><td class="num">53.9</td></tr>
          <tr class="bad"><td><code>DCP</code></td><td>맑음</td><td class="num">56.39%</td><td class="num neg">-3.84 pp</td><td class="num">43.86%</td><td class="num">68.92%</td><td class="num">—</td><td class="num">8.0</td></tr>
          <tr class="bad"><td><code>Learned</code></td><td>맑음</td><td class="num">55.18%</td><td class="num neg">-5.05 pp</td><td class="num">41.64%</td><td class="num">68.72%</td><td class="num">—</td><td class="num">17.5</td></tr>
        </tbody>
      </table>
      <p class="footnote">※ <code>person</code> 포함 3클래스 매크로 평균에서도 <code>19.10% → 25.03% → 32.10% → 32.20%</code>로 동일 순위(+68.6% 향상).</p>
    </div>

    <div style="display:flex; flex-direction:column; gap:16px;">
      <div class="block accent-top">
        <h3>흰 아이스박스(<code>icebox</code>) mAP@50 변화</h3>
        <div style="margin-top:10px;">
          <div class="bar-row"><div class="bar-meta"><span>맑음 기준선 (<code>identity</code>)</span><b>73.06%</b></div><div class="bar-track"><div class="bar-fill" style="width:73.1%"></div></div></div>
          <div class="bar-row"><div class="bar-meta"><span>안개 무처리 (<code>identity</code>)</span><b class="neg">14.29%</b></div><div class="bar-track"><div class="bar-fill" style="width:14.3%; background:#B91C1C;"></div></div></div>
          <div class="bar-row"><div class="bar-meta"><span>안개 + <code>CLAHE</code></span><b>35.68%</b></div><div class="bar-track"><div class="bar-fill" style="width:35.7%"></div></div></div>
          <div class="bar-row"><div class="bar-meta"><span>안개 + <code>Learned</code></span><b class="accent">51.80% (+37.51)</b></div><div class="bar-track"><div class="bar-fill win" style="width:51.8%"></div></div></div>
          <div class="bar-row" style="margin-bottom:0;"><div class="bar-meta"><span>안개 + <code>DCP</code></span><b class="pos">53.10% (+38.81)</b></div><div class="bar-track"><div class="bar-fill dcp" style="width:53.1%"></div></div></div>
        </div>
      </div>
      <div class="note-strip warn">
        <b>맑은 날 역효과 확증:</b> 균일 조명 맑은 입력에서는 3종 전처리 모두 <b>-3.84 ~ -8.16 pp</b> 하락 → 상시 전처리 적용 불가.
      </div>
    </div>
  </div>
  {footer(10)}
</section>

<!-- 10. Track B Visual Comparison -->
<section class="slide">
  {head("10 · Track B — 미학습 테스트 장면 4조건 검출 비교", "QUALITATIVE RESULT · SCENE_03 & SCENE_06")}
  <h2>무처리에서 사라진 원거리 고기와 흰색 아이스박스를 DCP·Learned가 높은 신뢰도로 복구</h2>

  <div class="fig-wrap" style="flex:1;">
    <div class="fig-frame"><img src="{f_wh}" alt="Track B 4-condition comparison" /></div>
    <div class="fig-cap">
      <b>상단 (<code>scene_03</code> 이동 고기):</b> <code>IDENTITY</code>·<code>CLAHE</code>는 1개만 검출(<code>dets=1</code>), <b><code>DCP</code>·<code>LEARNED</code>는 원거리 고기 2덩어리까지 총 3개 복구</b>. &nbsp;|&nbsp;
      <b>하단 (<code>scene_06</code> 이동 아이스박스):</b> <code>IDENTITY</code>가 놓친 우측 흰 아이스박스를 <b><code>DCP</code>·<code>LEARNED</code>가 복구 (<code>LEARNED conf=0.91</code>)</b>.
    </div>
  </div>
  {footer(11)}
</section>

<!-- 12. Professor Feedback: DCP + CLAHE Combination & Order Ablation -->
<section class="slide">
  {head("11 · 심화 실험 — DCP + CLAHE 직렬 조합 및 순서 비교", "FEEDBACK FOLLOW-UP · DCP + CLAHE")}
  <h2>DCP→CLAHE는 과암부화를 +55% 밝히며 아이스박스 1위, CLAHE→DCP는 추적 HOTA 57.7% 경신</h2>

  <table style="font-size:13px; margin-bottom:16px;">
    <thead>
      <tr>
        <th>전처리 조건</th><th class="num">Track A @50 / 50-95</th><th class="num">Person @50</th>
        <th class="num">ByteTrack HOTA</th><th class="num">Track B @50</th><th class="num">Icebox @50</th>
        <th class="num">평균 밝기 (L)</th><th class="num">PSNR</th><th class="num">FPS</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>identity</code> (기준선)</td><td class="num">14.81% / 9.77%</td><td class="num">44.43%</td><td class="num">48.94%</td><td class="num">28.81%</td><td class="num neg">14.56%</td><td class="num">143.1</td><td class="num">15.18 dB</td><td class="num"><b>203.5</b></td></tr>
      <tr><td><code>CLAHE</code> 단독</td><td class="num">16.98% / 12.62%</td><td class="num">50.93%</td><td class="num">50.87%</td><td class="num">38.22%</td><td class="num">36.11%</td><td class="num">138.8</td><td class="num">16.25 dB</td><td class="num">56.8</td></tr>
      <tr><td><code>DCP</code> 단독</td><td class="num">22.88% / 18.19%</td><td class="num">53.80%</td><td class="num">55.30%</td><td class="num"><b>49.73%</b></td><td class="num">53.19%</td><td class="num neg">46.4 (과암부)</td><td class="num">12.27 dB</td><td class="num">8.7</td></tr>
      <tr class="hl"><td><b><code>DCP → CLAHE</code> (정석)</b></td><td class="num">19.04% / 15.05%</td><td class="num">42.27%</td><td class="num">50.67%</td><td class="num">45.05%</td><td class="num accent">54.39% (1위)</td><td class="num pos">71.8 (+55%)</td><td class="num pos">15.63 dB</td><td class="num">9.7</td></tr>
      <tr class="hl"><td><b><code>CLAHE → DCP</code> (역순)</b></td><td class="num accent">23.10% / 19.25%</td><td class="num accent">54.46% (1위)</td><td class="num accent">57.70% (1위)</td><td class="num">45.10%</td><td class="num">54.33%</td><td class="num">54.5</td><td class="num">13.16 dB</td><td class="num">9.9</td></tr>
      <tr><td><code>Learned</code> (ResDehaze)</td><td class="num">17.57% / 11.32%</td><td class="num">52.70%</td><td class="num">44.60%</td><td class="num">49.13%</td><td class="num">52.33%</td><td class="num">102.8</td><td class="num pos">21.29 dB</td><td class="num">16.7</td></tr>
    </tbody>
  </table>

  <div class="cols-2" style="flex:0;">
    <div class="block accent-top">
      <h3>순서 1 · <code>DCP → CLAHE</code> (암부 복원 &amp; 백색 물체 특화)</h3>
      <p>안개 제거 후 어두워진 암부를 CLAHE가 끌어올려 <b>밝기 +55%, PSNR +3.36 dB</b> 개선 및 <b>흰 아이스박스 54.39% (+39.83 pp) 전체 1위</b> 달성.</p>
    </div>
    <div class="block accent-top">
      <h3>순서 2 · <code>CLAHE → DCP</code> (노이즈 억제 &amp; 추적 최고치)</h3>
      <p>마지막 단의 Guided Filter가 CLAHE 노이즈를 평활화해 <b>Track A 검출(23.10%), ByteTrack HOTA(57.70%, FP=4), Depth Recall(54.17%) 모두 1위</b> 경신.</p>
    </div>
  </div>
  {footer(12)}
</section>

<!-- 13. 4-Way Comparison Videos -->
<section class="slide">
  {head("12 · 실시간 4분할 비교 동영상 데모", "SIDE-BY-SIDE VIDEO VERIFICATION")}
  <h2>동일 시퀀스 4분할(Identity · CLAHE · DCP · DCP→CLAHE) 실시간 검출·추적 영상 검증</h2>

  <div class="cols-2">
    <div class="fig-wrap">
      <div class="fig-frame">
        <video class="live-vid" controls loop muted playsinline poster="{p_s07}" src="../videos/demo_s07_person_tracking_4way.mp4"></video>
        <img class="print-poster" src="{p_s07}" alt="S07 4-way tracking video frame" />
      </div>
      <div class="fig-cap"><b>영상 1 (<code>demo_s07_person_tracking_4way.mp4</code>):</b> S07 창고 진입 작업자 검출 + ByteTrack ID 궤적 비교. HTML 열람 시 슬라이드 안에서 바로 재생 가능.</div>
    </div>
    <div class="fig-wrap">
      <div class="fig-frame">
        <video class="live-vid" controls loop muted playsinline poster="{p_wh}" src="../videos/demo_warehouse_meat_icebox_4way.mp4"></video>
        <img class="print-poster" src="{p_wh}" alt="Warehouse 4-way detection video frame" />
      </div>
      <div class="fig-cap"><b>영상 2 (<code>demo_warehouse_meat_icebox_4way.mp4</code>):</b> 미학습 S03(이동 고기)·S06(흰 아이스박스) 4분할 비교. <code>DCP→CLAHE</code>에서 밝은 선반 디테일과 박스 동시 확보.</div>
    </div>
  </div>
  {footer(13)}
</section>

<!-- 14. Two-Track Labeling Expansion -->
<section class="slide">
  {head("13 · 심화 실험 2 — 라벨링 투트랙 확장 검증", "TWO-TRACK LABELING · 40 EPOCHS")}
  <h2>원본 씬 확장은 DCP 50.3% (최초 50% 돌파), 웹 보강은 Meat 50.3% 역대 1위 달성</h2>

  <div class="cols-asym-l">
    <div class="fig-wrap">
      <div class="fig-frame"><img src="{f_tt}" alt="Two-track labeling expansion chart" /></div>
      <div class="fig-cap"><b>동일 Held-out Test (<code>scene_03, 06</code>) 40 epoch 비교:</b> <code>v1</code>(120장) vs <b><code>v2_orig</code>(원본 +182 → 302장)</b> vs <b><code>v2_orig+web</code>(정제 웹 +39 → 341장)</b>.</div>
    </div>
    <div style="display:flex; flex-direction:column; gap:12px;">
      <table style="font-size:12.4px;">
        <thead><tr><th>Heavy 조건</th><th class="num">v1</th><th class="num">orig+</th><th class="num">orig+web</th></tr></thead>
        <tbody>
          <tr><td><code>identity</code></td><td class="num">28.65%</td><td class="num pos">38.48%</td><td class="num">29.10%</td></tr>
          <tr><td><code>CLAHE</code></td><td class="num">37.54%</td><td class="num pos">47.34%</td><td class="num">43.94%</td></tr>
          <tr class="hl"><td><code>DCP</code></td><td class="num">48.15%</td><td class="num accent">50.29%</td><td class="num">49.91%</td></tr>
          <tr class="hl"><td><code>Learned</code></td><td class="num">48.30%</td><td class="num pos">49.29%</td><td class="num">48.35%</td></tr>
        </tbody>
      </table>
      <div class="block accent-top">
        <h3>방향 1 · 원본 학습 씬 확장 (<code>v2_orig</code>)</h3>
        <p>전 조건 일제 상승(<code>identity +9.83 pp</code>, <code>DCP 50.29%</code>, <code>Icebox 56.12%</code>). 맑은 날 전처리 역효과도 대폭 완화.</p>
      </div>
      <div class="block">
        <h3>방향 2 · 웹 이미지 보강 (<code>v2_orig+web</code>)</h3>
        <p>질감 다양성이 중요한 <b><code>meat</code>는 전 조건 상승(<code>Learned Meat 50.26%</code> 1위)</b>. 형태가 다른 <code>icebox</code>는 도메인 시프트로 소폭 하락 → <b>클래스 선별 적용</b>이 최적.</p>
      </div>
    </div>
  </div>
  {footer(14)}
</section>

<!-- 15. Failure Modes -->
<section class="slide">
  {head("14 · 실패 사례 분석", "FAILURE MODES A–D")}
  <h2>과보정(맑음), 후광(No-GF), 클래스 부재, 추적 오검출 유입의 4가지 한계 규명</h2>

  <div class="cols-asym-l">
    <div class="fig-wrap">
      <div class="fig-frame"><img src="{f4}" alt="Failure modes" /></div>
      <div class="fig-cap">대표 실패 사례 4종: (A) 맑은 입력 DCP 과암부화, (B) 맑은 입력 Learned 색감 왜곡, (C) Guided Filter 생략 시 Halo, (D) COCO 제로샷 미검출.</div>
    </div>
    <div style="display:flex; flex-direction:column; gap:12px;">
      <div class="block subtle">
        <h3>A · B. 맑은 입력 과보정 (Over-dehazing)</h3>
        <p>안개가 없는 금속 문·그림자에서 투과율 <code>t(x)</code>를 과소 추정해 어둡게 눌리며 <code>mAP</code> 최대 <b>-8.16 pp</b> 하락.</p>
      </div>
      <div class="block subtle">
        <h3>C. Guided Filter 생략 시 경계 후광</h3>
        <p>패치(<code>15×15</code>) 최소값만 사용하면 선반 외곽에 블록형 백색 후광이 남아 박스 정밀도(<code>mAP@50-95</code>) 저하.</p>
      </div>
      <div class="block subtle">
        <h3>D. 검출기 어휘 한계 &amp; ByteTrack FP 증폭</h3>
        <p>전처리만으로 COCO 미포함 물체 해결 불가(→ Track B 필수). 도메인 시프트 FP는 <code>ByteTrack</code> 2차 매칭에서 <code>MOTA</code>를 급락시킴.</p>
      </div>
    </div>
  </div>
  {footer(15)}
</section>

<!-- 16. Cross-Track Synthesis -->
<section class="slide">
  {head("15 · Track A · Track B 통합 비교", "CROSS-TRACK SYNTHESIS")}
  <h2>도메인 일치 여부가 학습형 전처리의 성패를 가르고, 맑은 날 역효과가 게이팅을 요구</h2>

  <table style="font-size:14.2px; margin-bottom:22px;">
    <thead>
      <tr>
        <th style="width:18%;">비교 항목</th>
        <th style="width:27%;">Track A · COCO 제로샷 + MOT</th>
        <th style="width:27%;">Track B · 자체 라벨링 커스텀</th>
        <th style="width:28%;">통합 해석</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b>평가 장면 / 객체</b></td>
        <td><code>scene_10</code> (<code>person, chair, laptop</code>)</td>
        <td><code>scene_03, 06</code> (<code>meat, icebox</code>)</td>
        <td>작업자 안전 + 창고 물류 객체 양면 검증</td>
      </tr>
      <tr>
        <td><b>도메인 조건</b></td>
        <td><code>Learned</code> 기준 <b>미학습 도메인</b></td>
        <td><code>Learned</code>·<code>YOLO</code> 모두 <b>동일 선반 도메인</b></td>
        <td>학습형 전처리는 도메인 시프트에 민감</td>
      </tr>
      <tr class="hl">
        <td><b>안개 최고 전처리</b></td>
        <td><b><code>DCP</code></b> (22.88%, <b>+8.07 pp</b>)</td>
        <td><b><code>Learned</code></b> (48.30%, <b>+19.65 pp</b>) ≈ <code>DCP</code></td>
        <td>낯선 구역엔 <code>DCP</code>, 타깃 구역엔 <code>Learned</code></td>
      </tr>
      <tr>
        <td><b>PSNR vs mAP</b></td>
        <td><code>DCP</code> PSNR 최하(12.93 dB) → mAP 1위</td>
        <td><code>Learned</code> PSNR(21.35 dB)·mAP 동시 1위</td>
        <td>픽셀 화질 지표만으로 검출 성능 예단 불가</td>
      </tr>
      <tr class="bad">
        <td><b>맑은 입력 영향</b></td>
        <td><code>CLAHE</code> <b>-1.97 pp</b> (저조도 입구 보정 혼재)</td>
        <td><b>3종 모두 하락 (-3.84 ~ -8.16 pp)</b></td>
        <td>상시 전처리 금지 → <b>조건부 게이팅 필수</b></td>
      </tr>
      <tr>
        <td><b>처리 속도 (FPS)</b></td>
        <td><code>151.6</code> → <code>30.8 / 10.0 / 6.9 FPS</code></td>
        <td><code>203.5</code> → <code>56.8 / 16.7 / 8.7 FPS</code></td>
        <td>전처리 비용 크므로 짙은 안개 시에만 호출</td>
      </tr>
    </tbody>
  </table>

  <div class="note-strip">
    <b>핵심 정리:</b> 안개 제거는 <b>짙은 안개와 흰 배경 혼재 객체(아이스박스)에서 최대 +38.81 pp</b> 효과를 내나, 맑음 역효과와 지연 비용 때문에 <b>조건부 게이팅</b>이 필수입니다.
  </div>
  {footer(16)}
</section>

<!-- 17. Conclusion & Deployment -->
<section class="slide">
  {head("16 · 결론 및 실전 로봇 적용 제안", "CONCLUSION & DEPLOYMENT")}
  <h2>실전 냉동창고 로봇은 "안개 감지 게이팅 + 하이브리드 전처리" 구조로 설계해야 함</h2>

  <div class="cols-3" style="margin-top:8px; margin-bottom:28px;">
    <div class="block accent-top">
      <h3>01. 적응형 안개 게이팅</h3>
      <p style="margin-bottom:10px;">프레임별 Dark Channel 평균값과 국소 대비를 먼저 측정해 안개 농도를 판별.</p>
      <ul class="clean">
        <li><b>맑음·옅은 안개:</b> <code>identity</code> 직결 (150–200 FPS 유지, 역효과 0)</li>
        <li><b>중·짙은 안개:</b> 전처리 자동 활성화</li>
      </ul>
    </div>
    <div class="block accent-top">
      <h3>02. 도메인 맞춤 전처리기</h3>
      <p style="margin-bottom:10px;">환경과 데이터 확보 여부에 따라 물리 모델과 학습 모델을 선택 운용.</p>
      <ul class="clean">
        <li><b>미학습 구역:</b> <code>DCP + Guided Filter</code> (저해상도 추정으로 실시간화)</li>
        <li><b>고정 창고 / 비쌍 배포:</b> <code>ResidualDehazeNet</code> (맑은 원본 없는 환경에선 공개 <code>RESIDE</code> 학습 가중치 적용)</li>
      </ul>
    </div>
    <div class="block accent-top">
      <h3>03. 추적기 안전 결합</h3>
      <p style="margin-bottom:10px;">안개로 confidence가 흔들릴 때 <code>ByteTrack</code> 2차 매칭으로 트랙 단절 억제.</p>
      <ul class="clean">
        <li><b>전제 조건:</b> 저신뢰 오검출(FP) 억제 필터 병행 필수</li>
        <li><b>재현성:</b> 코드·설정·보고서·단위테스트(11/11) GitHub 완비</li>
      </ul>
    </div>
  </div>

  <div class="block subtle" style="margin-top:auto; margin-bottom:28px; display:flex; justify-content:space-between; align-items:center;">
    <div>
      <div style="font-size:13px; color:var(--muted); margin-bottom:4px;">REPRODUCIBILITY &amp; ARTIFACTS</div>
      <div style="font-size:14px; font-family:var(--mono);">github.com/imyeonseog/fog-detection-project &nbsp;·&nbsp; docs/fogdet_final_report_ko.pdf &nbsp;·&nbsp; docs/fogdet_final_report_en.pdf</div>
    </div>
    <div style="font-size:20px; font-weight:800; color:var(--accent);">감사합니다 · Q&amp;A</div>
  </div>
  {footer(17)}
</section>
"""

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<title>FogDet — 안개 환경 냉동창고 인지 파이프라인 정량 검증</title>
<style>{CSS}</style>
</head>
<body>
{slides}
</body>
</html>
"""


def main() -> None:
    SLIDE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(build_html(), encoding="utf-8")
    cmd = [
        "google-chrome",
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        OUT_HTML.as_uri(),
    ]
    subprocess.run(cmd, check=True)
    print(f"Generated HTML: {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    print(f"Generated PDF:  {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
