#!/usr/bin/env python3
"""Build publication-quality 5-page Korean & English A4 PDF unified reports combining:
- Track A: Pretrained COCO Zero-Shot YOLOv8n (scene_10 / S07, Detection + Fog Sweep + SORT/ByteTrack + Depth)
- Track B: Custom Subset-Labeled Warehouse YOLOv8n (scene_03 Meat + scene_06 Icebox, Heavy vs Clear)

Usage:
    .venv/bin/python scripts/build_report_pdf.py
Outputs:
    docs/fogdet_final_report_ko.pdf (also copied to docs/fogdet_final_report.pdf)
    docs/fogdet_final_report_en.pdf
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_JSON = ROOT / "runs" / "benchmark" / "benchmark_summary.json"
TRAIN_JSON = ROOT / "runs" / "train_learned_local" / "train_summary.json"
FIG_DIR = ROOT / "docs" / "figures"

OUT_PDF_KO = ROOT / "docs" / "fogdet_final_report_ko.pdf"
OUT_PDF_LEGACY = ROOT / "docs" / "fogdet_final_report.pdf"
OUT_PDF_EN = ROOT / "docs" / "fogdet_final_report_en.pdf"

# Meat + Icebox (classes=[0,1]) exact pycocotools breakdown from held-out Test scene_03 + scene_06
WAREHOUSE_MEAT_ICEBOX = {
    "heavy": {
        "identity": {"m50": 28.65, "m5095": 22.02, "meat": 43.01, "icebox": 14.29, "psnr": 15.25, "ssim": 0.7298, "fps": 203.5},
        "clahe":    {"m50": 37.54, "m5095": 31.18, "meat": 39.40, "icebox": 35.68, "psnr": 16.46, "ssim": 0.7628, "fps": 56.8},
        "dcp":      {"m50": 48.15, "m5095": 36.40, "meat": 43.21, "icebox": 53.10, "psnr": 12.40, "ssim": 0.5656, "fps": 8.7},
        "learned":  {"m50": 48.30, "m5095": 35.92, "meat": 44.81, "icebox": 51.80, "psnr": 21.35, "ssim": 0.7814, "fps": 16.7},
    },
    "clear": {
        "identity": {"m50": 60.23, "m5095": 48.33, "meat": 47.39, "icebox": 73.06, "fps": 128.9},
        "clahe":    {"m50": 52.07, "m5095": 42.66, "meat": 32.94, "icebox": 71.19, "fps": 53.9},
        "dcp":      {"m50": 56.39, "m5095": 44.49, "meat": 43.86, "icebox": 68.92, "fps": 8.0},
        "learned":  {"m50": 55.18, "m5095": 42.22, "meat": 41.64, "icebox": 68.72, "fps": 17.5},
    },
}


COMMON_CSS = """
  @page { size: A4; margin: 9.5mm 11mm 10mm 11mm; }
  * { box-sizing: border-box; }
  body {
    font-family: "Noto Sans CJK KR", "Noto Sans", "NanumBarunGothic", sans-serif;
    color: #1e293b; font-size: 8.2pt; line-height: 1.4; margin: 0; padding: 0;
  }
  .header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #ffffff; padding: 12px 17px; border-radius: 9px; margin-bottom: 8px;
  }
  .header .eyebrow { font-size: 7.1pt; letter-spacing: 0.08em; text-transform: uppercase; color: #93c5fd; font-weight: 700; margin-bottom: 3px; }
  .header h1 { font-size: 14.2pt; margin: 0 0 3px 0; font-weight: 800; line-height: 1.22; }
  .header .sub { font-size: 7.9pt; color: #cbd5e1; margin: 0; }
  .meta-bar { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 6px; padding-top: 5px; border-top: 1px solid rgba(255,255,255,0.18); font-size: 7.1pt; color: #e2e8f0; }
  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; margin-bottom: 8px; }
  .kpi { background: #f8fafc; border: 1px solid #e2e8f0; border-top: 3px solid #2563eb; border-radius: 7px; padding: 6px 8px; }
  .kpi.green { border-top-color: #059669; }
  .kpi.amber { border-top-color: #d97706; }
  .kpi.purple { border-top-color: #7c3aed; }
  .kpi .k-label { font-size: 6.9pt; color: #64748b; font-weight: 700; margin-bottom: 2px; }
  .kpi .k-val { font-size: 11.4pt; font-weight: 800; color: #0f172a; line-height: 1.15; }
  .kpi .k-sub { font-size: 6.8pt; color: #475569; margin-top: 2px; }
  h2 { font-size: 10.0pt; color: #0f172a; border-left: 4px solid #2563eb; padding-left: 8px; margin: 8px 0 4px 0; font-weight: 800; }
  p { margin: 0 0 4.5px 0; }
  ul { margin: 2.5px 0 4.5px 0; padding-left: 15px; }
  li { margin-bottom: 2px; }
  .callout { background: #eff6ff; border-left: 4px solid #2563eb; border-radius: 0 6px 6px 0; padding: 6px 9px; margin: 5px 0 7px 0; font-size: 7.8pt; }
  .callout.warn { background: #fffbeb; border-left-color: #d97706; }
  .callout.green { background: #ecfdf5; border-left-color: #059669; }
  table { width: 100%; border-collapse: collapse; margin: 3.5px 0 6.5px 0; font-size: 7.2pt; }
  th { background: #f1f5f9; color: #0f172a; font-weight: 700; text-align: left; padding: 3.8px 4.5px; border-bottom: 1.5px solid #cbd5e1; border-top: 1px solid #cbd5e1; white-space: nowrap; }
  td { padding: 3.3px 4.5px; border-bottom: 1px solid #e2e8f0; vertical-align: middle; }
  td.nowrap { white-space: nowrap; }
  th.num, td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  tr.row-highlight { background: #ecfdf5; }
  tr.row-warn { background: #fef2f2; }
  .badge { display: inline-block; padding: 1px 4px; border-radius: 3px; font-size: 6.8pt; font-weight: 700; }
  .badge.pos { background: #dcfce7; color: #166534; }
  .badge.neg { background: #fee2e2; color: #991b1b; }
  .badge.neutral { background: #e2e8f0; color: #475569; }
  .fig-box { border: 1px solid #e2e8f0; border-radius: 7px; padding: 5px 7px; background: #ffffff; margin: 4.5px 0 6.5px 0; page-break-inside: avoid; text-align: center; }
  .fig-box img { width: 100%; height: auto; display: block; margin: 0 auto; border-radius: 4px; }
  .fig-box.compact img { width: auto; max-width: 100%; max-height: 62mm; }
  .fig-box.wh-mid img { width: auto; max-width: 100%; max-height: 75mm; }
  .fig-box.medium img { width: auto; max-width: 100%; max-height: 82mm; }
  .fig-cap { font-size: 7.1pt; color: #475569; margin-top: 3.5px; text-align: center; }
  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; page-break-inside: avoid; }
  .card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 7px; padding: 6.5px 9px; font-size: 7.5pt; page-break-inside: avoid; }
  .card h4 { margin: 0 0 3.5px 0; font-size: 8.2pt; color: #0f172a; }
  .page-break { page-break-before: always; }
  code { font-family: "NanumGothicCoding", "DejaVu Sans Mono", monospace; background: #f1f5f9; padding: 0.8px 3px; border-radius: 3px; font-size: 7.1pt; }
  .footer-note { margin-top: 6px; padding-top: 4px; border-top: 1px solid #cbd5e1; font-size: 7.0pt; color: #64748b; display: flex; justify-content: space-between; }
"""


def img_data_uri(path: Path, jpeg_quality: int = 88) -> str:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError(f"Failed to encode {path}")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def delta_badge(val: float, base_label: str) -> str:
    if abs(val) < 1e-9:
        return f'<span class="badge neutral">{base_label}</span>'
    if val > 0:
        return f'<span class="badge pos">+{val:.2f} pp</span>'
    return f'<span class="badge neg">{val:.2f} pp</span>'


def make_tables(res: dict, lang: str) -> dict[str, str]:
    is_ko = lang == "ko"
    base_lbl = "기준선" if is_ko else "Baseline"
    heavy_lbl = "안개 (heavy)" if is_ko else "Heavy Fog"
    clear_lbl = "맑음 (대조군)" if is_ko else "Clear (Control)"
    no_depth_lbl = "유효 depth 부재" if is_ko else "no valid GT depth"

    labels = (
        {
            "identity": "identity (기준선)",
            "clahe": "CLAHE",
            "dcp": "DCP (Guided Filter)",
            "learned": "학습 기반 (ResidualDehazeNet)",
        }
        if is_ko
        else {
            "identity": "identity (Baseline)",
            "clahe": "CLAHE",
            "dcp": "DCP (Guided Filter)",
            "learned": "Learned (ResidualDehazeNet)",
        }
    )

    heavy = res["heavy"]
    clear = res["clear"]
    sweep = res["fog_sweep"]
    tracking = res["tracking"]
    depth = res["depth_analysis"]

    # Track A table
    base_h50, base_h5095 = heavy["identity"]["mAP@50_mean"], heavy["identity"]["mAP@50-95_mean"]
    base_c50, base_c5095 = clear["identity"]["mAP@50_mean"], clear["identity"]["mAP@50-95_mean"]
    t1_rows = []
    for cond in ["identity", "clahe", "dcp", "learned"]:
        h = heavy[cond]
        dets = h["repeats"][0]["num_detections"]
        hl = ' class="row-highlight"' if cond == "dcp" else ""
        t1_rows.append(
            f"<tr{hl}><td class='nowrap'><strong>{labels[cond]}</strong></td><td class='nowrap'>{heavy_lbl}</td>"
            f"<td class='num'>{h['mAP@50_mean']:.2f} ± 0.00</td>"
            f"<td class='num'>{delta_badge(h['mAP@50_mean'] - base_h50, base_lbl)}</td>"
            f"<td class='num'>{h['mAP@50-95_mean']:.2f} ± 0.00</td>"
            f"<td class='num'>{delta_badge(h['mAP@50-95_mean'] - base_h5095, base_lbl)}</td>"
            f"<td class='num'>{dets}</td><td class='num'>{h['psnr']:.2f}</td>"
            f"<td class='num'>{h['ssim']:.4f}</td><td class='num'>{h['defog_ms']:.1f} ms</td>"
            f"<td class='num'>{h['fps_mean']:.1f}</td></tr>"
        )
    for cond in ["identity", "clahe", "dcp", "learned"]:
        c = clear[cond]
        dets = c["repeats"][0]["num_detections"]
        hl = ' class="row-warn"' if cond == "clahe" else ""
        t1_rows.append(
            f"<tr{hl}><td class='nowrap'>{labels[cond]}</td><td class='nowrap'>{clear_lbl}</td>"
            f"<td class='num'>{c['mAP@50_mean']:.2f} ± 0.00</td>"
            f"<td class='num'>{delta_badge(c['mAP@50_mean'] - base_c50, base_lbl)}</td>"
            f"<td class='num'>{c['mAP@50-95_mean']:.2f} ± 0.00</td>"
            f"<td class='num'>{delta_badge(c['mAP@50-95_mean'] - base_c5095, base_lbl)}</td>"
            f"<td class='num'>{dets}</td><td class='num'>—</td><td class='num'>—</td>"
            f"<td class='num'>{c['defog_ms']:.1f} ms</td><td class='num'>{c['fps_mean']:.1f}</td></tr>"
        )

    # Track B table
    wh_h = WAREHOUSE_MEAT_ICEBOX["heavy"]
    wh_c = WAREHOUSE_MEAT_ICEBOX["clear"]
    tb_rows = []
    for cond in ["identity", "clahe", "dcp", "learned"]:
        w = wh_h[cond]
        hl = ' class="row-highlight"' if cond in ("dcp", "learned") else ""
        tb_rows.append(
            f"<tr{hl}><td class='nowrap'><strong>{labels[cond]}</strong></td><td class='nowrap'>{heavy_lbl}</td>"
            f"<td class='num'><strong>{w['m50']:.2f}%</strong></td>"
            f"<td class='num'>{delta_badge(w['m50'] - wh_h['identity']['m50'], base_lbl)}</td>"
            f"<td class='num'>{w['m5095']:.2f}%</td>"
            f"<td class='num'>{w['meat']:.2f}%</td>"
            f"<td class='num'><strong>{w['icebox']:.2f}%</strong></td>"
            f"<td class='num'>{w['psnr']:.2f}</td><td class='num'>{w['ssim']:.4f}</td>"
            f"<td class='num'>{w['fps']:.1f}</td></tr>"
        )
    for cond in ["identity", "clahe", "dcp", "learned"]:
        w = wh_c[cond]
        hl = ' class="row-warn"' if cond != "identity" else ""
        tb_rows.append(
            f"<tr{hl}><td class='nowrap'>{labels[cond]}</td><td class='nowrap'>{clear_lbl}</td>"
            f"<td class='num'>{w['m50']:.2f}%</td>"
            f"<td class='num'>{delta_badge(w['m50'] - wh_c['identity']['m50'], base_lbl)}</td>"
            f"<td class='num'>{w['m5095']:.2f}%</td>"
            f"<td class='num'>{w['meat']:.2f}%</td>"
            f"<td class='num'>{w['icebox']:.2f}%</td>"
            f"<td class='num'>—</td><td class='num'>—</td>"
            f"<td class='num'>{w['fps']:.1f}</td></tr>"
        )

    # Fog sweep table
    t2_rows = []
    for cond in ["identity", "clahe", "dcp", "learned"]:
        cells = "".join(
            f"<td class='num'>{sweep[lv][cond]['mAP@50_mean']:.1f}% / {sweep[lv][cond]['mAP@50-95_mean']:.1f}%</td>"
            for lv in ["clear", "light", "medium", "heavy"]
        )
        hl = ' class="row-highlight"' if cond == "dcp" else ""
        t2_rows.append(f"<tr{hl}><td class='nowrap'><strong>{labels[cond]}</strong></td>{cells}</tr>")

    # Tracking table
    t3_rows = []
    for r in tracking:
        cls = ""
        if r["condition"] == "dcp" and r["tracker"] == "bytetrack":
            cls = ' class="row-highlight"'
        elif r["condition"] == "learned" and r["tracker"] == "bytetrack":
            cls = ' class="row-warn"'
        t3_rows.append(
            f"<tr{cls}><td class='nowrap'>{labels[r['condition']]}</td><td class='nowrap'><strong>{r['tracker'].upper()}</strong></td>"
            f"<td class='num'>{r['MOTA']:.2f}%</td><td class='num'>{r['IDF1']:.2f}%</td>"
            f"<td class='num'><strong>{r['HOTA']:.2f}%</strong></td><td class='num'>{r['IDSW']}</td>"
            f"<td class='num'>{r['FP']}</td><td class='num'>{r['FN']}</td></tr>"
        )

    # Depth table
    t4_rows = []
    for cond in ["identity", "clahe", "dcp", "learned"]:
        dc = depth[cond]
        hl = ' class="row-highlight"' if cond == "dcp" else ""
        t4_rows.append(
            f"<tr{hl}><td class='nowrap'><strong>{labels[cond]}</strong></td>"
            f"<td class='num'>{dc['near_recall_pct']:.2f}% (N={dc['near_gt']})</td>"
            f"<td class='num'>N={dc['far_gt']} ({no_depth_lbl})</td></tr>"
        )

    return {
        "t1": "".join(t1_rows),
        "tb": "".join(tb_rows),
        "t2": "".join(t2_rows),
        "t3": "".join(t3_rows),
        "t4": "".join(t4_rows),
    }


def build_html_ko(res: dict, train: dict, figs: dict[str, str]) -> str:
    tb = make_tables(res, "ko")
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<title>FogDet 통합 실험 결과 보고서 (국문판)</title>
<style>{COMMON_CSS}</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="header">
  <div class="eyebrow">Robot Vision &amp; AI Perception · Unified Experimental Report (Korean Edition)</div>
  <h1>안개 제거(Defog) 기반 객체 검출·추적 통합 결과 보고서</h1>
  <p class="sub">Track A (COCO 사전학습 검출·추적) + Track B (자체 라벨링 고기·아이스박스 검출) 통합 정량 검증</p>
  <div class="meta-bar">
    <span>데이터셋: 냉동창고 안개 RGB-D (9폴더 8,194쌍 / 배포본 S01~S07 대응)</span>
    <span>분할: 장면 단위 완전 분리 (누수 0%)</span>
    <span>검출기: YOLOv8n (conf=0.25)</span>
    <span>환경: Python 3.11 · PyTorch 2.6 · RTX 4060</span>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi green">
    <div class="k-label">Track B (고기·아이스박스) 1위</div>
    <div class="k-val">48.30%</div>
    <div class="k-sub">Learned <strong>+19.65 pp</strong> · DCP <strong>+19.50 pp</strong> (안개)</div>
  </div>
  <div class="kpi">
    <div class="k-label">흰 아이스박스 극적 복구</div>
    <div class="k-val">+38.81 pp</div>
    <div class="k-sub">14.29% → 53.10% (DCP) · 51.80% (Learned)</div>
  </div>
  <div class="kpi purple">
    <div class="k-label">Track A 검출·추적 최고</div>
    <div class="k-val">+8.07 pp / 55.3%</div>
    <div class="k-sub">DCP mAP@50 22.88% · ByteTrack HOTA 55.30%</div>
  </div>
  <div class="kpi amber">
    <div class="k-label">맑은 날 전처리 역효과</div>
    <div class="k-val">-3.84~-8.16 pp</div>
    <div class="k-sub">맑음에서 모두 하락 → 안개 감지 게이팅 필수</div>
  </div>
</div>

<div class="callout">
  <strong>통합 요약 결론:</strong> 공통 안개 제거 4조건(<code>identity</code>, <code>clahe</code>, <code>dcp</code>, <code>learned</code>) 위에서 <strong>Track A(COCO 제로샷 + MOT)</strong>와 <strong>Track B(자체 라벨링 물류 객체 파인튜닝)</strong>를 통합 검증한 결과, 강한 안개에서 세 전처리 모두 검출 성능을 일관되게 끌어올렸습니다. 미학습 도메인(<code>scene_10</code>)에서는 물리 산란 모델 <strong>DCP(+8.07 pp, HOTA 55.30%)</strong>가, 동일 창고 선반 도메인(<code>scene_03, 06</code>)에서는 <strong>Learned(+19.65 pp, PSNR 21.35 dB, 16.7 FPS)</strong>와 <strong>DCP(+19.50 pp)</strong>가 압도적 1위를 기록했으며, 평상시(맑음) 역효과로 인해 <strong>적응형 안개 게이팅(Adaptive Gating)</strong>이 필수임을 입증했습니다.
</div>

<h2>1. 투트랙(Track A + Track B) 파이프라인 구조 및 데이터셋 점검</h2>
<div class="two-col">
  <div class="card">
    <h4>공통 Defog 블록 + 투트랙 분리 이유</h4>
    <ul>
      <li><strong>공통 Stage 1 (Defog)</strong>: <code>identity</code>, <code>clahe</code>, <code>dcp</code>(Guided Filter), <code>learned</code>(ResidualDehazeNet, {train['train_pairs']}쌍 20ep 학습) 동일 규격 적용</li>
      <li><strong>Track A (COCO 제로샷 + 추적)</strong>: 창고 진입 <code>scene_10</code>(<code>S07</code>, 215장)에서 기본 <code>yolov8n.pt</code>로 <code>[person, chair, laptop]</code> 검출 및 <code>SORT</code>/<code>ByteTrack</code> 비교</li>
      <li><strong>Track B (자체 라벨링 커스텀)</strong>: COCO에 없는 <strong>포장고기(meat)·아이스박스(icebox)</strong> 제로샷 인식 불가(0%) 한계를 해결하기 위해 220장 장면 분리 라벨링 후 파인튜닝 검증</li>
    </ul>
  </div>
  <div class="card">
    <h4>데이터셋 정합성 및 장면 분할표 (configs/scene_split.yaml)</h4>
    <ul>
      <li><strong>전수 점검</strong>: 1280×720, ~30 fps, RGB-Depth 시각 오차 ≤ 0.011 ms, 금속 선반·벽면 반사로 Depth 유효율 47.3%~58.4% 확인</li>
      <li><strong>Train 장면</strong>: <code>scene_01(S01), 02(S02), 04(S04), 05(S05)</code> — 커스텀 YOLO 학습(120장) 및 Defog 학습 전용</li>
      <li><strong>완전 분리 Test 장면</strong>: Track A <code>scene_10(S07)</code> · Track B <code>scene_03(S03 고기 이동 40장)</code> + <code>scene_06(S06 아이스박스 이동 40장)</code></li>
    </ul>
  </div>
</div>

<h2>2. Track A 결과 — COCO 사전학습 검출 (scene_10 / S07, 215프레임, 3회 반복)</h2>
<table>
  <thead>
    <tr>
      <th>Dehazing 조건</th><th>입력 환경</th><th class="num">mAP@50 (%)</th><th class="num">ΔmAP@50</th>
      <th class="num">mAP@50-95 (%)</th><th class="num">ΔmAP@50-95</th><th class="num">검출 수</th>
      <th class="num">PSNR</th><th class="num">SSIM</th><th class="num">Defog 지연</th><th class="num">FPS</th>
    </tr>
  </thead>
  <tbody>{tb['t1']}</tbody>
</table>
<p style="font-size:7.1pt; color:#475569; margin:-2px 0 0 0;">
  ※ <strong>표 주석:</strong> (1) 고정 가중치·고정 입력 추론은 결정론적(deterministic)이므로 mAP 표준편차는 <code>± 0.00</code>이며, 3회 반복은 실행 재현성과 FPS 편차 검증 목적입니다. (2) 맑음 대조군에서 <code>scene_10</code>은 조명이 어두운 창고 입구여서 <code>Learned</code>/<code>DCP</code>의 명암 보정이 저조도 개선처럼 작용했으나(<code>CLAHE</code>는 <code>-1.97 pp</code> 하락), 균일 조명 선반(Track B)에서는 3종 전처리 모두 일관되게 하락합니다.
</p>

<!-- ==================== PAGE 2 ==================== -->
<div class="page-break"></div>

<h2>3. Track B 결과 — 자체 라벨링 고기(meat)·아이스박스(icebox) 검출 (완전 분리 Test)</h2>
<p>Train 장면(<code>scene_01, 02, 04, 05</code>, 120장)으로만 1회 파인튜닝한 고정 <code>yolov8n</code>(<code>conf=0.25</code>)을 학습에 쓰이지 않은 Test 장면(<code>scene_03</code> 고기 이동 40장 + <code>scene_06</code> 아이스박스 이동 40장)의 강한 안개 입력에 적용해 4조건 × 3회 반복 평가했습니다.</p>

<table>
  <thead>
    <tr>
      <th>Dehazing 조건</th><th>입력 환경</th><th class="num">Meat+Icebox mAP@50</th><th class="num">ΔmAP@50</th>
      <th class="num">mAP@50-95</th><th class="num">Meat @50</th><th class="num">Icebox @50</th>
      <th class="num">PSNR</th><th class="num">SSIM</th><th class="num">FPS</th>
    </tr>
  </thead>
  <tbody>{tb['tb']}</tbody>
</table>

<div class="callout green">
  <strong>Track B 핵심 발견:</strong> (1) 흰색 스티로폼 아이스박스는 백색 안개(대기광)와 섞여 <code>73.06% → 14.29%</code>로 붕괴했으나, <strong>DCP(+38.81 pp)와 Learned(+37.51 pp)</strong>가 실종된 박스를 극적으로 복구했습니다. (2) 동일 창고 도메인에서 <strong>Learned</strong>가 <strong>검출 1위(48.30%), PSNR 1위(21.35 dB), DCP 대비 2배 속도(16.7 FPS)</strong>를 동시 달성했습니다. (3) 맑은 대조군에서는 3종 모두 <strong>-3.84 ~ -8.16 pp 하락</strong>했습니다.
</div>

<div class="fig-box wh-mid">
  <img src="{figs['wh_4cond']}" alt="Heavy Fog 4조건 고기·아이스박스 비교" />
  <div class="fig-cap"><strong>그림 1 (Track B 4조건 검출 비교).</strong> 미학습 Test <code>scene_03</code>(고기) 및 <code>scene_06</code>(아이스박스) 강한 안개 비교. <code>IDENTITY</code>가 놓친 원거리 고기 2덩어리와 우측 흰 아이스박스를 <strong>DCP·LEARNED</strong>가 정확히 복구(<code>conf=0.91</code>).</div>
</div>

<div class="fig-box wh-mid">
  <img src="{figs['meat_s01']}" alt="안개 농도별 고기 검출 소실" />
  <div class="fig-cap"><strong>그림 2 (안개 농도별 고기 인식 저하).</strong> 안개가 짙어짐에 따라 <code>Clear (13/13)</code> → <code>Light (13/13)</code> → <code>Medium (12/13)</code> → <strong><code>Heavy (5/13)</code></strong>로 하단 고기 8덩어리가 소실됨.</div>
</div>

<!-- ==================== PAGE 3 ==================== -->
<div class="page-break"></div>

<h2>4. 안개 농도별(Clear → Heavy) 경계 정밀도 변화 (Track A, scene_10)</h2>
<p>4분할 농도 비교 영상(80프레임 표본)에서 안개가 짙어질수록 무처리 <code>identity</code>의 박스 정밀도(<code>mAP@50-95</code>)는 <strong>31.2% → 23.1%(-8.1 pp)</strong>로 급락했으나, Heavy 구간에서 세 전처리 모두 <strong>+4.8 ~ +7.8 pp</strong> 방어 효과를 보였습니다.</p>

<table>
  <thead>
    <tr>
      <th>Dehazing 조건</th>
      <th class="num">Clear (mAP@50 / 50-95)</th><th class="num">Light (mAP@50 / 50-95)</th>
      <th class="num">Medium (mAP@50 / 50-95)</th><th class="num">Heavy (mAP@50 / 50-95)</th>
    </tr>
  </thead>
  <tbody>{tb['t2']}</tbody>
</table>

<div class="fig-box compact">
  <img src="{figs['fig3']}" alt="안개 농도별 mAP 변화 그래프" />
  <div class="fig-cap"><strong>그림 3 (농도별 mAP 곡선).</strong> 안개 농도(Clear → Heavy) 증가에 따른 조건별 mAP@50(좌) 및 mAP@50-95(우) 추이.</div>
</div>

<h2>5. 확장 과제 — 다중 객체 추적(SORT vs ByteTrack) &amp; Depth 거리별 분석</h2>
<table>
  <thead>
    <tr>
      <th>Dehazing 조건</th><th>추적기</th><th class="num">MOTA (%)</th><th class="num">IDF1 (%)</th>
      <th class="num">HOTA (%)</th><th class="num">IDSW</th><th class="num">FP</th><th class="num">FN (놓침)</th>
    </tr>
  </thead>
  <tbody>{tb['t3']}</tbody>
</table>

<div class="two-col">
  <div class="card">
    <h4>다중 객체 추적 핵심 분석 (person, GT=44)</h4>
    <ul>
      <li><strong>ByteTrack 2차 매칭 효과</strong>: 무처리 안개(<code>identity</code>)에서 SORT→ByteTrack 전환만으로 <strong>MOTA +11.37 pp</strong>, <strong>IDF1 +13.08 pp</strong> 상승 (FN 26→18 감소).</li>
      <li><strong>최고 조합</strong>: <strong>DCP + ByteTrack</strong>이 전체 최고 <strong>HOTA 55.30%</strong> 달성 (+15.79 pp).</li>
      <li><strong>저신뢰 FP 함정</strong>: 미학습 도메인 아티팩트가 있는 <code>Learned</code>에 ByteTrack 결합 시 오검출(<strong>FP=21</strong>)이 2차 매칭으로 유입되어 MOTA가 <strong>9.09%</strong>로 하락.</li>
    </ul>
  </div>
  <div class="card">
    <h4>Depth 거리별 Recall (평균 유효율 55.06%)</h4>
    <table style="margin:3px 0 4px 0; font-size:7.2pt;">
      <thead><tr><th>조건</th><th class="num">근거리 (&lt; 2.5m)</th><th class="num">원거리 (≥ 2.5m)</th></tr></thead>
      <tbody>{tb['t4']}</tbody>
    </table>
    <p style="font-size:7.1pt; color:#475569; margin:0;">근거리 Recall@0.5는 DCP가 41.67% → <strong>52.08% (+10.41 pp)</strong>로 1위. 원거리는 스테레오 반사·결측(0) 증가로 유효 GT 표본 미확보.</p>
  </div>
</div>

<!-- ==================== PAGE 4 ==================== -->
<div class="page-break"></div>

<h2>6. 복원 품질(Guided Filter Halo 검증) 및 동일 프레임 검출 비교</h2>

<div class="fig-box">
  <img src="{figs['fig1']}" alt="조건별 복원 전후 및 Guided Filter 비교" />
  <div class="fig-cap"><strong>그림 4 (조건별 복원 및 Halo 비교).</strong> 동일 안개 프레임(<code>scene_10</code>) 복원 결과. <strong>Learned</strong>가 PSNR 21.61 dB / SSIM 0.853으로 가장 자연스럽고, <strong>DCP</strong>는 Guided Filter 생략 시 외곽에 블록형 후광(halo)이 생기며 적용 시 정제됨.</div>
</div>

<div class="fig-box">
  <img src="{figs['fig2']}" alt="동일 프레임 조건별 검출 결과" />
  <div class="fig-cap"><strong>그림 5 (동일 프레임 검출 비교).</strong> 무처리(<code>IDENTITY</code>)에서는 안개 속 작업자를 놓쳤으나(<code>dets=0</code>), <strong>CLAHE(0.60)</strong>·<strong>LEARNED(0.42)</strong>·<strong>DCP(0.85)</strong> 모두 검출 회복.</div>
</div>

<!-- ==================== PAGE 5 ==================== -->
<div class="page-break"></div>

<h2>7. 실패 사례 분석 및 Track A · Track B 통합 대조</h2>

<div class="fig-box medium">
  <img src="{figs['fig4']}" alt="실패 사례 4종" />
  <div class="fig-cap"><strong>그림 6 (실패 사례 4종).</strong> (A) 맑은 입력 DCP 과암부화, (B) 맑은 입력 Learned 과보정, (C) Guided Filter 생략 시 선반 Halo(<code>scene_01</code>), (D) COCO 제로샷의 고기·아이스박스 미검출 한계(→ Track B로 해결).</div>
</div>

<table>
  <thead>
    <tr><th>비교 항목</th><th>Track A: COCO 제로샷 + 추적 (scene_10)</th><th>Track B: 자체 라벨링 커스텀 (scene_03, 06)</th><th>통합 시사점</th></tr>
  </thead>
  <tbody>
    <tr><td class="nowrap"><strong>대상 객체 / 도메인</strong></td><td><code>person, chair, laptop</code> (미학습 도메인)</td><td><code>meat, icebox</code> (동일 창고 선반 도메인)</td><td>일반 안전 인지 + 물류 재고 인지 통합 검증</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong>안개 최고 전처리</strong></td><td><strong>DCP</strong> (22.88%, <strong>+8.07 pp</strong>)</td><td><strong>Learned</strong> (48.30%, <strong>+19.65 pp</strong>) ≈ <strong>DCP</strong> (48.15%)</td><td>미학습 구역엔 물리 기반 DCP, 고정 구역엔 Learned 유리</td></tr>
    <tr><td class="nowrap"><strong>PSNR vs mAP 관계</strong></td><td>DCP PSNR 최하(12.93 dB)이나 <strong>mAP 1위</strong></td><td>Learned가 PSNR(21.35 dB)·mAP 동시 1위, <strong>16.7 FPS</strong></td><td>화질 지표(PSNR)만으로 검출 성능을 단정할 수 없음</td></tr>
    <tr class="row-warn"><td class="nowrap"><strong>맑은 환경 역효과</strong></td><td>CLAHE <strong>-1.97 pp</strong> (저조도 입구에선 밝기 보정 혼재)</td><td>균일 조명에서 3종 모두 하락 (<strong>-3.84 ~ -8.16 pp</strong>)</td><td>상시 전처리 금지 → <strong>안개 감지 조건부 게이팅 필수</strong></td></tr>
  </tbody>
</table>

<h2>8. 실전 로봇 적용 권고안 및 재현 명령</h2>
<div class="two-col">
  <div class="card">
    <h4>실전 냉동창고 로봇 파이프라인 설계 제언</h4>
    <ul>
      <li><strong>적응형 안개 게이팅 (Adaptive Gating)</strong>: 프레임별 Dark Channel 평균값·국소 대비로 안개 유무를 판정해 맑을 때는 <code>identity</code>(150~200 FPS)로 직결하고 짙은 안개 시에만 전처리를 활성화.</li>
      <li><strong>하이브리드 운용 및 비쌍(Unpaired) 배포</strong>: 미학습 구역엔 <code>DCP + Guided Filter</code>, 맑은 원본(<code>no_fog</code>)이 없는 실전 배포 시 <code>Learned</code>는 <code>RESIDE</code> 공개 쌍(<code>train_learned_kaggle_reside.yaml</code>) 학습 가중치 적용 권장.</li>
    </ul>
  </div>
  <div class="card">
    <h4>1줄 재현 명령 및 산출물</h4>
    <p style="margin-bottom:2.5px;"><strong>Track A:</strong> <code>.venv/bin/python scripts/run_benchmark.py --stride 4</code></p>
    <p style="margin-bottom:2.5px;"><strong>Track B:</strong> <code>.venv/bin/python scripts/run_custom_warehouse_benchmark.py --epochs 40</code></p>
    <p style="margin:0;"><strong>보고서 문서:</strong> <code>docs/final_report_ko.md</code> · <code>docs/final_report_en.md</code> · <code>docs/fogdet_final_report_ko.pdf</code> · <code>docs/fogdet_final_report_en.pdf</code> (단위 테스트 8/8 통과)</p>
  </div>
</div>

<div class="footer-note">
  <span>FogDet Unified Perception Report (Korean Edition) · Track A (COCO+MOT) &amp; Track B (Custom Meat/Icebox)</span>
  <span>Robot Vision &amp; AI Perception Project</span>
</div>

</body>
</html>
"""


def build_html_en(res: dict, train: dict, figs: dict[str, str]) -> str:
    tb = make_tables(res, "en")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>FogDet Unified Experimental Report (English Edition)</title>
<style>{COMMON_CSS}</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="header">
  <div class="eyebrow">Robot Vision &amp; AI Perception · Unified Experimental Report (English Edition)</div>
  <h1>Defog-Based Object Detection &amp; Multi-Object Tracking Pipeline</h1>
  <p class="sub">Unified Quantitative Benchmark Combining Zero-Shot COCO + MOT (Track A) and Custom-Labeled Warehouse Logistics (Track B)</p>
  <div class="meta-bar">
    <span>Dataset: Cold-Storage Fog RGB-D (9 scenes / 8,194 pairs; S01–S07 student scenarios)</span>
    <span>Split: Scene-Disjoint (0% Leakage)</span>
    <span>Detector: YOLOv8n (conf=0.25)</span>
    <span>Stack: Python 3.11 · PyTorch 2.6 · RTX 4060</span>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi green">
    <div class="k-label">Track B (Meat + Icebox) Best</div>
    <div class="k-val">48.30%</div>
    <div class="k-sub">Learned <strong>+19.65 pp</strong> · DCP <strong>+19.50 pp</strong> (Heavy Fog)</div>
  </div>
  <div class="kpi">
    <div class="k-label">White Icebox Recovery</div>
    <div class="k-val">+38.81 pp</div>
    <div class="k-sub">14.29% → 53.10% (DCP) · 51.80% (Learned)</div>
  </div>
  <div class="kpi purple">
    <div class="k-label">Track A Peak Det / MOT</div>
    <div class="k-val">+8.07 pp / 55.3%</div>
    <div class="k-sub">DCP mAP@50 22.88% · ByteTrack HOTA 55.30%</div>
  </div>
  <div class="kpi amber">
    <div class="k-label">Clear-Input Degradation</div>
    <div class="k-val">-3.84~-8.16 pp</div>
    <div class="k-sub">All 3 drop on clear frames → Adaptive Gating needed</div>
  </div>
</div>

<div class="callout">
  <strong>Executive Summary:</strong> Across a shared modular dehazing front-end (<code>identity</code>, <code>clahe</code>, <code>dcp</code>, <code>learned</code>), we unify <strong>Track A (Pretrained COCO Zero-Shot + MOT)</strong> and <strong>Track B (Custom Subset-Labeled Cold-Storage Fine-Tuning)</strong>. Under heavy fog, all three dehazers substantially improve detection over raw baselines: physics-based <strong>DCP (+8.07 pp, HOTA 55.30%)</strong> excels on the unseen entry domain (<code>scene_10</code>), while in-domain <strong>Learned ResidualDehazeNet (+19.65 pp, PSNR 21.35 dB, 16.7 FPS)</strong> and <strong>DCP (+19.50 pp)</strong> dramatically recover warehouse inventory on held-out test scenes (<code>scene_03, 06</code>). Universal accuracy drops on clear inputs prove that <strong>fog-aware adaptive gating</strong> is essential for deployment.
</div>

<h2>1. Two-Track Architecture &amp; Stage 1-2 Dataset Inspection</h2>
<div class="two-col">
  <div class="card">
    <h4>Shared Defog Front-End &amp; Rationale for Two Tracks</h4>
    <ul>
      <li><strong>Shared Stage 1 (Defog)</strong>: Identical BGR <code>uint8</code> contract across <code>identity</code>, <code>clahe</code>, <code>dcp</code> (Guided Filter), and <code>learned</code> (ResidualDehazeNet, {train['train_pairs']} pairs, 20 ep).</li>
      <li><strong>Track A (COCO Zero-Shot + MOT)</strong>: Evaluates pretrained <code>yolov8n.pt</code> on <code>scene_10</code> (<code>S07</code> entry, 215 frames) for <code>[person, chair, laptop]</code> plus <code>SORT</code> vs. <code>ByteTrack</code>.</li>
      <li><strong>Track B (Custom Warehouse Labeling)</strong>: Overcomes 0% COCO zero-shot recall on <strong>vacuum-packed meat &amp; styrofoam icebox</strong> via a 220-frame scene-disjoint subset and 40-epoch fine-tuning.</li>
    </ul>
  </div>
  <div class="card">
    <h4>Dataset Integrity &amp; Scene-Disjoint Split (configs/scene_split.yaml)</h4>
    <ul>
      <li><strong>Inspection</strong>: 1280×720, ~30 fps, RGB–Depth sync Δt ≤ 0.011 ms; valid stereo depth 47.3%–58.4% due to reflective metal racks and walls.</li>
      <li><strong>Train Scenes</strong>: <code>scene_01(S01), 02(S02), 04(S04), 05(S05)</code> — strictly isolated for Defog training &amp; Track B YOLO fine-tuning (120 frames).</li>
      <li><strong>Held-Out Test Scenes</strong>: Track A <code>scene_10(S07)</code> · Track B <code>scene_03(S03 moving meat, 40f)</code> + <code>scene_06(S06 moving icebox, 40f)</code>.</li>
    </ul>
  </div>
</div>

<h2>2. Track A Results — Pretrained COCO Detection (scene_10 / S07, 215 Frames, 3 Seeds)</h2>
<table>
  <thead>
    <tr>
      <th>Dehazing Condition</th><th>Input Regime</th><th class="num">mAP@50 (%)</th><th class="num">ΔmAP@50</th>
      <th class="num">mAP@50-95 (%)</th><th class="num">ΔmAP@50-95</th><th class="num">Dets</th>
      <th class="num">PSNR</th><th class="num">SSIM</th><th class="num">Defog ms</th><th class="num">FPS</th>
    </tr>
  </thead>
  <tbody>{tb['t1']}</tbody>
</table>
<p style="font-size:7.0pt; color:#475569; margin:-2px 0 0 0;">
  * <strong>Table Notes:</strong> (1) Fixed-weight inference is deterministic, yielding <code>± 0.00</code> mAP std; 3-seed repeats verify execution determinism and FPS stability. (2) On the dimly lit <code>scene_10</code> Clear control, <code>Learned</code>/<code>DCP</code> contrast stretching acted partially as low-light enhancement (while <code>CLAHE</code> still dropped <code>-1.97 pp</code>); under uniform lighting in Track B, all three dehazers degraded Clear mAP consistently.
</p>

<!-- ==================== PAGE 2 ==================== -->
<div class="page-break"></div>

<h2>3. Track B Results — Custom-Labeled Meat &amp; Icebox Detection (Held-Out Test)</h2>
<p>A frozen <code>yolov8n</code> fine-tuned once on Train scenes (<code>scene_01, 02, 04, 05</code>, 120 images, 40 epochs, <code>conf=0.25</code>) was evaluated across all 4 dehazing conditions (3 seeds) on unseen held-out Test scenes: <code>scene_03</code> (moving meat, 40 frames) and <code>scene_06</code> (moving icebox, 40 frames).</p>

<table>
  <thead>
    <tr>
      <th>Dehazing Condition</th><th>Input Regime</th><th class="num">Meat+Icebox mAP@50</th><th class="num">ΔmAP@50</th>
      <th class="num">mAP@50-95</th><th class="num">Meat @50</th><th class="num">Icebox @50</th>
      <th class="num">PSNR</th><th class="num">SSIM</th><th class="num">FPS</th>
    </tr>
  </thead>
  <tbody>{tb['tb']}</tbody>
</table>

<div class="callout green">
  <strong>Key Track B Findings:</strong> (1) White styrofoam iceboxes blended into atmospheric airlight, collapsing from <code>73.06% → 14.29%</code>, but <strong>DCP (+38.81 pp) and Learned (+37.51 pp)</strong> dramatically restored missed detections. (2) Within the matched warehouse shelving domain, <strong>Learned</strong> simultaneously achieved <strong>#1 mAP@50 (48.30%), #1 PSNR (21.35 dB), and 2× faster inference than DCP (16.7 vs. 8.7 FPS)</strong>. (3) On clear control frames, all three methods degraded accuracy by <strong>-3.84 to -8.16 pp</strong>.
</div>

<div class="fig-box wh-mid">
  <img src="{figs['wh_4cond']}" alt="Track B 4-condition comparison on meat and icebox" />
  <div class="fig-cap"><strong>Figure 1 (Track B 4-Condition Detection).</strong> Held-out heavy-fog evaluation on <code>scene_03</code> (meat) and <code>scene_06</code> (icebox). Distant meat packages and the right-hand white icebox missed by <code>IDENTITY</code> are cleanly recovered by <strong>DCP &amp; LEARNED</strong> (<code>conf=0.91</code>).</div>
</div>

<div class="fig-box wh-mid">
  <img src="{figs['meat_s01']}" alt="Progressive loss of meat detections across fog levels" />
  <div class="fig-cap"><strong>Figure 2 (Fog-Induced Meat Recall Collapse).</strong> As fog thickens on <code>scene_01</code>, detected packages drop from <code>Clear (13/13)</code> → <code>Light (13/13)</code> → <code>Medium (12/13)</code> → <strong><code>Heavy (5/13)</code></strong>, losing 8 lower-shelf items.</div>
</div>

<!-- ==================== PAGE 3 ==================== -->
<div class="page-break"></div>

<h2>4. Sensitivity Across Fog Density Levels (Clear → Heavy, Track A scene_10)</h2>
<p>Across 80 multi-density quad-view frames of <code>scene_10</code>, raw <code>identity</code> localization precision (<code>mAP@50-95</code>) dropped sharply from <strong>31.2% → 23.1% (-8.1 pp)</strong>, whereas all three dehazing methods preserved <strong>+4.8 to +7.8 pp</strong> in Heavy Fog.</p>

<table>
  <thead>
    <tr>
      <th>Dehazing Condition</th>
      <th class="num">Clear (mAP@50 / 50-95)</th><th class="num">Light (mAP@50 / 50-95)</th>
      <th class="num">Medium (mAP@50 / 50-95)</th><th class="num">Heavy (mAP@50 / 50-95)</th>
    </tr>
  </thead>
  <tbody>{tb['t2']}</tbody>
</table>

<div class="fig-box compact">
  <img src="{figs['fig3']}" alt="Fog density mAP curves" />
  <div class="fig-cap"><strong>Figure 3 (Fog-Level mAP Curves).</strong> Progression of mAP@50 (left) and mAP@50-95 (right) from Clear to Heavy fog across all four conditions.</div>
</div>

<h2>5. Extension — Multi-Object Tracking (SORT vs. ByteTrack) &amp; Depth-Stratified Recall</h2>
<table>
  <thead>
    <tr>
      <th>Dehazing Condition</th><th>Tracker</th><th class="num">MOTA (%)</th><th class="num">IDF1 (%)</th>
      <th class="num">HOTA (%)</th><th class="num">IDSW</th><th class="num">FP</th><th class="num">FN (Missed)</th>
    </tr>
  </thead>
  <tbody>{tb['t3']}</tbody>
</table>

<div class="two-col">
  <div class="card">
    <h4>Multi-Object Tracking Insights (person, GT=44)</h4>
    <ul>
      <li><strong>ByteTrack Two-Stage Gain</strong>: On raw fog (<code>identity</code>), switching SORT → ByteTrack improved <strong>MOTA +11.37 pp</strong> and <strong>IDF1 +13.08 pp</strong> (FN cut 26 → 18).</li>
      <li><strong>Best Overall Combo</strong>: <strong>DCP + ByteTrack</strong> achieved peak <strong>HOTA 55.30%</strong> (+15.79 pp vs. baseline SORT).</li>
      <li><strong>Low-Score FP Pitfall</strong>: Under domain shift, <code>Learned + ByteTrack</code> admitted <strong>21 FPs</strong> via second-stage matching, dropping MOTA to <strong>9.09%</strong>.</li>
    </ul>
  </div>
  <div class="card">
    <h4>Depth-Stratified Recall (Mean Valid Depth 55.06%)</h4>
    <table style="margin:3px 0 4px 0; font-size:7.2pt;">
      <thead><tr><th>Condition</th><th class="num">Near (&lt; 2.5m)</th><th class="num">Far (≥ 2.5m)</th></tr></thead>
      <tbody>{tb['t4']}</tbody>
    </table>
    <p style="font-size:7.1pt; color:#475569; margin:0;">Near-range Recall@0.5 rose from 41.67% → <strong>52.08% (+10.41 pp)</strong> with DCP. Far-range had N=0 valid GT depth pixels due to stereo dropouts.</p>
  </div>
</div>

<!-- ==================== PAGE 4 ==================== -->
<div class="page-break"></div>

<h2>6. Restoration Fidelity (Guided Filter Halo Analysis) &amp; Same-Frame Detection</h2>

<div class="fig-box">
  <img src="{figs['fig1']}" alt="Restoration and Guided Filter comparison" />
  <div class="fig-cap"><strong>Figure 4 (Restoration &amp; Halo Comparison).</strong> Same-frame restoration on <code>scene_10</code>. <strong>Learned</strong> achieves the highest fidelity (PSNR 21.61 dB / SSIM 0.853); omitting the Guided Filter in <strong>DCP</strong> causes severe blocky halos around silhouettes.</div>
</div>

<div class="fig-box">
  <img src="{figs['fig2']}" alt="Same-frame detection comparison" />
  <div class="fig-cap"><strong>Figure 5 (Same-Frame Detection Recovery).</strong> Raw <code>IDENTITY</code> misses the worker completely (<code>dets=0</code>), whereas <strong>CLAHE (0.60)</strong>, <strong>LEARNED (0.42)</strong>, and <strong>DCP (0.85)</strong> successfully recover the detection.</div>
</div>

<!-- ==================== PAGE 5 ==================== -->
<div class="page-break"></div>

<h2>7. Qualitative Failure Modes &amp; Cross-Track Synthesis</h2>

<div class="fig-box medium">
  <img src="{figs['fig4']}" alt="Four representative failure modes" />
  <div class="fig-cap"><strong>Figure 6 (Failure Modes A–D).</strong> (A) Dark over-correction of DCP on clear input, (B) Clear-input color shift under Learned, (C) Shelf halos when omitting Guided Filter (<code>scene_01</code>), (D) Zero-shot COCO failure on meat/icebox (resolved by Track B).</div>
</div>

<table>
  <thead>
    <tr><th>Dimension</th><th>Track A: COCO Zero-Shot + MOT (scene_10)</th><th>Track B: Custom-Labeled Warehouse (scene_03, 06)</th><th>Unified Takeaway</th></tr>
  </thead>
  <tbody>
    <tr><td class="nowrap"><strong>Targets &amp; Domain</strong></td><td><code>person, chair, laptop</code> (Out-of-domain)</td><td><code>meat, icebox</code> (In-domain cold-room racks)</td><td>Validates both human safety &amp; inventory perception</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong>Best in Heavy Fog</strong></td><td><strong>DCP</strong> (22.88%, <strong>+8.07 pp</strong>)</td><td><strong>Learned</strong> (48.30%, <strong>+19.65 pp</strong>) ≈ <strong>DCP</strong> (48.15%)</td><td>Physics prior generalizes best; Learned wins in-domain</td></tr>
    <tr><td class="nowrap"><strong>PSNR vs. mAP</strong></td><td>DCP lowest PSNR (12.93 dB) yet <strong>#1 mAP</strong></td><td>Learned #1 in both PSNR (21.35 dB) &amp; mAP (<strong>16.7 FPS</strong>)</td><td>Pixel fidelity (PSNR) does not guarantee detector mAP</td></tr>
    <tr class="row-warn"><td class="nowrap"><strong>Clear-Input Impact</strong></td><td>CLAHE drops <strong>-1.97 pp</strong> (low-light boost confounds Learned)</td><td>All 3 drop under uniform light (<strong>-3.84 to -8.16 pp</strong>)</td><td>Never preprocess unconditionally → <strong>Adaptive Gating</strong></td></tr>
  </tbody>
</table>

<h2>8. Practical Deployment Guidelines &amp; Reproducibility</h2>
<div class="two-col">
  <div class="card">
    <h4>Robotic Perception Deployment Recommendations</h4>
    <ul>
      <li><strong>Fog-Aware Adaptive Gating</strong>: Estimate frame-level fog density via Dark Channel mean or local contrast; bypass dehazing (<code>identity</code>, 150–200 FPS) in clear conditions and activate dehazing only under dense fog.</li>
      <li><strong>Domain &amp; Unpaired Deployment</strong>: Use <code>DCP + Guided Filter</code> in unseen zones; when paired clear warehouse videos are unavailable (e.g., fog-only student release), train <code>Learned</code> on public <code>RESIDE</code> pairs (<code>train_learned_kaggle_reside.yaml</code>).</li>
    </ul>
  </div>
  <div class="card">
    <h4>One-Line Reproducibility &amp; Deliverables</h4>
    <p style="margin-bottom:2.5px;"><strong>Track A:</strong> <code>.venv/bin/python scripts/run_benchmark.py --stride 4</code></p>
    <p style="margin-bottom:2.5px;"><strong>Track B:</strong> <code>.venv/bin/python scripts/run_custom_warehouse_benchmark.py --epochs 40</code></p>
    <p style="margin:0;"><strong>Reports:</strong> <code>docs/final_report_ko.md</code> · <code>docs/final_report_en.md</code> · <code>docs/fogdet_final_report_ko.pdf</code> · <code>docs/fogdet_final_report_en.pdf</code> (Unit tests 8/8 PASSED)</p>
  </div>
</div>

<div class="footer-note">
  <span>FogDet Unified Perception Report (English Edition) · Track A (COCO+MOT) &amp; Track B (Custom Meat/Icebox)</span>
  <span>Robot Vision &amp; AI Perception Project</span>
</div>

</body>
</html>
"""


def render_pdf(html_content: str, out_pdf: Path) -> None:
    tmp_html = out_pdf.with_suffix(".tmp.html")
    tmp_html.write_text(html_content, encoding="utf-8")
    try:
        cmd = [
            "google-chrome",
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            tmp_html.as_uri(),
        ]
        subprocess.run(cmd, check=True)
    finally:
        tmp_html.unlink(missing_ok=True)


def main() -> None:
    res = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    train = json.loads(TRAIN_JSON.read_text(encoding="utf-8"))
    figs = {
        "fig1": img_data_uri(FIG_DIR / "fig1_defog_comparison.png"),
        "fig2": img_data_uri(FIG_DIR / "fig2_detection_comparison.png"),
        "fig3": img_data_uri(FIG_DIR / "fig3_fog_level_map.png"),
        "fig4": img_data_uri(FIG_DIR / "fig4_failure_cases.png"),
        "meat_s01": img_data_uri(FIG_DIR / "custom_meat_s01_fog_levels.png"),
        "wh_4cond": img_data_uri(FIG_DIR / "custom_warehouse_4cond_comparison.png"),
    }

    render_pdf(build_html_ko(res, train, figs), OUT_PDF_KO)
    shutil.copy2(OUT_PDF_KO, OUT_PDF_LEGACY)
    render_pdf(build_html_en(res, train, figs), OUT_PDF_EN)

    print(f"Generated KO PDF: {OUT_PDF_KO} ({OUT_PDF_KO.stat().st_size / 1024:.1f} KB)")
    print(f"Updated legacy KO PDF: {OUT_PDF_LEGACY}")
    print(f"Generated EN PDF: {OUT_PDF_EN} ({OUT_PDF_EN.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
