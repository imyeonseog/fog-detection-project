#!/usr/bin/env python3
"""Build airy, editorial-grade 7-page Korean & English A4 PDF unified reports combining:
- Section 1: Project Background, Problem Statement, Objectives & Research Questions
- Section 2: Two-Track Pipeline Architecture & Stage 1-2 Dataset Inspection
- Section 3: Track A — Pretrained COCO Detection (scene_10 / S07)
- Section 4: Fog-Density Sensitivity, Multi-Object Tracking (SORT vs ByteTrack) & Depth Recall
- Section 5: Track B — Custom-Labeled Warehouse Detection (meat & icebox, Held-Out Test)
- Section 6: Restoration Fidelity (Guided Filter Halo) & Fog-Induced Recall Collapse
- Section 7: Failure Modes, Cross-Track Synthesis & Deployment Recommendations

Typography tuned per language for effortless readability:
- Korean: NanumBarunGothic (body) + NanumSquare_ac (headings), 9.2pt, line-height 1.70, letter-spacing -0.012em, word-break: keep-all
- English: Lato + Noto Sans, 9.2pt, line-height 1.64, letter-spacing 0.008em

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


BASE_CSS = """
  @page { size: A4; margin: 14mm 15mm 14mm 15mm; }
  * { box-sizing: border-box; }
  body {
    color: #1f2937;
    margin: 0;
    padding: 0;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }
  body.ko {
    font-family: "NanumBarunGothic", "NanumSquare_ac", "Noto Sans CJK KR", sans-serif;
    font-size: 9.1pt;
    line-height: 1.68;
    letter-spacing: -0.012em;
    word-break: keep-all;
  }
  body.ko h1, body.ko h2, body.ko h3, body.ko h4 {
    font-family: "NanumSquare_ac", "NanumBarunGothic", sans-serif;
    letter-spacing: -0.02em;
  }
  body.en {
    font-family: "Lato", "Noto Sans", "Liberation Sans", sans-serif;
    font-size: 9.1pt;
    line-height: 1.62;
    letter-spacing: 0.008em;
  }
  body.en h1, body.en h2, body.en h3, body.en h4 {
    font-family: "Lato", "Noto Sans", sans-serif;
    letter-spacing: -0.01em;
  }

  /* Cover header */
  .header {
    border-top: 4px solid #1b4fd8;
    border-bottom: 1.5px solid #0f172a;
    padding: 13px 0 12px 0;
    margin-bottom: 14px;
  }
  .header .eyebrow {
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 7.4pt;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #1b4fd8;
    font-weight: 700;
    margin-bottom: 5px;
  }
  .header h1 {
    font-size: 17.5pt;
    margin: 0 0 6px 0;
    font-weight: 800;
    line-height: 1.26;
    color: #0f172a;
  }
  .header .sub {
    font-size: 9.2pt;
    color: #475569;
    margin: 0;
    line-height: 1.55;
  }
  .meta-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid #e2e8f0;
    font-size: 7.8pt;
    color: #475569;
    letter-spacing: 0;
  }
  .meta-bar strong { color: #0f172a; }

  /* Headings & text */
  h2 {
    font-size: 11.4pt;
    color: #0f172a;
    border-left: 3.5px solid #1b4fd8;
    padding-left: 9px;
    margin: 14px 0 8px 0;
    font-weight: 800;
    line-height: 1.35;
  }
  h2.top { margin-top: 0; }
  h3 {
    font-size: 9.6pt;
    color: #0f172a;
    margin: 10px 0 4px 0;
    font-weight: 800;
    line-height: 1.38;
  }
  p { margin: 0 0 7.5px 0; }
  ul, ol { margin: 4px 0 8px 0; padding-left: 17px; }
  li { margin-bottom: 4.5px; }
  strong { color: #0f172a; font-weight: 700; }

  code {
    font-family: "DejaVu Sans Mono", "NanumGothicCoding", monospace;
    background: #f1f5f9;
    color: #0f172a;
    padding: 1px 4px;
    margin: 0 1px;
    border-radius: 2.5px;
    font-size: 8.0pt;
    letter-spacing: 0;
  }

  /* KPI strip */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 10px 0 12px 0;
  }
  .kpi {
    background: #f8fafc;
    border-top: 2.5px solid #1b4fd8;
    border-bottom: 1px solid #e2e8f0;
    padding: 8px 10px;
  }
  .kpi.green { border-top-color: #0f766e; }
  .kpi.amber { border-top-color: #b91c1c; }
  .kpi.slate { border-top-color: #334155; }
  .kpi .k-label { font-size: 7.4pt; color: #64748b; font-weight: 700; margin-bottom: 3px; line-height: 1.3; }
  .kpi .k-val { font-size: 13.0pt; font-weight: 800; color: #0f172a; line-height: 1.2; letter-spacing: -0.01em; font-variant-numeric: tabular-nums; }
  .kpi .k-sub { font-size: 7.3pt; color: #475569; margin-top: 3px; line-height: 1.4; }

  /* Callouts */
  .callout {
    background: #f8fafc;
    border-left: 3.5px solid #1b4fd8;
    padding: 9px 12px;
    margin: 8px 0 11px 0;
    font-size: 8.6pt;
    line-height: 1.62;
  }
  .callout.green { background: #f0fdfa; border-left-color: #0f766e; }
  .callout.warn { background: #fef2f2; border-left-color: #b91c1c; }

  /* Structural grids */
  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; page-break-inside: avoid; margin: 6px 0 10px 0; }
  .three-col { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; page-break-inside: avoid; margin: 6px 0 10px 0; }
  .panel {
    border-top: 1.5px solid #0f172a;
    background: #ffffff;
    padding: 9px 2px 4px 2px;
    font-size: 8.5pt;
    line-height: 1.62;
  }
  .panel.tinted {
    border-top: 2px solid #1b4fd8;
    background: #f8fafc;
    padding: 9px 11px;
  }
  .panel h4 { margin: 0 0 5px 0; font-size: 9.1pt; color: #0f172a; font-weight: 800; line-height: 1.35; }
  .panel ul { margin: 3px 0 0 0; padding-left: 15px; }
  .panel li { margin-bottom: 4px; }

  /* Booktabs academic tables */
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 9px 0;
    font-size: 7.9pt;
    line-height: 1.42;
    letter-spacing: 0;
  }
  thead tr {
    border-top: 1.8px solid #0f172a;
    border-bottom: 1.2px solid #0f172a;
  }
  th {
    background: #ffffff;
    color: #0f172a;
    font-weight: 800;
    text-align: left;
    padding: 5.5px 5.5px;
    white-space: nowrap;
  }
  td {
    padding: 5.0px 5.5px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: middle;
  }
  tbody tr:last-child td { border-bottom: 1.5px solid #0f172a; }
  td.nowrap { white-space: nowrap; }
  th.num, td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  tr.row-highlight td { background: #eef3fe; color: #0f172a; }
  tr.row-warn td { background: #fef2f2; }
  tr.sep td { border-top: 1.3px solid #94a3b8; }

  .delta-pos { color: #0f766e; font-weight: 800; }
  .delta-neg { color: #b91c1c; font-weight: 800; }
  .delta-base { color: #64748b; font-weight: 600; }

  .table-note {
    font-size: 7.8pt;
    color: #475569;
    line-height: 1.55;
    margin: 0 0 10px 0;
  }

  /* Figures */
  .fig-box {
    border: 1px solid #e2e8f0;
    padding: 8px 9px;
    background: #ffffff;
    margin: 8px 0 11px 0;
    page-break-inside: avoid;
    text-align: center;
  }
  .fig-box img {
    width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }
  .fig-box.tall img { width: auto; max-width: 100%; max-height: 100mm; }
  .fig-box.mid img { width: auto; max-width: 100%; max-height: 86mm; }
  .fig-box.compact img { width: auto; max-width: 100%; max-height: 62mm; }
  .fig-box.fail img { width: auto; max-width: 100%; max-height: 76mm; }
  .fig-cap {
    font-size: 8.0pt;
    color: #475569;
    margin-top: 6px;
    text-align: left;
    line-height: 1.55;
  }

  /* Simple architecture strip */
  .arch-strip {
    display: grid;
    grid-template-columns: 1.1fr 16px 1.4fr 16px 1.8fr;
    align-items: center;
    gap: 4px;
    margin: 8px 0 12px 0;
  }
  .arch-node {
    border: 1px solid #cbd5e1;
    border-top: 2.5px solid #0f172a;
    padding: 8px 9px;
    font-size: 7.9pt;
    line-height: 1.5;
    background: #ffffff;
  }
  .arch-node.accent {
    border-top-color: #1b4fd8;
    background: #f8fafc;
  }
  .arch-node .an-t { font-weight: 800; color: #0f172a; margin-bottom: 3px; font-size: 8.4pt; }
  .arch-arr { text-align: center; color: #64748b; font-weight: 800; font-size: 11pt; }

  .page-break { page-break-before: always; }
  .footer-note {
    margin-top: 10px;
    padding-top: 6px;
    border-top: 1px solid #cbd5e1;
    font-size: 7.5pt;
    color: #64748b;
    display: flex;
    justify-content: space-between;
    letter-spacing: 0;
  }
"""


def img_data_uri(path: Path, jpeg_quality: int = 90) -> str:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError(f"Failed to encode {path}")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def delta_span(val: float, base_label: str) -> str:
    if abs(val) < 1e-9:
        return f'<span class="delta-base">{base_label}</span>'
    if val > 0:
        return f'<span class="delta-pos">+{val:.2f} pp</span>'
    return f'<span class="delta-neg">{val:.2f} pp</span>'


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
            "learned": "Learned (ResidualDehazeNet)",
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
            f"<td class='num'>{delta_span(h['mAP@50_mean'] - base_h50, base_lbl)}</td>"
            f"<td class='num'>{h['mAP@50-95_mean']:.2f} ± 0.00</td>"
            f"<td class='num'>{delta_span(h['mAP@50-95_mean'] - base_h5095, base_lbl)}</td>"
            f"<td class='num'>{dets}</td><td class='num'>{h['psnr']:.2f}</td>"
            f"<td class='num'>{h['ssim']:.4f}</td><td class='num'>{h['defog_ms']:.1f} ms</td>"
            f"<td class='num'>{h['fps_mean']:.1f}</td></tr>"
        )
    for idx, cond in enumerate(["identity", "clahe", "dcp", "learned"]):
        c = clear[cond]
        dets = c["repeats"][0]["num_detections"]
        cls_list = []
        if idx == 0:
            cls_list.append("sep")
        if cond == "clahe":
            cls_list.append("row-warn")
        cls_attr = f' class="{" ".join(cls_list)}"' if cls_list else ""
        t1_rows.append(
            f"<tr{cls_attr}><td class='nowrap'>{labels[cond]}</td><td class='nowrap'>{clear_lbl}</td>"
            f"<td class='num'>{c['mAP@50_mean']:.2f} ± 0.00</td>"
            f"<td class='num'>{delta_span(c['mAP@50_mean'] - base_c50, base_lbl)}</td>"
            f"<td class='num'>{c['mAP@50-95_mean']:.2f} ± 0.00</td>"
            f"<td class='num'>{delta_span(c['mAP@50-95_mean'] - base_c5095, base_lbl)}</td>"
            f"<td class='num'>{dets}</td><td class='num'>—</td><td class='num'>—</td>"
            f"<td class='num'>{c['defog_ms']:.1f} ms</td><td class='num'>{c['fps_mean']:.1f}</td></tr>"
        )

    wh_h = WAREHOUSE_MEAT_ICEBOX["heavy"]
    wh_c = WAREHOUSE_MEAT_ICEBOX["clear"]
    tb_rows = []
    for cond in ["identity", "clahe", "dcp", "learned"]:
        w = wh_h[cond]
        hl = ' class="row-highlight"' if cond in ("dcp", "learned") else ""
        tb_rows.append(
            f"<tr{hl}><td class='nowrap'><strong>{labels[cond]}</strong></td><td class='nowrap'>{heavy_lbl}</td>"
            f"<td class='num'><strong>{w['m50']:.2f}%</strong></td>"
            f"<td class='num'>{delta_span(w['m50'] - wh_h['identity']['m50'], base_lbl)}</td>"
            f"<td class='num'>{w['m5095']:.2f}%</td>"
            f"<td class='num'>{w['meat']:.2f}%</td>"
            f"<td class='num'><strong>{w['icebox']:.2f}%</strong></td>"
            f"<td class='num'>{w['psnr']:.2f}</td><td class='num'>{w['ssim']:.4f}</td>"
            f"<td class='num'>{w['fps']:.1f}</td></tr>"
        )
    for idx, cond in enumerate(["identity", "clahe", "dcp", "learned"]):
        w = wh_c[cond]
        cls_list = []
        if idx == 0:
            cls_list.append("sep")
        if cond != "identity":
            cls_list.append("row-warn")
        cls_attr = f' class="{" ".join(cls_list)}"' if cls_list else ""
        tb_rows.append(
            f"<tr{cls_attr}><td class='nowrap'>{labels[cond]}</td><td class='nowrap'>{clear_lbl}</td>"
            f"<td class='num'>{w['m50']:.2f}%</td>"
            f"<td class='num'>{delta_span(w['m50'] - wh_c['identity']['m50'], base_lbl)}</td>"
            f"<td class='num'>{w['m5095']:.2f}%</td>"
            f"<td class='num'>{w['meat']:.2f}%</td>"
            f"<td class='num'>{w['icebox']:.2f}%</td>"
            f"<td class='num'>—</td><td class='num'>—</td>"
            f"<td class='num'>{w['fps']:.1f}</td></tr>"
        )

    t2_rows = []
    for cond in ["identity", "clahe", "dcp", "learned"]:
        cells = "".join(
            f"<td class='num'>{sweep[lv][cond]['mAP@50_mean']:.1f}% / {sweep[lv][cond]['mAP@50-95_mean']:.1f}%</td>"
            for lv in ["clear", "light", "medium", "heavy"]
        )
        hl = ' class="row-highlight"' if cond == "dcp" else ""
        t2_rows.append(f"<tr{hl}><td class='nowrap'><strong>{labels[cond]}</strong></td>{cells}</tr>")

    t3_rows = []
    for r in tracking:
        if r["condition"] not in ("identity", "clahe", "dcp", "learned"):
            continue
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
<style>{BASE_CSS}</style>
</head>
<body class="ko">

<!-- ==================== PAGE 1: Background, Objectives & Executive Summary ==================== -->
<div class="header">
  <div class="eyebrow">Robot Vision &amp; AI Perception · Unified Experimental Report (Korean Edition)</div>
  <h1>안개 제거(Defog) 기반 객체 검출·추적 통합 결과 보고서</h1>
  <p class="sub">냉동창고 안개 RGB-D 환경에서 공통 전처리 4조건을 적용한 COCO 기준선(Track A) 및 자체 라벨링 물류 객체(Track B) 통합 정량 검증</p>
  <div class="meta-bar">
    <span><strong>데이터셋:</strong> 냉동창고 안개 RGB-D (9폴더 8,194쌍 / 배포본 S01–S07 대응)</span>
    <span><strong>분할:</strong> 장면 단위 완전 분리 (누수 0%)</span>
    <span><strong>검출기:</strong> YOLOv8n (conf=0.25)</span>
    <span><strong>환경:</strong> Python 3.11 · PyTorch 2.6 · RTX 4060</span>
  </div>
</div>

<h2>1. 프로젝트 배경, 문제 정의 및 핵심 목표</h2>

<p>냉동·저온 물류창고는 출입문 개폐 시 발생하는 저온 수증기와 결로로 인해 시야가 상시 저하되는 환경입니다. 안개가 끼면 물리적 대기 산란으로 <strong>영상의 국소 대비가 사라지고 객체 경계가 백색 배경 속으로 흐려지면서</strong>, 객체 검출기의 미검출(FN)이 급증하고 신뢰도(confidence) 하락으로 다중 객체 추적(MOT) 트랙까지 연쇄적으로 끊어집니다. 나아가 범용 사전학습 모델(COCO 80클래스)에는 포장고기·아이스박스 등 창고 특화 물류 객체가 아예 없어 제로샷 검출이 불가능합니다.</p>

<div class="three-col">
  <div class="panel tinted">
    <h4>목표 1 · 표준 모듈형 파이프라인</h4>
    <p style="margin:0;">새로운 신경망 발명이 아니라, 입출력 규격을 통일한 <code>Defog → Detection → Tracking → Evaluation</code> 테스트베드를 구축해 앞단 전처리 4조건만 공정하게 교체 비교합니다.</p>
  </div>
  <div class="panel tinted">
    <h4>목표 2 · 투트랙 통제 정량 검증</h4>
    <p style="margin:0;">검출기 가중치와 임계값(<code>conf=0.25</code>)을 고정한 채 <strong>Track A(COCO 제로샷 + 추적)</strong>와 <strong>Track B(자체 라벨링 고기·아이스박스)</strong>에서 <code>mAP</code>·<code>HOTA</code> 향상을 증명합니다.</p>
  </div>
  <div class="panel tinted">
    <h4>목표 3 · 실전 로봇 배포 기준 도출</h4>
    <p style="margin:0;">복원 화질(<code>PSNR/SSIM</code>)과 검출(<code>mAP</code>)의 괴리, 맑은 날 전처리 역효과, 처리 속도(<code>FPS</code>) 대가를 정량화해 <strong>적응형 안개 게이팅</strong> 설계를 도출합니다.</p>
  </div>
</div>

<h3>핵심 검증 질문 (Research Questions)</h3>
<ul>
  <li><strong>RQ1 (검출 효용):</strong> 안개 제거 전처리가 검출률(<code>mAP@50</code>)과 박스 경계 정밀도(<code>mAP@50-95</code>)를 실제로 얼마나 향상시키는가?</li>
  <li><strong>RQ2 (추적 및 도메인 일반화):</strong> 전처리와 <code>ByteTrack</code> 2차 매칭의 결합이 <code>MOTA</code>·<code>HOTA</code>를 높이는가? 학습 기반 모델은 미학습 도메인 vs 동일 도메인에서 어떻게 다른가?</li>
  <li><strong>RQ3 (화질·속도·부작용):</strong> 사람 눈에 자연스러운 복원(<code>PSNR/SSIM</code>)이 검출 1위로 이어지는가? 맑은 날 역효과와 속도(<code>FPS</code>) 비용은 어느 수준인가?</li>
</ul>

<h2>요약 (Executive Summary)</h2>

<div class="kpi-grid">
  <div class="kpi green">
    <div class="k-label">Track B (고기·아이스박스) 1위</div>
    <div class="k-val">48.30%</div>
    <div class="k-sub">Learned <strong>+19.65 pp</strong> · DCP <strong>+19.50 pp</strong></div>
  </div>
  <div class="kpi">
    <div class="k-label">흰 아이스박스 극적 복구</div>
    <div class="k-val">+38.81 pp</div>
    <div class="k-sub">14.29% → 53.10% (DCP) · 51.80% (Learned)</div>
  </div>
  <div class="kpi slate">
    <div class="k-label">Track A 검출 · 추적 최고</div>
    <div class="k-val">+8.07 pp / 55.3%</div>
    <div class="k-sub">DCP mAP@50 22.88% · ByteTrack HOTA</div>
  </div>
  <div class="kpi amber">
    <div class="k-label">맑은 날 전처리 역효과</div>
    <div class="k-val">-3.84 ~ -8.16 pp</div>
    <div class="k-sub">Track B 3종 모두 하락 → 게이팅 필수</div>
  </div>
</div>

<div class="callout">
  <strong>핵심 결론 요약:</strong> 강한 안개(heavy fog) 환경에서 <strong>CLAHE·DCP·Learned(ResidualDehazeNet) 세 전처리 모두 기준선(identity) 대비 검출 성능을 크게 향상</strong>시켰습니다. 미학습 창고 입구 도메인(Track A)에서는 물리 산란 모델인 <strong>DCP(+8.07 pp, HOTA 55.30%)</strong>가, 동일 창고 선반 도메인(Track B)에서는 <strong>Learned(+19.65 pp, PSNR 21.35 dB, 16.7 FPS)</strong>와 <strong>DCP(+19.50 pp)</strong>가 압도적 효과를 보였습니다. 반면 균일 조명 맑은 입력에서는 3종 모두 하락해 <strong>안개 감지 기반 조건부 게이팅</strong>이 필수임을 증명했습니다.
</div>

<!-- ==================== PAGE 2: Architecture & Dataset Inspection ==================== -->
<div class="page-break"></div>

<h2 class="top">2. 투트랙 파이프라인 아키텍처 및 데이터셋 정량 점검</h2>

<p>앞단의 <strong>안개 제거(Defog) 4조건은 동일한 입출력 규격(<code>BGR uint8 (H, W, 3)</code>)으로 공유</strong>되며, 뒷단 검출 대상의 도메인 특성에 따라 두 트랙으로 상호 보완 검증을 수행했습니다.</p>

<div class="arch-strip">
  <div class="arch-node">
    <div class="an-t">입력 (RGB-D)</div>
    1280×720 · ~30 fps<br/>Heavy Fog RGB + Depth<br/><code>frames.csv</code> 1:1 정합
  </div>
  <div class="arch-arr">→</div>
  <div class="arch-node accent">
    <div class="an-t">공통 Stage 1 · Defog 4종</div>
    1. <code>identity</code> (원본 기준선)<br/>
    2. <code>clahe</code> (LAB 국소 대비)<br/>
    3. <code>dcp</code> (Guided Filter 정제)<br/>
    4. <code>learned</code> (ResDehazeNet)
  </div>
  <div class="arch-arr">→</div>
  <div class="arch-node">
    <div class="an-t">투트랙 검출 · 추적 · 평가</div>
    <strong>Track A (COCO + MOT):</strong> <code>scene_10</code> · <code>person/chair/laptop</code> · <code>SORT/ByteTrack</code><br/>
    <strong>Track B (자체 라벨링):</strong> <code>scene_03, 06</code> · <code>meat/icebox</code> 파인튜닝 평가
  </div>
</div>

<h3>2.1 데이터셋 전수 점검 및 장면 단위 분할표 (<code>configs/scene_split.yaml</code>)</h3>
<p>전체 9개 폴더(8,194 RGB-D 쌍; 학생 배포본 7개 핵심 시나리오 <code>S01</code>–<code>S07</code> 대응)를 전수 점검한 결과, RGB–Depth 최대 시각 오차는 <code>≤ 0.011 ms</code>로 정합성이 우수했으나 냉동창고의 무질감 벽면·금속 선반 반사로 인해 Depth의 <code>41%–53%</code>가 결측(<code>0</code>)임을 확인했습니다. 인접 프레임 누수(leakage)를 차단하기 위해 <strong>장면 단위로 Train과 Test를 완전히 분리</strong>했습니다.</p>

<table>
  <thead>
    <tr>
      <th>폴더명</th><th>배포 코드</th><th>시나리오 내용</th><th class="num">프레임 수</th><th class="num">최대 시각오차</th><th class="num">Depth 유효율</th><th>분할 및 실험 활용 역할</th>
    </tr>
  </thead>
  <tbody>
    <tr><td class="nowrap"><code>scene_01</code></td><td class="nowrap"><code>S01</code></td><td>포장고기 여러 개 · 고정</td><td class="num">1,054</td><td class="num">0.002 ms</td><td class="num">47.87%</td><td><strong>Train</strong> (Defog {train['train_pairs']}쌍 · Track B 25장)</td></tr>
    <tr><td class="nowrap"><code>scene_02</code></td><td class="nowrap"><code>S02</code></td><td>포장고기 한 개 · 고정</td><td class="num">1,069</td><td class="num">0.003 ms</td><td class="num">56.45%</td><td><strong>Train</strong> (Defog · Track B 25장)</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>scene_03</code></strong></td><td class="nowrap"><strong><code>S03</code></strong></td><td><strong>포장고기 한 개 · 이동</strong></td><td class="num"><strong>934</strong></td><td class="num">0.002 ms</td><td class="num">58.44%</td><td><strong>Track B 완전 분리 Test</strong> (고기 이동 40장)</td></tr>
    <tr><td class="nowrap"><code>scene_04</code></td><td class="nowrap"><code>S04</code></td><td>포장고기 여러 개 · 이동</td><td class="num">1,062</td><td class="num">0.002 ms</td><td class="num">48.55%</td><td><strong>Train</strong> (Defog · Track B 40장)</td></tr>
    <tr><td class="nowrap"><code>scene_05</code></td><td class="nowrap"><code>S05</code></td><td>스티로폼 아이스박스 · 고정</td><td class="num">1,057</td><td class="num">0.002 ms</td><td class="num">47.30%</td><td><strong>Train</strong> (Defog · Track B 30장)</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>scene_06</code></strong></td><td class="nowrap"><strong><code>S06</code></strong></td><td><strong>스티로폼 아이스박스 · 이동</strong></td><td class="num"><strong>992</strong></td><td class="num">0.002 ms</td><td class="num">49.22%</td><td><strong>Track B 완전 분리 Test</strong> (아이스박스 40장)</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>scene_10</code></strong></td><td class="nowrap"><strong><code>S07</code></strong></td><td><strong>창고 진입 30초 풀버전</strong></td><td class="num"><strong>860</strong></td><td class="num">0.011 ms</td><td class="num">55.05%</td><td><strong>Track A 주 Test</strong> (COCO 검출 · MOT · Depth)</td></tr>
    <tr><td class="nowrap"><code>scene_07</code></td><td class="nowrap"><em>제외</em></td><td>창고 진입 20초 컷</td><td class="num">648</td><td class="num">0.002 ms</td><td class="num">50.59%</td><td>보조 점검 (맑은 대조본 없음)</td></tr>
    <tr><td class="nowrap"><code>scene_08</code></td><td class="nowrap"><em>제외</em></td><td>창고 진입 20초 컷</td><td class="num">518</td><td class="num">0.002 ms</td><td class="num">53.28%</td><td>보조 점검 (맑은 대조본 없음)</td></tr>
  </tbody>
</table>

<div class="two-col">
  <div class="panel">
    <h4>고정 통제 변수 (Controlled Variables)</h4>
    <ul>
      <li><strong>검출기:</strong> <code>YOLOv8n</code> (<code>imgsz=640</code>, <code>conf=0.25</code>) 완전 고정, 전처리 조건만 유일하게 변경</li>
      <li><strong>반복 측정:</strong> 모든 조건 3회 반복(<code>seed=42, 43, 44</code>) 평균 ± 표준편차 산출</li>
      <li><strong>학습 기반 모델:</strong> <code>ResidualDehazeNet</code>을 Train 장면({train['train_pairs']}쌍, 20 epoch, Val PSNR {train['best_val_psnr']:.2f} dB)으로만 학습</li>
    </ul>
  </div>
  <div class="panel">
    <h4>라벨 및 참조 영상 정책 (투명 고지)</h4>
    <ul>
      <li>배포 데이터셋은 정답 라벨이 미포함(<code>labels_available: false</code>)</li>
      <li><strong>Track A:</strong> 맑은 참조 영상에서 Teacher(<code>yolov8m</code>, <code>conf=0.40</code>) + <code>ByteTrack</code>으로 참조 GT 구축</li>
      <li><strong>Track B:</strong> 장면 분리 220장 부분집합 라벨링(<code>labeling_manifest.csv</code>) 및 검수기(<code>label_reviewer.py</code>) 구축</li>
    </ul>
  </div>
</div>

<!-- ==================== PAGE 3: Track A Detection ==================== -->
<div class="page-break"></div>

<h2 class="top">3. Track A 실험 결과 — COCO 사전학습 검출 (<code>scene_10</code> / <code>S07</code>)</h2>

<p>창고 진입 테스트 장면 <code>scene_10</code>(균등 샘플링 215프레임, <code>stride=4</code>)에서 사전학습 <code>yolov8n.pt</code>를 변경 없이 고정하고 <code>[person, chair, laptop]</code> 클래스에 대해 4가지 안개 제거 조건을 평가했습니다. 여기서 <code>Learned</code> 모델은 선반 도메인(<code>scene_01, 02, 04, 05</code>)에서만 학습되었으므로 <code>scene_10</code>은 <strong>한 번도 보지 못한 미학습 도메인(Out-of-domain)</strong>에 해당합니다.</p>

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

<p class="table-note">
  <strong>※ 표 주석:</strong> (1) 고정 가중치·고정 입력 추론은 결정론적(deterministic)이므로 mAP 표준편차는 <code>± 0.00</code>이며, 3회 반복은 실행 재현성과 FPS 안정성 검증 목적입니다. (2) 맑음 대조군에서 <code>scene_10</code>은 조명이 어두운 창고 입구여서 <code>Learned</code>/<code>DCP</code>의 명암 보정이 저조도 개선처럼 일부 작용했으나(<code>CLAHE</code>는 <code>-1.97 pp</code> 하락), 균일 조명 선반(Track B)에서는 3종 전처리 모두 일관되게 하락합니다.
</p>

<div class="callout">
  <strong>Track A 핵심 발견 — PSNR/SSIM과 mAP의 뚜렷한 괴리:</strong> <code>Learned</code>는 <code>PSNR 21.59 dB / SSIM 0.7840</code>으로 복원 화질 1위였으나 검출 상승은 <code>+2.76 pp</code>에 그쳤습니다. 반면 <strong><code>DCP (Guided Filter)</code>는 금속 문 과암부화로 PSNR 최하위(<code>12.93 dB</code>)였음에도 경계 대비가 극대화되어 <code>mAP@50 22.88% (+8.07 pp)</code> · <code>mAP@50-95 18.19% (+8.42 pp)</code>로 압도적 1위</strong>를 달성했습니다. 이는 <em>From Fog to Failure</em> (arXiv:2502.02027)의 핵심 논점과 정확히 일치합니다.
</div>

<div class="fig-box tall">
  <img src="{figs['fig2']}" alt="동일 프레임 조건별 검출 결과" />
  <div class="fig-cap"><strong>그림 1 (Track A 동일 프레임 검출 회복 비교).</strong> 강한 안개 프레임(<code>scene_10</code>)에 동일 검출기(<code>yolov8n.pt</code>, <code>conf=0.25</code>)를 적용한 결과, 무처리 기준선(<code>IDENTITY</code>)에서는 작업자를 완전히 놓쳤으나(<code>dets=0</code>), <code>CLAHE (0.60)</code> · <code>LEARNED (0.42)</code> · <strong><code>DCP (0.85)</code></strong> 모두 검출을 회복했습니다.</div>
</div>

<!-- ==================== PAGE 4: Fog Sweep, Tracking & Depth ==================== -->
<div class="page-break"></div>

<h2 class="top">4. 안개 농도별 민감도 및 확장 과제 (다중 객체 추적 · Depth 분석)</h2>

<h3>4.1 안개 농도(Clear → Light → Medium → Heavy)에 따른 경계 정밀도 변화</h3>
<p><code>scene_10</code> 4분할 농도 비교 영상(80프레임 표본)에서 안개 농도가 짙어질수록 무처리 <code>identity</code>의 박스 위치 정밀도(<code>mAP@50-95</code>)는 <strong><code>31.2% → 30.2% → 25.3% → 23.1% (-8.1 pp)</code></strong>로 급락했습니다. 반면 Heavy Fog 구간에서 <code>DCP (30.9%)</code>, <code>Learned (28.4%)</code>, <code>CLAHE (27.9%)</code> 모두 <code>+4.8 ~ +7.8 pp</code>의 정밀도를 방어했습니다.</p>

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
  <div class="fig-cap"><strong>그림 2 (안개 농도별 mAP 추이).</strong> Clear에서 Heavy Fog로 갈수록 기준선(회색)의 <code>mAP@50-95</code>가 급격히 떨어지는 반면 전처리 3종은 Heavy 구간에서 경계 정밀도를 안정적으로 유지합니다.</div>
</div>

<h3>4.2 다중 객체 추적 (<code>SORT</code> vs <code>ByteTrack</code>) 및 Depth 거리별 Recall 분석</h3>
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
  <div class="panel">
    <h4>추적 핵심 분석 (<code>person</code>, GT=44)</h4>
    <ul>
      <li><strong>ByteTrack 2차 매칭 효과:</strong> 무처리 안개(<code>identity</code>)에서 <code>SORT → ByteTrack</code> 전환만으로 <code>FN</code>이 <code>26 → 18</code>로 줄며 <strong>MOTA +11.37 pp, IDF1 +13.08 pp</strong> 상승.</li>
      <li><strong>최고 조합:</strong> <strong>DCP + ByteTrack</strong>이 전체 최고 <strong>HOTA 55.30%</strong> (기준선 SORT 대비 <code>+15.79 pp</code>).</li>
      <li><strong>실패 조건:</strong> 미학습 도메인 오검출이 있는 <code>Learned</code>에 결합 시 <strong>FP=21</strong>이 유입되며 MOTA가 <strong>9.09%</strong>로 급락.</li>
    </ul>
  </div>
  <div class="panel">
    <h4>Depth 거리별 Recall (평균 유효율 55.06%)</h4>
    <table style="margin:4px 0 6px 0; font-size:7.6pt;">
      <thead><tr><th>조건</th><th class="num">근거리 (&lt; 2.5 m)</th><th class="num">원거리 (≥ 2.5 m)</th></tr></thead>
      <tbody>{tb['t4']}</tbody>
    </table>
    <p style="font-size:7.8pt; color:#475569; margin:0;">유효 Depth 픽셀(<code>depth &gt; 0</code>)만 집계. 근거리 Recall@0.5는 <strong>DCP 52.08% (+10.41 pp)</strong>로 1위이며, 원거리는 스테레오 반사 결측으로 유효 GT 표본이 부재했습니다.</p>
  </div>
</div>

<!-- ==================== PAGE 5: Track B Custom Labeling ==================== -->
<div class="page-break"></div>

<h2 class="top">5. Track B 실험 결과 — 자체 라벨링 고기(<code>meat</code>) · 아이스박스(<code>icebox</code>)</h2>

<p>COCO 80클래스에 없는 냉동창고 핵심 물류 객체(진공포장 고기·스티로폼 아이스박스)는 기본 모델로 전혀 검출되지 않습니다(<code>0%</code>). 이를 해결하기 위해 장면 단위로 엄격히 분리된 220장 부분집합 라벨셋(<code>docs/labeling_manifest.csv</code>)을 구축하고, <strong>Train 장면(<code>scene_01, 02, 04, 05</code>, 120장)으로만 <code>yolov8n</code>을 40 epoch 파인튜닝</strong>한 뒤 학습에 전혀 쓰이지 않은 <strong>Test 장면(<code>scene_03</code> 이동 고기 40장 + <code>scene_06</code> 이동 아이스박스 40장)</strong>에서 고정 가중치(<code>conf=0.25</code>)로 4조건 × 3회 반복 평가했습니다.</p>

<table>
  <thead>
    <tr>
      <th>Dehazing 조건</th><th>입력 환경</th><th class="num">Meat+Icebox @50</th><th class="num">ΔmAP@50</th>
      <th class="num">mAP@50-95</th><th class="num">Meat @50</th><th class="num">Icebox @50</th>
      <th class="num">PSNR</th><th class="num">SSIM</th><th class="num">FPS</th>
    </tr>
  </thead>
  <tbody>{tb['tb']}</tbody>
</table>

<p class="table-note">
  <strong>※ 참고:</strong> <code>person</code> 클래스를 포함한 3클래스 전체 매크로 평균에서도 <code>identity 19.10% → CLAHE 25.03% → DCP 32.10% → Learned 32.20%</code>로 완전히 동일한 순위와 상대 향상률(<code>+68.6%</code>)을 나타냅니다.
</p>

<div class="callout green">
  <strong>Track B 핵심 발견 3가지:</strong>
  (1) <strong>흰색 아이스박스의 극적 복구</strong> — 백색 스티로폼 박스는 흰 안개(대기광)에 파묻혀 <code>73.06% → 14.29%</code>로 붕괴했으나 <strong>DCP(+38.81 pp)와 Learned(+37.51 pp)</strong>가 실종된 박스를 복구했습니다.
  (2) <strong>인도메인(In-domain) <code>Learned</code> 우위</strong> — 같은 선반 도메인에서 학습된 <code>ResidualDehazeNet</code>은 <strong>mAP@50 1위(48.30%), PSNR 1위(21.35 dB), DCP 대비 2배 속도(16.7 FPS)</strong>를 동시 달성했습니다.
  (3) <strong>맑은 날 역효과 확증</strong> — 균일 조명 맑은 대조군에서는 3종 전처리 모두 <strong><code>-3.84 ~ -8.16 pp</code></strong> 일제히 하락했습니다.
</div>

<div class="fig-box mid">
  <img src="{figs['wh_4cond']}" alt="Heavy Fog 4조건 고기·아이스박스 비교" />
  <div class="fig-cap"><strong>그림 3 (Track B 미학습 테스트 장면 4조건 검출 비교).</strong> 상단(<code>scene_03</code> 이동 고기)에서 <code>IDENTITY</code>·<code>CLAHE</code>가 놓친 원거리 고기 2덩어리를 <strong>DCP·LEARNED</strong>가 모두 복구(<code>dets=3</code>)했고, 하단(<code>scene_06</code> 이동 아이스박스)에서도 실종된 우측 흰 박스를 높은 신뢰도(<code>LEARNED conf=0.91</code>)로 검출했습니다.</div>
</div>

<!-- ==================== PAGE 6: Restoration Halo & Fog-Level Meat Loss ==================== -->
<div class="page-break"></div>

<h2 class="top">6. 복원 품질(Guided Filter Halo 검증) 및 안개 농도별 물류 객체 소실</h2>

<p>물리 기반 <code>DCP</code> 알고리즘은 패치(<code>15×15</code>) 최소값 연산으로 투과율 지도를 추정하므로, 경계 정제(Guided Filter)를 생략하면 물체 외곽을 따라 블록 형태의 밝은 후광(halo)이 발생해 경계 정밀도(<code>mAP@50-95</code>)를 해칩니다. 그림 4에서 Guided Filter 적용 전후의 경계 품질과 <code>Learned</code>의 자연스러운 색 복원 특성을 비교할 수 있습니다.</p>

<div class="fig-box mid">
  <img src="{figs['fig1']}" alt="조건별 복원 전후 및 Guided Filter 비교" />
  <div class="fig-cap"><strong>그림 4 (조건별 복원 품질 및 Guided Filter Halo 비교).</strong> 동일 안개 프레임(<code>scene_10</code>) 복원 결과. <strong>Learned</strong>가 <code>PSNR 21.61 dB / SSIM 0.853</code>으로 가장 자연스럽고, <strong>DCP</strong>는 Guided Filter 생략 시(상단 우측) 문틀과 사람 외곽에 강한 후광이 발생하며 적용 시(하단 좌측) 경계가 깔끔하게 정제됩니다.</div>
</div>

<p>그림 5는 자체 파인튜닝한 검출기라도 안개가 짙어지면 전처리 없이는 검출률이 급락함을 보여줍니다. <code>Clear</code>와 <code>Light Fog</code>에서는 선반의 진공포장 고기 13덩어리를 모두 정확히 검출하지만, <code>Heavy Fog</code>에 도달하면 하단·원거리 고기 8덩어리가 소실되어 5개만 남습니다.</p>

<div class="fig-box mid">
  <img src="{figs['meat_s01']}" alt="안개 농도별 고기 검출 소실" />
  <div class="fig-cap"><strong>그림 5 (안개 농도 증가에 따른 고기 검출 소실, <code>scene_01</code>).</strong> <code>Clear (13/13)</code> → <code>Light (13/13)</code> → <code>Medium (12/13)</code> → <strong><code>Heavy (5/13)</code></strong>로 짙은 안개에서 하단 고기 8덩어리가 순차적으로 사라지는 현상을 확인했습니다.</div>
</div>

<!-- ==================== PAGE 7: DCP + CLAHE Combination & Video Verification ==================== -->
<div class="page-break"></div>

<h2 class="top">7. 심화 실험 (피드백 반영) — <code>DCP + CLAHE</code> 직렬 조합 및 결합 순서 비교</h2>

<p>단일 <code>DCP</code>의 과암부화(금속 문과 선반 배경이 어둡게 죽는 현상)를 해결하기 위해 <code>DCP</code>와 <code>CLAHE</code>(<code>clip=1.8</code>)를 직렬 결합하고, <strong>결합 순서(<code>DCP → CLAHE</code> vs <code>CLAHE → DCP</code>)에 따른 비대칭 효과</strong>를 Track A·B 양쪽에서 검증했습니다. 아울러 동일 프레임 4분할(<code>Identity | CLAHE | DCP | DCP→CLAHE</code>) 실시간 비교 동영상 2종(<code>docs/videos/</code>)을 제작했습니다.</p>

<table>
  <thead>
    <tr>
      <th>전처리 조건</th><th class="num">Track A @50 / 50-95</th><th class="num">Person @50</th>
      <th class="num">ByteTrack HOTA</th><th class="num">Track B @50</th><th class="num">Icebox @50</th>
      <th class="num">평균 밝기 (L)</th><th class="num">Track B PSNR</th><th class="num">FPS</th>
    </tr>
  </thead>
  <tbody>
    <tr><td class="nowrap"><code>identity</code> (기준선)</td><td class="num">14.81% / 9.77%</td><td class="num">44.43%</td><td class="num">48.94%</td><td class="num">28.81%</td><td class="num">14.56%</td><td class="num">143.1</td><td class="num">15.18 dB</td><td class="num">203.5</td></tr>
    <tr><td class="nowrap"><code>CLAHE</code> 단독</td><td class="num">16.98% / 12.62%</td><td class="num">50.93%</td><td class="num">50.87%</td><td class="num">38.22%</td><td class="num">36.11%</td><td class="num">138.8</td><td class="num">16.25 dB</td><td class="num">56.8</td></tr>
    <tr><td class="nowrap"><code>DCP</code> 단독</td><td class="num">22.88% / 18.19%</td><td class="num">53.80%</td><td class="num">55.30%</td><td class="num"><strong>49.73%</strong></td><td class="num">53.19%</td><td class="num"><span class="delta-neg">46.4</span></td><td class="num">12.27 dB</td><td class="num">8.7</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>DCP → CLAHE</code> (정석)</strong></td><td class="num">19.04% / 15.05%</td><td class="num">42.27%</td><td class="num">50.67%</td><td class="num">45.05%</td><td class="num"><span class="delta-pos">54.39% (1위)</span></td><td class="num"><strong>71.8 (+55%)</strong></td><td class="num"><strong>15.63 dB</strong></td><td class="num">9.7</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>CLAHE → DCP</code> (역순)</strong></td><td class="num"><span class="delta-pos">23.10% / 19.25%</span></td><td class="num"><span class="delta-pos">54.46% (1위)</span></td><td class="num"><span class="delta-pos">57.70% (1위)</span></td><td class="num">45.10%</td><td class="num">54.33%</td><td class="num">54.5</td><td class="num">13.16 dB</td><td class="num">9.9</td></tr>
    <tr><td class="nowrap"><code>Learned</code> (ResDehaze)</td><td class="num">17.57% / 11.32%</td><td class="num">52.70%</td><td class="num">44.60%</td><td class="num">49.13%</td><td class="num">52.33%</td><td class="num">102.8</td><td class="num"><strong>21.29 dB</strong></td><td class="num">16.7</td></tr>
  </tbody>
</table>

<div class="callout green">
  <strong>조합 실험 핵심 발견:</strong>
  (1) <strong><code>DCP → CLAHE</code></strong>는 <code>DCP</code>의 과암부화를 해소해 평균 밝기를 <strong><code>46.4 → 71.8 (+55%)</code></strong>, PSNR을 <strong><code>+3.36 dB</code></strong> 끌어올렸으며 <strong>흰 아이스박스 검출률 <code>54.39% (+39.83 pp, 전체 1위)</code></strong>를 달성했습니다.
  (2) <strong><code>CLAHE → DCP</code></strong>는 마지막 단의 Guided Filter가 <code>CLAHE</code>의 노이즈 증폭을 억제해 <strong>Track A 검출(<code>23.10% / 19.25%</code>), ByteTrack 추적(<code>HOTA 57.70%</code>, <code>FP=4</code>), Depth 근거리 Recall(<code>54.17%</code>) 전 부문 역대 최고치</strong>를 경신했습니다.
  (3) 맑은 대조군에서는 이중 과보정(<code>-10.2 ~ -10.6 pp</code>)이 발생해 적응형 게이팅의 필요성을 재입증했습니다.
</div>

<div class="fig-box tall">
  <img src="{figs['combo']}" alt="DCP+CLAHE 조합 및 순서별 시각·검출 비교" />
  <div class="fig-cap"><strong>그림 6 (DCP+CLAHE 조합 및 순서별 비교).</strong> 3열(<code>DCP Only</code>, <code>Luma 45–57</code>)의 과암부화가 4열(<strong><code>DCP → CLAHE</code></strong>, <code>Luma 70–82</code>)에서 선반·금속 문 디테일과 함께 밝게 복원되며, 비교 동영상 2종은 <code>docs/videos/demo_videos_player.html</code>에서 재생할 수 있습니다.</div>
</div>

<!-- ==================== PAGE 8: Two-Track Labeling Expansion ==================== -->
<div class="page-break"></div>

<h2 class="top">8. 심화 실험 2 — Track B 라벨링 투트랙 확장 (원본 추가 vs 웹 이미지)</h2>

<p>기존 Track B(120장)의 데이터 확장 전략을 검증하기 위해 <strong>동일한 Held-out Test 씬(<code>scene_03</code>, <code>scene_06</code>, 100장)을 고정</strong>한 채, 시각 검수·정제(<code>audit_and_curate_v2_labels.py</code>)를 거친 <strong>방향 1(원본 학습 씬 +182장 → 302장)</strong>과 <strong>방향 1+2(Wikimedia 공개 라이선스 정제 웹 이미지 +39장 → 341장)</strong>을 각각 40 epoch 재학습 비교했습니다.</p>

<table>
  <thead>
    <tr>
      <th>Heavy Fog 전처리</th>
      <th class="num">v1 기준 (120장)</th>
      <th class="num">방향 1 · <code>v2_orig</code> (302장)</th>
      <th class="num">Δ (vs v1)</th>
      <th class="num">방향 1+2 · <code>v2_orig+web</code> (341장)</th>
      <th class="num">Meat @50 (v1→orig→web)</th>
      <th class="num">Icebox @50 (v1→orig→web)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td class="nowrap"><code>identity</code> (무처리)</td><td class="num">28.65%</td><td class="num"><strong>38.48%</strong></td><td class="num"><span class="delta-pos">+9.83 pp</span></td><td class="num">29.10%</td><td class="num">43.0 → 42.7 → <strong>45.2</strong></td><td class="num">14.3 → <strong>34.3</strong> → 13.0</td></tr>
    <tr><td class="nowrap"><code>CLAHE</code></td><td class="num">37.54%</td><td class="num"><strong>47.34%</strong></td><td class="num"><span class="delta-pos">+9.80 pp</span></td><td class="num">43.94%</td><td class="num">39.4 → 44.6 → <strong>47.5</strong></td><td class="num">35.7 → <strong>50.1</strong> → 40.4</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>DCP</code> (Guided)</strong></td><td class="num">48.15%</td><td class="num"><span class="delta-pos">50.29% (1위)</span></td><td class="num"><span class="delta-pos">+2.14 pp</span></td><td class="num">49.91%</td><td class="num">43.2 → 44.5 → <strong>45.1</strong></td><td class="num">53.1 → <span class="delta-pos">56.1</span> → 54.7</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>Learned</code></strong></td><td class="num">48.30%</td><td class="num"><strong>49.29%</strong></td><td class="num"><span class="delta-pos">+0.99 pp</span></td><td class="num">48.35%</td><td class="num">44.8 → 45.5 → <span class="delta-pos">50.3</span></td><td class="num">51.8 → <strong>53.1</strong> → 46.4</td></tr>
  </tbody>
</table>

<div class="callout green">
  <strong>라벨링 투트랙 핵심 발견:</strong>
  (1) <strong>원본 도메인 확장(<code>v2_orig</code>)</strong>은 4조건 모두 일제히 상승시키며 <strong><code>DCP 50.29%</code> (Track B 최초 50% 돌파, <code>Icebox 56.12%</code>)</strong> 및 무처리 안개 <code>+9.83 pp</code>를 달성했고, 맑은 대조군 전처리 하락폭도 대폭 완화했습니다(<code>Clear Learned 61.49%</code>).
  (2) <strong>웹 이미지 추가(<code>v2_orig+web</code>)</strong>는 질감 다양성이 핵심인 <strong><code>meat</code>를 전 조건 추가 상승(<code>Learned Meat 50.26%</code>, 역대 1위)</strong>시켰으나, 형태·크기가 다른 <code>icebox</code>는 소폭 하락했습니다. → <strong>원본 확장을 기본으로, 웹 데이터는 <code>meat</code>에 선별 적용</strong>하는 전략이 최적입니다.
</div>

<div class="fig-box mid">
  <img src="{figs['twotrack']}" alt="라벨링 투트랙 40-epoch 정량 비교" />
  <div class="fig-cap"><strong>그림 7 (라벨링 투트랙 40-epoch 정량 비교).</strong> 좌: Heavy Fog 4조건 <code>mAP@50</code> — <code>v2_orig</code>(파랑)가 전 조건 최고. 우: 클래스별 <code>AP@50</code> — 웹 보강(초록)은 <code>meat</code>에서 강점을, 원본 확장(파랑)은 <code>icebox</code>와 전반적 강건성에서 압도적 우위를 보입니다.</div>
</div>

<!-- ==================== PAGE 9: Failure Modes, Synthesis & Deployment ==================== -->
<div class="page-break"></div>

<h2 class="top">9. 실패 사례 분석, Track A · B 통합 대조 및 실전 배포 권고안</h2>

<div class="fig-box fail">
  <img src="{figs['fig4']}" alt="실패 사례 4종" />
  <div class="fig-cap"><strong>그림 8 (대표 실패 사례 4종).</strong> (A) 맑은 입력에 DCP 적용 시 금속 문 과암부화, (B) 맑은 입력에 Learned 적용 시 색감 왜곡, (C) DCP Guided Filter 생략 시 선반 경계 Halo(<code>scene_01</code>), (D) COCO 제로샷 모델의 고기·아이스박스 미검출 한계(→ Track B 커스텀 파인튜닝으로 해결).</div>
</div>

<h3>9.1 Track A · Track B 통합 대조 요약</h3>
<table>
  <thead>
    <tr><th>비교 항목</th><th>Track A: COCO 제로샷 + 추적 (<code>scene_10</code>)</th><th>Track B: 자체 라벨링 (<code>scene_03, 06</code>)</th><th>통합 시사점</th></tr>
  </thead>
  <tbody>
    <tr><td class="nowrap"><strong>대상 객체 / 도메인</strong></td><td><code>person, chair, laptop</code> (미학습 도메인)</td><td><code>meat, icebox</code> (동일 선반 도메인)</td><td>안전 인지 + 물류 재고 인지 통합 검증</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong>안개 최고 전처리</strong></td><td><strong>DCP</strong> (22.88%, <strong>+8.07 pp</strong>)</td><td><strong>Learned</strong> (48.30%, <strong>+19.65 pp</strong>) ≈ DCP</td><td>낯선 구역엔 DCP, 타깃 구역엔 Learned 유리</td></tr>
    <tr><td class="nowrap"><strong>PSNR vs mAP</strong></td><td>DCP PSNR 최하(12.93 dB) → <strong>mAP 1위</strong></td><td>Learned PSNR(21.35 dB)·mAP 동시 1위</td><td>화질 지표만으로 검출 성능 예단 불가</td></tr>
    <tr class="row-warn"><td class="nowrap"><strong>맑은 환경 역효과</strong></td><td>CLAHE <strong>-1.97 pp</strong> (저조도 보정 혼재)</td><td>균일 조명 3종 모두 <strong>-3.84 ~ -8.16 pp</strong></td><td>상시 적용 금지 → <strong>조건부 게이팅 필수</strong></td></tr>
  </tbody>
</table>

<h3>9.2 실전 냉동창고 로봇 적용 권고안 및 재현 명령</h3>
<div class="two-col">
  <div class="panel tinted">
    <h4>실전 파이프라인 설계 제언</h4>
    <ul>
      <li><strong>적응형 안개 게이팅:</strong> 프레임별 Dark Channel 평균값과 국소 대비를 먼저 계산해 맑을 때는 <code>identity</code>(150–200 FPS)로 직결하고, 중·짙은 안개 구간에서만 전처리를 활성화해야 합니다.</li>
      <li><strong>하이브리드 및 비쌍(Unpaired) 배포:</strong> 미학습 구역은 <code>DCP + Guided Filter</code>를, 맑은 원본(<code>no_fog</code>)이 없는 실전·학생 배포 환경에서는 공개 <code>RESIDE</code> 쌍(<code>train_learned_kaggle_reside.yaml</code>)으로 학습한 <code>Learned</code> 가중치를 적용하는 것이 정석입니다.</li>
    </ul>
  </div>
  <div class="panel tinted">
    <h4>1줄 재현 명령 및 저장소 산출물</h4>
    <p style="margin-bottom:5px;"><strong>Track A:</strong><br/><code>.venv/bin/python scripts/run_benchmark.py --stride 4</code></p>
    <p style="margin-bottom:5px;"><strong>Track B:</strong><br/><code>.venv/bin/python scripts/run_custom_warehouse_benchmark.py --epochs 40</code></p>
    <p style="margin:0;"><strong>산출물:</strong> <code>fogdet/</code> · <code>configs/scene_split.yaml</code> · <code>docs/final_report_ko.md</code> · <code>docs/final_report_en.md</code> · <code>docs/slides/fogdet_slides.pdf</code> · 단위 테스트 <strong>11/11 PASSED</strong></p>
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
<style>{BASE_CSS}</style>
</head>
<body class="en">

<!-- ==================== PAGE 1: Background, Objectives & Executive Summary ==================== -->
<div class="header">
  <div class="eyebrow">Robot Vision &amp; AI Perception · Unified Experimental Report (English Edition)</div>
  <h1>Defog-Based Object Detection &amp; Multi-Object Tracking Pipeline</h1>
  <p class="sub">Integrated Quantitative Evaluation of Zero-Shot COCO + MOT (Track A) and Custom-Labeled Cold-Storage Logistics (Track B) Under Shared Dehazing</p>
  <div class="meta-bar">
    <span><strong>Dataset:</strong> Cold-Storage Fog RGB-D (9 scenes / 8,194 pairs; S01–S07 student scenarios)</span>
    <span><strong>Split:</strong> Scene-Disjoint (0% Leakage)</span>
    <span><strong>Detector:</strong> YOLOv8n (conf=0.25)</span>
    <span><strong>Stack:</strong> Python 3.11 · PyTorch 2.6 · RTX 4060</span>
  </div>
</div>

<h2>1. Project Background, Problem Statement &amp; Core Objectives</h2>

<p>In cold-storage warehouses, condensation around loading doors creates persistent dense fog. Physically, atmospheric scattering <strong>washes out local image contrast and dissolves object boundaries into uniform white airlight</strong>, causing cascading failures across robotic perception: missed detections (high FN) surge, fluctuating confidence scores fracture multi-object tracking (MOT) trajectories, and white logistics objects (such as styrofoam iceboxes) nearly vanish. Moreover, off-the-shelf COCO-pretrained detectors lack cold-storage classes altogether, yielding <code>0%</code> zero-shot recall on warehouse inventory.</p>

<div class="three-col">
  <div class="panel tinted">
    <h4>Objective 1 · Modular Pipeline</h4>
    <p style="margin:0;">Rather than inventing a new neural architecture, build a standardized <code>Defog → Detection → Tracking → Eval</code> testbed allowing drop-in comparison of four dehazing blocks.</p>
  </div>
  <div class="panel tinted">
    <h4>Objective 2 · Two-Track Verification</h4>
    <p style="margin:0;">Holding detector weights and thresholds (<code>conf=0.25</code>) strictly fixed, quantify real <code>mAP</code> and <code>HOTA</code> gains across both <strong>Track A (COCO + MOT)</strong> and <strong>Track B (Custom Logistics)</strong>.</p>
  </div>
  <div class="panel tinted">
    <h4>Objective 3 · Deployment Criteria</h4>
    <p style="margin:0;">Measure the gap between pixel restoration (<code>PSNR/SSIM</code>) and detection (<code>mAP</code>), clear-input degradation, and latency (<code>FPS</code>) to design a practical <strong>Adaptive Gating</strong> architecture.</p>
  </div>
</div>

<h3>Core Research Questions</h3>
<ul>
  <li><strong>RQ1 (Detection Gain):</strong> To what extent does front-end dehazing improve recall (<code>mAP@50</code>) and bounding-box localization precision (<code>mAP@50-95</code>)?</li>
  <li><strong>RQ2 (Tracking &amp; Domain Shift):</strong> Does pairing dehazing with <code>ByteTrack</code> two-stage matching boost <code>MOTA</code>/<code>HOTA</code>, and how do physics-based vs. learned dehazers behave across domains?</li>
  <li><strong>RQ3 (Quality, Speed &amp; Side Effects):</strong> Does higher <code>PSNR/SSIM</code> predict higher <code>mAP</code>, and what are the real-time latency (<code>FPS</code>) and clear-weather penalties?</li>
</ul>

<h2>Executive Summary</h2>

<div class="kpi-grid">
  <div class="kpi green">
    <div class="k-label">Track B (Meat + Icebox) Best</div>
    <div class="k-val">48.30%</div>
    <div class="k-sub">Learned <strong>+19.65 pp</strong> · DCP <strong>+19.50 pp</strong></div>
  </div>
  <div class="kpi">
    <div class="k-label">White Icebox Recovery</div>
    <div class="k-val">+38.81 pp</div>
    <div class="k-sub">14.29% → 53.10% (DCP) · 51.80% (Learned)</div>
  </div>
  <div class="kpi slate">
    <div class="k-label">Track A Peak Det / MOT</div>
    <div class="k-val">+8.07 pp / 55.3%</div>
    <div class="k-sub">DCP mAP@50 22.88% · ByteTrack HOTA</div>
  </div>
  <div class="kpi amber">
    <div class="k-label">Clear-Input Degradation</div>
    <div class="k-val">-3.84 to -8.16 pp</div>
    <div class="k-sub">All 3 drop in Track B → Gating required</div>
  </div>
</div>

<div class="callout">
  <strong>Unified Conclusion:</strong> Under heavy fog, <strong>all three dehazers (CLAHE, DCP, Learned ResidualDehazeNet) substantially improved detection over raw baselines</strong>. Physics-based <strong>DCP (+8.07 pp, HOTA 55.30%)</strong> led on the unseen warehouse-entry domain (Track A), whereas in-domain <strong>Learned (+19.65 pp, PSNR 21.35 dB, 16.7 FPS)</strong> and <strong>DCP (+19.50 pp)</strong> dramatically recovered warehouse inventory on held-out test scenes (Track B). Consistent drops on uniformly lit clear frames confirm that <strong>fog-aware adaptive gating</strong> is essential for real-world deployment.
</div>

<!-- ==================== PAGE 2: Architecture & Dataset Inspection ==================== -->
<div class="page-break"></div>

<h2 class="top">2. Two-Track Pipeline Architecture &amp; Stage 1-2 Dataset Inspection</h2>

<p>All four dehazing blocks share an identical interface contract (<code>BGR uint8 (H, W, 3)</code>). Downstream evaluation branches into two complementary tracks to evaluate general human safety detection alongside domain-specific warehouse logistics recognition.</p>

<div class="arch-strip">
  <div class="arch-node">
    <div class="an-t">Input (RGB-D)</div>
    1280×720 · ~30 fps<br/>Heavy Fog RGB + Depth<br/><code>frames.csv</code> 1:1 synced
  </div>
  <div class="arch-arr">→</div>
  <div class="arch-node accent">
    <div class="an-t">Shared Stage 1 · Defog (4)</div>
    1. <code>identity</code> (Raw baseline)<br/>
    2. <code>clahe</code> (LAB contrast)<br/>
    3. <code>dcp</code> (Guided Filter)<br/>
    4. <code>learned</code> (ResDehazeNet)
  </div>
  <div class="arch-arr">→</div>
  <div class="arch-node">
    <div class="an-t">Two-Track Detection &amp; MOT</div>
    <strong>Track A (COCO + MOT):</strong> <code>scene_10</code> · <code>person/chair/laptop</code> · <code>SORT/ByteTrack</code><br/>
    <strong>Track B (Custom):</strong> <code>scene_03, 06</code> · fine-tuned <code>meat/icebox</code>
  </div>
</div>

<h3>2.1 Quantitative Dataset Inspection &amp; Scene-Disjoint Split (<code>configs/scene_split.yaml</code>)</h3>
<p>Full inspection of all 9 scene folders (8,194 RGB-D pairs; corresponding to the 7 core student-release scenarios <code>S01</code>–<code>S07</code>) verified exact 1:1 RGB–Depth timestamp alignment (<code>≤ 0.011 ms</code>). Specular metallic racks and textureless walls left <code>41%–53%</code> of stereo depth pixels invalid (<code>0</code>). To eliminate adjacent-frame leakage, <strong>Train and Test sets were partitioned strictly at the scene level</strong>.</p>

<table>
  <thead>
    <tr>
      <th>Folder</th><th>Student ID</th><th>Scenario Description</th><th class="num">Frames</th><th class="num">Max Δt</th><th class="num">Valid Depth</th><th>Split &amp; Experimental Role</th>
    </tr>
  </thead>
  <tbody>
    <tr><td class="nowrap"><code>scene_01</code></td><td class="nowrap"><code>S01</code></td><td>Multi-meat · Static camera</td><td class="num">1,054</td><td class="num">0.002 ms</td><td class="num">47.87%</td><td><strong>Train</strong> (Defog {train['train_pairs']} pairs · Track B 25 imgs)</td></tr>
    <tr><td class="nowrap"><code>scene_02</code></td><td class="nowrap"><code>S02</code></td><td>Single-meat · Static camera</td><td class="num">1,069</td><td class="num">0.003 ms</td><td class="num">56.45%</td><td><strong>Train</strong> (Defog · Track B 25 imgs)</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>scene_03</code></strong></td><td class="nowrap"><strong><code>S03</code></strong></td><td><strong>Single-meat · Moving camera</strong></td><td class="num"><strong>934</strong></td><td class="num">0.002 ms</td><td class="num">58.44%</td><td><strong>Track B Held-Out Test</strong> (moving meat, 40f)</td></tr>
    <tr><td class="nowrap"><code>scene_04</code></td><td class="nowrap"><code>S04</code></td><td>Multi-meat · Moving camera</td><td class="num">1,062</td><td class="num">0.002 ms</td><td class="num">48.55%</td><td><strong>Train</strong> (Defog · Track B 40 imgs)</td></tr>
    <tr><td class="nowrap"><code>scene_05</code></td><td class="nowrap"><code>S05</code></td><td>Styrofoam icebox · Static</td><td class="num">1,057</td><td class="num">0.002 ms</td><td class="num">47.30%</td><td><strong>Train</strong> (Defog · Track B 30 imgs)</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>scene_06</code></strong></td><td class="nowrap"><strong><code>S06</code></strong></td><td><strong>Styrofoam icebox · Moving</strong></td><td class="num"><strong>992</strong></td><td class="num">0.002 ms</td><td class="num">49.22%</td><td><strong>Track B Held-Out Test</strong> (moving icebox, 40f)</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>scene_10</code></strong></td><td class="nowrap"><strong><code>S07</code></strong></td><td><strong>Warehouse entry (30s full)</strong></td><td class="num"><strong>860</strong></td><td class="num">0.011 ms</td><td class="num">55.05%</td><td><strong>Track A Primary Test</strong> (COCO + MOT + Depth)</td></tr>
    <tr><td class="nowrap"><code>scene_07</code></td><td class="nowrap"><em>Omitted</em></td><td>Warehouse entry (20s clip)</td><td class="num">648</td><td class="num">0.002 ms</td><td class="num">50.59%</td><td>Inspected only (no clear reference video)</td></tr>
    <tr><td class="nowrap"><code>scene_08</code></td><td class="nowrap"><em>Omitted</em></td><td>Warehouse entry (20s clip)</td><td class="num">518</td><td class="num">0.002 ms</td><td class="num">53.28%</td><td>Inspected only (no clear reference video)</td></tr>
  </tbody>
</table>

<div class="two-col">
  <div class="panel">
    <h4>Controlled Experimental Variables</h4>
    <ul>
      <li><strong>Fixed Detector:</strong> <code>YOLOv8n</code> (<code>imgsz=640</code>, <code>conf=0.25</code>) held identical; only the front-end defog module varies.</li>
      <li><strong>Repeatability:</strong> All runs repeated across 3 seeds (<code>42, 43, 44</code>) reporting mean ± std.</li>
      <li><strong>Learned Dehazer:</strong> <code>ResidualDehazeNet</code> trained solely on Train scenes ({train['train_pairs']} pairs, 20 epochs, Val PSNR {train['best_val_psnr']:.2f} dB).</li>
    </ul>
  </div>
  <div class="panel">
    <h4>Annotation &amp; Reference Policy</h4>
    <ul>
      <li>Source dataset contains no ground-truth boxes (<code>labels_available: false</code>).</li>
      <li><strong>Track A:</strong> Reference GT built on clean frames via teacher <code>yolov8m</code> (<code>conf=0.40</code>) + <code>ByteTrack</code> filtering.</li>
      <li><strong>Track B:</strong> 220-frame scene-disjoint subset (<code>labeling_manifest.csv</code>) curated via our local web reviewer (<code>label_reviewer.py</code>).</li>
    </ul>
  </div>
</div>

<!-- ==================== PAGE 3: Track A Detection ==================== -->
<div class="page-break"></div>

<h2 class="top">3. Track A Results — Pretrained COCO Detection (<code>scene_10</code> / <code>S07</code>)</h2>

<p>On the held-out warehouse entry test sequence <code>scene_10</code> (215 uniformly sampled frames, <code>stride=4</code>), we evaluated off-the-shelf <code>yolov8n.pt</code> on <code>[person, chair, laptop]</code> across all four dehazing conditions. Because <code>ResidualDehazeNet</code> was trained strictly on warehouse shelving scenes (<code>scene_01, 02, 04, 05</code>), <code>scene_10</code> serves as an <strong>unseen out-of-domain evaluation</strong>.</p>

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

<p class="table-note">
  <strong>* Table Notes:</strong> (1) Fixed-weight inference on identical inputs is deterministic, yielding <code>± 0.00</code> mAP std; 3-seed repeats verify execution stability and FPS variance. (2) On the dimly lit <code>scene_10</code> Clear control, contrast stretching by <code>Learned</code>/<code>DCP</code> acted partially as low-light enhancement (while <code>CLAHE</code> still dropped <code>-1.97 pp</code>); under uniform lighting in Track B, all three dehazers degraded Clear mAP consistently.
</p>

<div class="callout">
  <strong>Core Track A Finding — Perceptual Quality (PSNR/SSIM) ≠ Detection (mAP):</strong> <code>Learned</code> ranked #1 in image fidelity (<code>PSNR 21.59 dB / SSIM 0.7840</code>) yet gained only <code>+2.76 pp</code> in detection. Conversely, <strong><code>DCP (Guided Filter)</code> ranked last in PSNR (<code>12.93 dB</code>) due to dark over-correction on metallic doors, yet delivered the highest heavy-fog accuracy at <code>mAP@50 22.88% (+8.07 pp)</code> and <code>mAP@50-95 18.19% (+8.42 pp)</code></strong>—confirming <em>From Fog to Failure</em> (arXiv:2502.02027).
</div>

<div class="fig-box tall">
  <img src="{figs['fig2']}" alt="Same-frame detection comparison" />
  <div class="fig-cap"><strong>Figure 1 (Track A Same-Frame Detection Recovery).</strong> Under identical detector settings (<code>yolov8n.pt</code>, <code>conf=0.25</code>) on heavy-fog <code>scene_10</code>, raw <code>IDENTITY</code> completely misses the worker (<code>dets=0</code>), whereas <code>CLAHE (0.60)</code>, <code>LEARNED (0.42)</code>, and <strong><code>DCP (0.85)</code></strong> all recover the detection.</div>
</div>

<!-- ==================== PAGE 4: Fog Sweep, Tracking & Depth ==================== -->
<div class="page-break"></div>

<h2 class="top">4. Fog-Density Sensitivity &amp; Extensions (Multi-Object Tracking · Depth)</h2>

<h3>4.1 Localization Sensitivity Across Fog Density Levels (Clear → Heavy)</h3>
<p>Evaluated across 80 multi-density quad-view frames of <code>scene_10</code>, raw <code>identity</code> localization precision (<code>mAP@50-95</code>) degraded steadily from <strong><code>31.2% → 30.2% → 25.3% → 23.1% (-8.1 pp)</code></strong> as fog intensified. Under Heavy Fog, <code>DCP (30.9%)</code>, <code>Learned (28.4%)</code>, and <code>CLAHE (27.9%)</code> preserved <code>+4.8</code> to <code>+7.8 pp</code> of boundary accuracy.</p>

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
  <div class="fig-cap"><strong>Figure 2 (Fog-Level mAP Progression).</strong> While baseline <code>mAP@50-95</code> (gray) collapses sharply from Clear to Heavy fog, all three dehazing methods maintain higher localization stability in dense fog.</div>
</div>

<h3>4.2 Multi-Object Tracking (<code>SORT</code> vs. <code>ByteTrack</code>) &amp; Depth-Stratified Recall</h3>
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
  <div class="panel">
    <h4>Tracking Analysis (<code>person</code>, GT=44)</h4>
    <ul>
      <li><strong>ByteTrack Two-Stage Gain:</strong> On raw fog (<code>identity</code>), switching <code>SORT → ByteTrack</code> cut <code>FN</code> from <code>26 → 18</code>, boosting <strong>MOTA +11.37 pp</strong> and <strong>IDF1 +13.08 pp</strong>.</li>
      <li><strong>Best Combination:</strong> <strong>DCP + ByteTrack</strong> reached peak <strong>HOTA 55.30%</strong> (<code>+15.79 pp</code> vs. baseline SORT).</li>
      <li><strong>Failure Condition:</strong> Under domain shift, <code>Learned + ByteTrack</code> admitted <strong>21 low-score FPs</strong>, dropping MOTA to <strong>9.09%</strong>.</li>
    </ul>
  </div>
  <div class="panel">
    <h4>Depth-Stratified Recall (Valid Depth 55.06%)</h4>
    <table style="margin:4px 0 6px 0; font-size:7.6pt;">
      <thead><tr><th>Condition</th><th class="num">Near (&lt; 2.5 m)</th><th class="num">Far (≥ 2.5 m)</th></tr></thead>
      <tbody>{tb['t4']}</tbody>
    </table>
    <p style="font-size:7.8pt; color:#475569; margin:0;">Computed strictly on valid depth pixels (<code>depth &gt; 0</code>). Near-range Recall@0.5 peaked with <strong>DCP at 52.08% (+10.41 pp)</strong>; far-range had N=0 valid GT samples due to stereo dropouts.</p>
  </div>
</div>

<!-- ==================== PAGE 5: Track B Custom Labeling ==================== -->
<div class="page-break"></div>

<h2 class="top">5. Track B Results — Custom-Labeled Warehouse Detection (<code>meat</code> &amp; <code>icebox</code>)</h2>

<p>Because vacuum-packed <code>meat</code> and white styrofoam <code>icebox</code> objects do not exist in COCO's 80 classes, pretrained <code>yolov8n.pt</code> produces <code>0%</code> recall on <code>scene_01</code>–<code>06</code>. To resolve this, we built a strictly scene-disjoint 220-frame labeled dataset (<code>docs/labeling_manifest.csv</code>), fine-tuned <code>yolov8n</code> once for 40 epochs solely on <strong>Train scenes (<code>scene_01, 02, 04, 05</code>, 120 images)</strong>, and evaluated frozen weights (<code>conf=0.25</code>) on unseen <strong>held-out Test scenes (<code>scene_03</code> moving meat 40f + <code>scene_06</code> moving icebox 40f)</strong> across 4 conditions × 3 seeds.</p>

<table>
  <thead>
    <tr>
      <th>Dehazing Condition</th><th>Input Regime</th><th class="num">Meat+Icebox @50</th><th class="num">ΔmAP@50</th>
      <th class="num">mAP@50-95</th><th class="num">Meat @50</th><th class="num">Icebox @50</th>
      <th class="num">PSNR</th><th class="num">SSIM</th><th class="num">FPS</th>
    </tr>
  </thead>
  <tbody>{tb['tb']}</tbody>
</table>

<p class="table-note">
  <strong>* Note:</strong> Macro-averaging across all 3 classes including <code>person</code> preserves the exact same ranking and <code>+68.6%</code> relative gain: <code>identity 19.10% → CLAHE 25.03% → DCP 32.10% → Learned 32.20%</code>.
</p>

<div class="callout green">
  <strong>Three Key Track B Findings:</strong>
  (1) <strong>Dramatic White Icebox Recovery</strong> — White styrofoam boxes blended into white airlight, collapsing from <code>73.06% → 14.29%</code>, but <strong>DCP (+38.81 pp) and Learned (+37.51 pp)</strong> restored missed boxes cleanly.
  (2) <strong>In-Domain Advantage of <code>Learned</code></strong> — Within the matched shelving domain, <code>ResidualDehazeNet</code> simultaneously achieved <strong>#1 mAP@50 (48.30%), #1 PSNR (21.35 dB), and 2× faster throughput than DCP (16.7 vs. 8.7 FPS)</strong>.
  (3) <strong>Confirmed Clear-Input Penalty</strong> — On uniformly lit clear control frames, all three dehazers degraded accuracy by <strong><code>-3.84 to -8.16 pp</code></strong>.
</div>

<div class="fig-box mid">
  <img src="{figs['wh_4cond']}" alt="Track B 4-condition comparison" />
  <div class="fig-cap"><strong>Figure 3 (Track B Held-Out 4-Condition Detection Comparison).</strong> Top (<code>scene_03</code> moving meat): distant meat packages missed by <code>IDENTITY</code>/<code>CLAHE</code> are recovered by <strong>DCP &amp; LEARNED</strong> (<code>dets=3</code>). Bottom (<code>scene_06</code> moving icebox): the white right-hand cooler missed by <code>IDENTITY</code> is cleanly recovered (<code>LEARNED conf=0.91</code>).</div>
</div>

<!-- ==================== PAGE 6: Restoration Halo & Fog-Level Meat Loss ==================== -->
<div class="page-break"></div>

<h2 class="top">6. Restoration Fidelity (Guided Filter Halo) &amp; Fog-Induced Recall Collapse</h2>

<p>Because physics-based <code>DCP</code> estimates transmission via patch-wise (<code>15×15</code>) minimum filtering, omitting edge-preserving refinement (Guided Filter) creates blocky bright halos along high-contrast boundaries, degrading localization accuracy (<code>mAP@50-95</code>). Figure 4 compares restoration fidelity across all methods alongside the Guided Filter ablation.</p>

<div class="fig-box mid">
  <img src="{figs['fig1']}" alt="Restoration and Guided Filter halo comparison" />
  <div class="fig-cap"><strong>Figure 4 (Restoration Fidelity &amp; Guided Filter Halo Comparison).</strong> Same-frame restoration on <code>scene_10</code>. <strong>Learned</strong> yields the most visually faithful restoration (<code>PSNR 21.61 dB / SSIM 0.853</code>); omitting the Guided Filter in <strong>DCP</strong> (top-right) induces severe blocky halos that are cleanly removed once Guided Filtering is enabled (bottom-left).</div>
</div>

<p>Figure 5 demonstrates that even a domain-fine-tuned detector suffers severe recall collapse when heavy fog is left untreated. While all 13 vacuum-packed meat items are detected in <code>Clear</code> and <code>Light Fog</code>, thick scattering in <code>Heavy Fog</code> eliminates 8 lower-shelf detections, leaving only 5.</p>

<div class="fig-box mid">
  <img src="{figs['meat_s01']}" alt="Progressive loss of meat detections across fog levels" />
  <div class="fig-cap"><strong>Figure 5 (Progressive Meat Recall Loss Across Fog Levels, <code>scene_01</code>).</strong> Detected meat packages drop steadily from <code>Clear (13/13)</code> → <code>Light (13/13)</code> → <code>Medium (12/13)</code> → <strong><code>Heavy (5/13)</code></strong> as scattering masks lower-shelf boundaries.</div>
</div>

<!-- ==================== PAGE 7: DCP + CLAHE Combination & Video Verification ==================== -->
<div class="page-break"></div>

<h2 class="top">7. Extended Study (Feedback Follow-Up) — <code>DCP + CLAHE</code> Combination &amp; Order Ablation</h2>

<p>To address <code>DCP</code>'s severe over-darkening on metallic doors and shelving, we cascaded <code>DCP</code> and <code>CLAHE</code> (<code>clip=1.8</code>) in both directions (<strong><code>DCP → CLAHE</code> vs. <code>CLAHE → DCP</code></strong>) across Track A and Track B, and produced two 2×2 H.264 side-by-side comparison videos (<code>docs/videos/</code>).</p>

<table>
  <thead>
    <tr>
      <th>Defog Condition</th><th class="num">Track A @50 / 50-95</th><th class="num">Person @50</th>
      <th class="num">ByteTrack HOTA</th><th class="num">Track B @50</th><th class="num">Icebox @50</th>
      <th class="num">Mean Luma (L)</th><th class="num">Track B PSNR</th><th class="num">FPS</th>
    </tr>
  </thead>
  <tbody>
    <tr><td class="nowrap"><code>identity</code> (Baseline)</td><td class="num">14.81% / 9.77%</td><td class="num">44.43%</td><td class="num">48.94%</td><td class="num">28.81%</td><td class="num">14.56%</td><td class="num">143.1</td><td class="num">15.18 dB</td><td class="num">203.5</td></tr>
    <tr><td class="nowrap"><code>CLAHE</code> Only</td><td class="num">16.98% / 12.62%</td><td class="num">50.93%</td><td class="num">50.87%</td><td class="num">38.22%</td><td class="num">36.11%</td><td class="num">138.8</td><td class="num">16.25 dB</td><td class="num">56.8</td></tr>
    <tr><td class="nowrap"><code>DCP</code> Only</td><td class="num">22.88% / 18.19%</td><td class="num">53.80%</td><td class="num">55.30%</td><td class="num"><strong>49.73%</strong></td><td class="num">53.19%</td><td class="num"><span class="delta-neg">46.4</span></td><td class="num">12.27 dB</td><td class="num">8.7</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>DCP → CLAHE</code></strong></td><td class="num">19.04% / 15.05%</td><td class="num">42.27%</td><td class="num">50.67%</td><td class="num">45.05%</td><td class="num"><span class="delta-pos">54.39% (#1)</span></td><td class="num"><strong>71.8 (+55%)</strong></td><td class="num"><strong>15.63 dB</strong></td><td class="num">9.7</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>CLAHE → DCP</code></strong></td><td class="num"><span class="delta-pos">23.10% / 19.25%</span></td><td class="num"><span class="delta-pos">54.46% (#1)</span></td><td class="num"><span class="delta-pos">57.70% (#1)</span></td><td class="num">45.10%</td><td class="num">54.33%</td><td class="num">54.5</td><td class="num">13.16 dB</td><td class="num">9.9</td></tr>
    <tr><td class="nowrap"><code>Learned</code> (ResDehaze)</td><td class="num">17.57% / 11.32%</td><td class="num">52.70%</td><td class="num">44.60%</td><td class="num">49.13%</td><td class="num">52.33%</td><td class="num">102.8</td><td class="num"><strong>21.29 dB</strong></td><td class="num">16.7</td></tr>
  </tbody>
</table>

<div class="callout green">
  <strong>Key Combination Findings:</strong>
  (1) <strong><code>DCP → CLAHE</code></strong> eliminates <code>DCP</code>'s dark over-correction, lifting mean luminance by <strong><code>+55% (46.4 → 71.8)</code></strong> and PSNR by <strong><code>+3.36 dB</code></strong> while achieving the <strong>highest white-icebox AP across all methods (<code>54.39%, +39.83 pp</code>)</strong>.
  (2) <strong><code>CLAHE → DCP</code></strong> lets the final Guided Filter suppress high-frequency noise, setting <strong>new all-time Track A records in detection (<code>23.10% / 19.25%</code>), ByteTrack HOTA (<code>57.70%</code>, <code>FP=4</code>), and Near-Range Depth Recall (<code>54.17%</code>)</strong>.
  (3) Double contrast stretching increases clear-frame drops (<code>-10.2 to -10.6 pp</code>), further confirming the need for adaptive gating.
</div>

<div class="fig-box tall">
  <img src="{figs['combo']}" alt="DCP+CLAHE serial combination visual comparison" />
  <div class="fig-cap"><strong>Figure 6 (DCP+CLAHE Combination &amp; Order Comparison).</strong> Severe darkening in Column 3 (<code>DCP Only</code>, <code>Luma 45–57</code>) is cleanly brightened in Column 4 (<strong><code>DCP → CLAHE</code></strong>, <code>Luma 70–82</code>) while preserving recovered detections. Playable 4-way videos are provided in <code>docs/videos/demo_videos_player.html</code>.</div>
</div>

<!-- ==================== PAGE 8: Two-Track Labeling Expansion ==================== -->
<div class="page-break"></div>

<h2 class="top">8. Extended Study 2 — Two-Track Labeling Expansion (In-Domain vs. Web)</h2>

<p>To evaluate dataset-scaling strategies for Track B while holding the 100-frame Test set (<code>scene_03</code>, <code>scene_06</code>) strictly fixed, we trained two 40-epoch <code>YOLOv8n</code> models using visually audited labels (<code>audit_and_curate_v2_labels.py</code>): <strong>Direction 1 (<code>v2_orig</code>, +182 warehouse train frames → 302)</strong> and <strong>Direction 1+2 (<code>v2_orig+web</code>, +39 curated open-license Wikimedia images → 341)</strong>.</p>

<table>
  <thead>
    <tr>
      <th>Heavy Fog Defog</th>
      <th class="num">v1 Baseline (120)</th>
      <th class="num">Dir 1 · <code>v2_orig</code> (302)</th>
      <th class="num">Δ (vs v1)</th>
      <th class="num">Dir 1+2 · <code>v2_orig+web</code> (341)</th>
      <th class="num">Meat @50 (v1→orig→web)</th>
      <th class="num">Icebox @50 (v1→orig→web)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td class="nowrap"><code>identity</code> (Raw)</td><td class="num">28.65%</td><td class="num"><strong>38.48%</strong></td><td class="num"><span class="delta-pos">+9.83 pp</span></td><td class="num">29.10%</td><td class="num">43.0 → 42.7 → <strong>45.2</strong></td><td class="num">14.3 → <strong>34.3</strong> → 13.0</td></tr>
    <tr><td class="nowrap"><code>CLAHE</code></td><td class="num">37.54%</td><td class="num"><strong>47.34%</strong></td><td class="num"><span class="delta-pos">+9.80 pp</span></td><td class="num">43.94%</td><td class="num">39.4 → 44.6 → <strong>47.5</strong></td><td class="num">35.7 → <strong>50.1</strong> → 40.4</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>DCP</code> (Guided)</strong></td><td class="num">48.15%</td><td class="num"><span class="delta-pos">50.29% (#1)</span></td><td class="num"><span class="delta-pos">+2.14 pp</span></td><td class="num">49.91%</td><td class="num">43.2 → 44.5 → <strong>45.1</strong></td><td class="num">53.1 → <span class="delta-pos">56.1</span> → 54.7</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong><code>Learned</code></strong></td><td class="num">48.30%</td><td class="num"><strong>49.29%</strong></td><td class="num"><span class="delta-pos">+0.99 pp</span></td><td class="num">48.35%</td><td class="num">44.8 → 45.5 → <span class="delta-pos">50.3</span></td><td class="num">51.8 → <strong>53.1</strong> → 46.4</td></tr>
  </tbody>
</table>

<div class="callout green">
  <strong>Two-Track Labeling Findings:</strong>
  (1) <strong>In-domain expansion (<code>v2_orig</code>)</strong> improves all four conditions, breaking the 50% barrier at <strong><code>DCP 50.29%</code> (<code>Icebox 56.12%</code>)</strong> and lifting raw-fog <code>identity</code> by <code>+9.83 pp</code> while eliminating clear-frame degradation (<code>Clear Learned 61.49%</code>).
  (2) <strong>Web augmentation (<code>v2_orig+web</code>)</strong> consistently boosts texture-rich <strong><code>meat</code> across all conditions (<code>Learned Meat 50.26%</code>, #1 overall)</strong>, whereas scale/shape shift lowers <code>icebox</code> AP—favoring <strong>in-domain expansion as the primary axis with class-selective web augmentation for <code>meat</code></strong>.
</div>

<div class="fig-box mid">
  <img src="{figs['twotrack']}" alt="Two-track labeling expansion comparison" />
  <div class="fig-cap"><strong>Figure 7 (Two-Track Labeling Expansion — 40-Epoch Comparison).</strong> Left: Heavy Fog <code>mAP@50</code> across 4 conditions (<code>v2_orig</code> leads every condition). Right: Per-class breakdown showing web augmentation boosts <code>meat</code> while in-domain expansion dominates <code>icebox</code> and overall robustness.</div>
</div>

<!-- ==================== PAGE 9: Failure Modes, Synthesis & Deployment ==================== -->
<div class="page-break"></div>

<h2 class="top">9. Failure Mode Analysis, Cross-Track Synthesis &amp; Deployment Guidelines</h2>

<div class="fig-box fail">
  <img src="{figs['fig4']}" alt="Four representative failure modes" />
  <div class="fig-cap"><strong>Figure 8 (Representative Failure Modes A–D).</strong> (A) Dark over-correction of DCP on clear frames, (B) Color shift under Learned on clear frames, (C) Blocky shelf halos when omitting Guided Filter (<code>scene_01</code>), (D) Closed-set COCO failure on meat/icebox (resolved via Track B fine-tuning).</div>
</div>

<h3>9.1 Side-by-Side Cross-Track Synthesis</h3>
<table>
  <thead>
    <tr><th>Dimension</th><th>Track A: COCO Zero-Shot + MOT (<code>scene_10</code>)</th><th>Track B: Custom Logistics (<code>scene_03, 06</code>)</th><th>Unified Takeaway</th></tr>
  </thead>
  <tbody>
    <tr><td class="nowrap"><strong>Targets &amp; Domain</strong></td><td><code>person, chair, laptop</code> (Out-of-domain)</td><td><code>meat, icebox</code> (In-domain racks)</td><td>Covers human safety + inventory perception</td></tr>
    <tr class="row-highlight"><td class="nowrap"><strong>Best in Heavy Fog</strong></td><td><strong>DCP</strong> (22.88%, <strong>+8.07 pp</strong>)</td><td><strong>Learned</strong> (48.30%, <strong>+19.65 pp</strong>) ≈ DCP</td><td>DCP generalizes best; Learned wins in-domain</td></tr>
    <tr><td class="nowrap"><strong>PSNR vs. mAP</strong></td><td>DCP lowest PSNR (12.93 dB) → <strong>#1 mAP</strong></td><td>Learned #1 in both PSNR (21.35 dB) &amp; mAP</td><td>Pixel fidelity does not guarantee detector mAP</td></tr>
    <tr class="row-warn"><td class="nowrap"><strong>Clear-Input Impact</strong></td><td>CLAHE <strong>-1.97 pp</strong> (low-light boost confounds)</td><td>All 3 drop <strong>-3.84 to -8.16 pp</strong></td><td>Never run unconditionally → <strong>Adaptive Gating</strong></td></tr>
  </tbody>
</table>

<h3>9.2 Practical Deployment Guidelines &amp; Reproducibility</h3>
<div class="two-col">
  <div class="panel tinted">
    <h4>Warehouse Robotics Deployment Design</h4>
    <ul>
      <li><strong>Fog-Aware Adaptive Gating:</strong> Estimate frame-level fog via Dark Channel mean and local contrast; bypass preprocessing (<code>identity</code>, 150–200 FPS) in clear weather and activate dehazing only under dense fog.</li>
      <li><strong>Hybrid &amp; Unpaired Deployment:</strong> Deploy <code>DCP + Guided Filter</code> in unseen zones; when paired clear warehouse videos are unavailable (e.g., fog-only student release), train <code>Learned</code> on public <code>RESIDE</code> pairs (<code>train_learned_kaggle_reside.yaml</code>).</li>
    </ul>
  </div>
  <div class="panel tinted">
    <h4>Reproducibility &amp; Repository Artifacts</h4>
    <p style="margin-bottom:5px;"><strong>Track A:</strong><br/><code>.venv/bin/python scripts/run_benchmark.py --stride 4</code></p>
    <p style="margin-bottom:5px;"><strong>Track B:</strong><br/><code>.venv/bin/python scripts/run_custom_warehouse_benchmark.py --epochs 40</code></p>
    <p style="margin:0;"><strong>Deliverables:</strong> <code>fogdet/</code> · <code>configs/scene_split.yaml</code> · <code>docs/final_report_ko.md</code> · <code>docs/final_report_en.md</code> · <code>docs/slides/fogdet_slides.pdf</code> · Unit tests <strong>11/11 PASSED</strong></p>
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
        "combo": img_data_uri(FIG_DIR / "fig_combo_dcp_clahe.png"),
        "twotrack": img_data_uri(FIG_DIR / "fig_labeling_twotrack_comparison.png"),
    }

    render_pdf(build_html_ko(res, train, figs), OUT_PDF_KO)
    shutil.copy2(OUT_PDF_KO, OUT_PDF_LEGACY)
    render_pdf(build_html_en(res, train, figs), OUT_PDF_EN)

    print(f"Generated KO PDF: {OUT_PDF_KO} ({OUT_PDF_KO.stat().st_size / 1024:.1f} KB)")
    print(f"Updated legacy KO PDF: {OUT_PDF_LEGACY}")
    print(f"Generated EN PDF: {OUT_PDF_EN} ({OUT_PDF_EN.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
