#!/usr/bin/env python3
"""Build a publication-quality Korean A4 PDF summary report from benchmark results and figures.

Usage:
    .venv/bin/python scripts/build_report_pdf.py
Output:
    docs/fogdet_final_report.pdf
"""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_JSON = ROOT / "runs" / "benchmark" / "benchmark_summary.json"
TRAIN_JSON = ROOT / "runs" / "train_learned_local" / "train_summary.json"
FIG_DIR = ROOT / "docs" / "figures"
OUT_HTML = ROOT / "docs" / "fogdet_final_report.html"
OUT_PDF = ROOT / "docs" / "fogdet_final_report.pdf"


def img_data_uri(path: Path, jpeg_quality: int = 90) -> str:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError(f"Failed to encode {path}")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_html(res: dict, train: dict) -> str:
    heavy = res["heavy"]
    clear = res["clear"]
    sweep = res["fog_sweep"]
    tracking = res["tracking"]
    depth = res["depth_analysis"]

    labels = {
        "identity": "identity (기준선)",
        "clahe": "CLAHE",
        "dcp": "DCP (Guided Filter)",
        "learned": "학습 기반 (ResidualDehazeNet)",
    }

    base_h50 = heavy["identity"]["mAP@50_mean"]
    base_h5095 = heavy["identity"]["mAP@50-95_mean"]
    base_c50 = clear["identity"]["mAP@50_mean"]
    base_c5095 = clear["identity"]["mAP@50-95_mean"]

    def delta_badge(val: float) -> str:
        if abs(val) < 1e-9:
            return '<span class="badge neutral">기준선</span>'
        if val > 0:
            return f'<span class="badge pos">+{val:.2f} pp</span>'
        return f'<span class="badge neg">{val:.2f} pp</span>'

    # Table 1 rows (heavy + clear)
    t1_rows = []
    for cond in ["identity", "clahe", "dcp", "learned"]:
        h = heavy[cond]
        d50 = h["mAP@50_mean"] - base_h50
        d5095 = h["mAP@50-95_mean"] - base_h5095
        dets = h["repeats"][0]["num_detections"]
        hl = ' class="row-highlight"' if cond == "dcp" else ""
        t1_rows.append(
            f"<tr{hl}>"
            f"<td><strong>{labels[cond]}</strong></td>"
            f"<td>안개 (heavy)</td>"
            f"<td class='num'>{h['mAP@50_mean']:.2f} ± {h['mAP@50_std']:.2f}</td>"
            f"<td class='num'>{delta_badge(d50)}</td>"
            f"<td class='num'>{h['mAP@50-95_mean']:.2f} ± {h['mAP@50-95_std']:.2f}</td>"
            f"<td class='num'>{delta_badge(d5095)}</td>"
            f"<td class='num'>{dets}</td>"
            f"<td class='num'>{h['psnr']:.2f}</td>"
            f"<td class='num'>{h['ssim']:.4f}</td>"
            f"<td class='num'>{h['defog_ms']:.1f} ms</td>"
            f"<td class='num'>{h['fps_mean']:.1f}</td>"
            f"</tr>"
        )
    for cond in ["identity", "clahe", "dcp", "learned"]:
        c = clear[cond]
        d50 = c["mAP@50_mean"] - base_c50
        d5095 = c["mAP@50-95_mean"] - base_c5095
        dets = c["repeats"][0]["num_detections"]
        hl = ' class="row-warn"' if cond == "clahe" else ""
        t1_rows.append(
            f"<tr{hl}>"
            f"<td>{labels[cond]}</td>"
            f"<td>맑음 (clear)</td>"
            f"<td class='num'>{c['mAP@50_mean']:.2f} ± {c['mAP@50_std']:.2f}</td>"
            f"<td class='num'>{delta_badge(d50)}</td>"
            f"<td class='num'>{c['mAP@50-95_mean']:.2f} ± {c['mAP@50-95_std']:.2f}</td>"
            f"<td class='num'>{delta_badge(d5095)}</td>"
            f"<td class='num'>{dets}</td>"
            f"<td class='num'>—</td>"
            f"<td class='num'>—</td>"
            f"<td class='num'>{c['defog_ms']:.1f} ms</td>"
            f"<td class='num'>{c['fps_mean']:.1f}</td>"
            f"</tr>"
        )

    # Table 2 rows (fog density sweep)
    t2_rows = []
    for cond in ["identity", "clahe", "dcp", "learned"]:
        cells = []
        for lv in ["clear", "light", "medium", "heavy"]:
            m50 = sweep[lv][cond]["mAP@50_mean"]
            m5095 = sweep[lv][cond]["mAP@50-95_mean"]
            cells.append(f"<td class='num'>{m50:.1f}% / {m5095:.1f}%</td>")
        hl = ' class="row-highlight"' if cond == "dcp" else ""
        t2_rows.append(f"<tr{hl}><td><strong>{labels[cond]}</strong></td>{''.join(cells)}</tr>")

    # Table 3 rows (tracking)
    t3_rows = []
    for r in tracking:
        cls = ""
        if r["condition"] == "dcp" and r["tracker"] == "bytetrack":
            cls = ' class="row-highlight"'
        elif r["condition"] == "learned" and r["tracker"] == "bytetrack":
            cls = ' class="row-warn"'
        t3_rows.append(
            f"<tr{cls}>"
            f"<td>{labels[r['condition']]}</td>"
            f"<td><strong>{r['tracker'].upper()}</strong></td>"
            f"<td class='num'>{r['MOTA']:.2f}%</td>"
            f"<td class='num'>{r['IDF1']:.2f}%</td>"
            f"<td class='num'><strong>{r['HOTA']:.2f}%</strong></td>"
            f"<td class='num'>{r['IDSW']}</td>"
            f"<td class='num'>{r['FP']}</td>"
            f"<td class='num'>{r['FN']}</td>"
            f"</tr>"
        )

    # Table 4 rows (depth)
    t4_rows = []
    for cond in ["identity", "clahe", "dcp", "learned"]:
        dc = depth[cond]
        hl = ' class="row-highlight"' if cond == "dcp" else ""
        t4_rows.append(
            f"<tr{hl}>"
            f"<td><strong>{labels[cond]}</strong></td>"
            f"<td class='num'>{dc['near_recall_pct']:.2f}% (N={dc['near_gt']})</td>"
            f"<td class='num'>N={dc['far_gt']} (유효 depth 부재)</td>"
            f"</tr>"
        )

    fig1 = img_data_uri(FIG_DIR / "fig1_defog_comparison.png")
    fig2 = img_data_uri(FIG_DIR / "fig2_detection_comparison.png")
    fig3 = img_data_uri(FIG_DIR / "fig3_fog_level_map.png")
    fig4 = img_data_uri(FIG_DIR / "fig4_failure_cases.png")

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<title>FogDet 최종 실험 결론 보고서</title>
<style>
  @page {{
    size: A4;
    margin: 10.5mm 11.5mm 11mm 11.5mm;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Noto Sans CJK KR", "NanumBarunGothic", "NanumSquare", sans-serif;
    color: #1e293b;
    font-size: 8.5pt;
    line-height: 1.44;
    margin: 0;
    padding: 0;
  }}
  .header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #ffffff;
    padding: 13px 18px;
    border-radius: 9px;
    margin-bottom: 10px;
  }}
  .header .eyebrow {{
    font-size: 7.4pt;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #93c5fd;
    font-weight: 700;
    margin-bottom: 3px;
  }}
  .header h1 {{
    font-size: 15pt;
    margin: 0 0 4px 0;
    font-weight: 800;
    line-height: 1.22;
  }}
  .header .sub {{
    font-size: 8.2pt;
    color: #cbd5e1;
    margin: 0;
  }}
  .meta-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 7px;
    padding-top: 6px;
    border-top: 1px solid rgba(255,255,255,0.18);
    font-size: 7.4pt;
    color: #e2e8f0;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-bottom: 9px;
  }}
  .kpi {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-top: 3px solid #2563eb;
    border-radius: 7px;
    padding: 7px 9px;
  }}
  .kpi.green {{ border-top-color: #059669; }}
  .kpi.amber {{ border-top-color: #d97706; }}
  .kpi.purple {{ border-top-color: #7c3aed; }}
  .kpi .k-label {{
    font-size: 7.2pt;
    color: #64748b;
    font-weight: 700;
    margin-bottom: 2px;
  }}
  .kpi .k-val {{
    font-size: 12pt;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.15;
  }}
  .kpi .k-sub {{
    font-size: 7pt;
    color: #475569;
    margin-top: 2px;
  }}
  h2 {{
    font-size: 10.6pt;
    color: #0f172a;
    border-left: 4px solid #2563eb;
    padding-left: 8px;
    margin: 10px 0 6px 0;
    font-weight: 800;
  }}
  h3 {{
    font-size: 9.2pt;
    color: #1e3a5f;
    margin: 8px 0 4px 0;
    font-weight: 700;
  }}
  p {{
    margin: 0 0 5px 0;
  }}
  ul {{
    margin: 3px 0 5px 0;
    padding-left: 16px;
  }}
  li {{
    margin-bottom: 2.5px;
  }}
  .callout {{
    background: #eff6ff;
    border-left: 4px solid #2563eb;
    border-radius: 0 6px 6px 0;
    padding: 7px 10px;
    margin: 6px 0 8px 0;
    font-size: 8.1pt;
  }}
  .callout.warn {{
    background: #fffbeb;
    border-left-color: #d97706;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 8px 0;
    font-size: 7.4pt;
  }}
  th {{
    background: #f1f5f9;
    color: #0f172a;
    font-weight: 700;
    text-align: left;
    padding: 4.5px 4.5px;
    border-bottom: 1.5px solid #cbd5e1;
    border-top: 1px solid #cbd5e1;
    white-space: nowrap;
  }}
  td {{
    padding: 4px 4.5px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: middle;
    white-space: nowrap;
  }}
  th.num, td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  tr.row-highlight {{
    background: #ecfdf5;
  }}
  tr.row-warn {{
    background: #fef2f2;
  }}
  .badge {{
    display: inline-block;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 7pt;
    font-weight: 700;
  }}
  .badge.pos {{ background: #dcfce7; color: #166534; }}
  .badge.neg {{ background: #fee2e2; color: #991b1b; }}
  .badge.neutral {{ background: #e2e8f0; color: #475569; }}
  .fig-box {{
    border: 1px solid #e2e8f0;
    border-radius: 7px;
    padding: 6px 8px;
    background: #ffffff;
    margin: 6px 0 8px 0;
    page-break-inside: avoid;
    text-align: center;
  }}
  .fig-box img {{
    width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
    border-radius: 4px;
  }}
  .fig-box.compact img {{
    width: auto;
    max-width: 100%;
    max-height: 67mm;
  }}
  .fig-box.medium img {{
    width: auto;
    max-width: 100%;
    max-height: 98mm;
  }}
  .fig-cap {{
    font-size: 7.4pt;
    color: #475569;
    margin-top: 4px;
    text-align: center;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    page-break-inside: avoid;
  }}
  .card {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 7px;
    padding: 7px 10px;
    font-size: 7.8pt;
    page-break-inside: avoid;
  }}
  .card h4 {{
    margin: 0 0 4px 0;
    font-size: 8.5pt;
    color: #0f172a;
  }}
  .page-break {{
    page-break-before: always;
  }}
  code {{
    font-family: "NanumGothicCoding", monospace;
    background: #f1f5f9;
    padding: 1px 3px;
    border-radius: 3px;
    font-size: 7.4pt;
  }}
  .footer-note {{
    margin-top: 7px;
    padding-top: 5px;
    border-top: 1px solid #cbd5e1;
    font-size: 7.2pt;
    color: #64748b;
    display: flex;
    justify-content: space-between;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="header">
  <div class="eyebrow">Robot Vision &amp; AI Perception · Final Benchmark Report</div>
  <h1>안개 제거(Defog) 기반 객체 검출·추적 성능 검증 최종 결론 보고서</h1>
  <p class="sub">핵심 질문: 안개 제거 전처리가 실제 객체 검출(mAP)과 다중 객체 추적(MOTA/IDF1/HOTA) 성능을 유의미하게 향상시키는가?</p>
  <div class="meta-bar">
    <span>데이터셋: robotvision&amp;ai_perception_dataset (9 scenes, 8,194 RGB-D pairs)</span>
    <span>평가 장면: scene_10 (215 frames, 완전 분리)</span>
    <span>검출기: YOLOv8n (conf=0.25)</span>
    <span>환경: Python 3.11 · PyTorch 2.6 · RTX 4060</span>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi green">
    <div class="k-label">안개 검출 1위 (DCP)</div>
    <div class="k-val">22.88%</div>
    <div class="k-sub">mAP@50 <strong>+8.07 pp</strong> · 50-95 <strong>+8.42 pp</strong> (vs identity)</div>
  </div>
  <div class="kpi">
    <div class="k-label">화질 1위 vs 검출 괴리</div>
    <div class="k-val">21.59 dB</div>
    <div class="k-sub">Learned PSNR 1위 · 검출은 DCP(12.93 dB)가 압도</div>
  </div>
  <div class="kpi purple">
    <div class="k-label">추적 최고 성능 (HOTA)</div>
    <div class="k-val">55.30%</div>
    <div class="k-sub">DCP + ByteTrack (기준선 SORT 대비 <strong>+15.79 pp</strong>)</div>
  </div>
  <div class="kpi amber">
    <div class="k-label">평상시 역효과 &amp; 속도</div>
    <div class="k-val">-1.97 pp</div>
    <div class="k-sub">CLAHE 맑음 하락 · DCP 6.9 FPS → 게이팅 필수</div>
  </div>
</div>

<div class="callout">
  <strong>한 줄 최종 결론:</strong> 강한 안개(heavy fog) 환경에서 <strong>CLAHE·DCP·학습 기반(ResidualDehazeNet) 모두 기준선(identity) 대비 검출 mAP를 향상</strong>시켰으며, 특히 <strong>DCP(Guided Filter)가 mAP@50 +8.07 pp / mAP@50-95 +8.42 pp로 1위</strong>를 기록했습니다. 그러나 <strong>복원 화질(PSNR/SSIM)과 검출 성능(mAP)은 일치하지 않았고</strong>, 맑은 입력에서의 역효과(CLAHE -1.97 pp), 전처리 지연(DCP 152 ms/frame), 저신뢰 오검출 시 추적 붕괴(Learned+ByteTrack MOTA 9.09%)가 함께 관찰되어 <strong>안개 감지 기반 조건부 전처리(adaptive gating)와 FP 억제</strong>가 필수임을 증명했습니다.
</div>

<h2>1. 데이터셋 점검 및 실험 설계</h2>
<div class="two-col">
  <div class="card">
    <h4>데이터셋 규격 및 장면 단위 분할 (누수 방지)</h4>
    <ul>
      <li><strong>규모</strong>: 9개 시나리오(<code>scene_01~08, 10</code>), 총 <strong>8,194 RGB-D 쌍</strong>, 1280×720, ~30 fps, RGB-Depth 시각 오차 ≤ 0.011 ms</li>
      <li><strong>Depth 유효 비율</strong>: 47.30% ~ 58.44% (냉동창고 무질감 벽면·금속 선반 반사 영향, <code>scene_10</code> 평균 55.06%)</li>
      <li><strong>Train</strong>: <code>scene_01, 02, 04, 05</code> (고기/아이스박스, {train['train_pairs']}쌍 학습)</li>
      <li><strong>Val</strong>: <code>scene_03, 06</code> ({train['val_pairs']}쌍 검증, Best Val PSNR {train['best_val_psnr']:.2f} dB)</li>
      <li><strong>Test</strong>: <code>scene_10</code> (창고 입구 30초, 완전 분리 평가 215프레임, <code>stride=4</code>)</li>
    </ul>
  </div>
  <div class="card">
    <h4>고정 통제 변수 및 라벨 정책</h4>
    <ul>
      <li><strong>비교 조건 (유일한 변경 변수)</strong>: <code>identity</code>, <code>clahe</code>, <code>dcp</code>(Guided Filter), <code>learned</code>(ResidualDehazeNet, 20 epoch)</li>
      <li><strong>검출기 고정</strong>: COCO 사전학습 <code>yolov8n.pt</code>, <code>conf=0.25</code>, <code>imgsz=640</code>, 클래스 <code>[0:person, 56:chair, 63:laptop]</code></li>
      <li><strong>반복 측정</strong>: 조건별 3회 반복 (<code>seed=42, 43, 44</code>) 평균 ± 표준편차</li>
      <li><strong>라벨 투명 고지</strong>: 배포 데이터는 <code>labels_available=false</code>이므로 맑은 원본(<code>original_rgb_no_fog.mp4</code>) 기반 Teacher(<code>yolov8m.pt, conf=0.40</code>) + ByteTrack <strong>참조 라벨(Reference GT)</strong>로 측정 (추후 수동/공식 GT로 즉시 교체 가능)</li>
    </ul>
  </div>
</div>

<h2>2. 주 실험 결과 — 안개(Heavy) vs 맑음(Clear) 검출·복원·속도</h2>
<table>
  <thead>
    <tr>
      <th>Dehazing 조건</th>
      <th>입력</th>
      <th class="num">mAP@50 (%)</th>
      <th class="num">ΔmAP@50</th>
      <th class="num">mAP@50-95 (%)</th>
      <th class="num">ΔmAP@50-95</th>
      <th class="num">검출 수</th>
      <th class="num">PSNR</th>
      <th class="num">SSIM</th>
      <th class="num">Defog 지연</th>
      <th class="num">FPS</th>
    </tr>
  </thead>
  <tbody>
    {''.join(t1_rows)}
  </tbody>
</table>
<p style="font-size:7.8pt; color:#64748b; margin-top:-6px;">
  ※ 추론은 결정론적이므로 3회 반복에서 mAP 표준편차는 0.00이며, FPS는 시스템 부하 변동 포함 평균치입니다 (identity ±98.9, CLAHE ±17.9, DCP ±2.0, Learned ±1.5 FPS).
</p>

<!-- ==================== PAGE 2 ==================== -->
<div class="page-break"></div>

<h2>3. 안개 농도별(Clear / Light / Medium / Heavy) 검출 성능 변화</h2>
<p><code>scene_10/previews/rgb_fog_levels.mp4</code>의 4분할 영상(80프레임 표본, 상단 타이틀 바 30px 제거)에서 안개 농도에 따른 검출 성능 변화를 측정했습니다. <code>identity</code> 기준선은 안개가 짙어질수록 <strong>mAP@50-95가 31.2% → 23.1%로 급락</strong>한 반면, Heavy Fog 구간에서 세 가지 전처리 모두 <strong>+4.8 ~ +7.8 pp</strong>의 경계 정밀도 방어 효과를 보였습니다.</p>

<table>
  <thead>
    <tr>
      <th>Dehazing 조건</th>
      <th class="num">Clear (mAP@50 / 50-95)</th>
      <th class="num">Light (mAP@50 / 50-95)</th>
      <th class="num">Medium (mAP@50 / 50-95)</th>
      <th class="num">Heavy (mAP@50 / 50-95)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(t2_rows)}
  </tbody>
</table>

<div class="fig-box compact">
  <img src="{fig3}" alt="안개 농도별 mAP 변화" />
  <div class="fig-cap"><strong>그림 1 (fig3_fog_level_map).</strong> 안개 농도(Clear → Heavy)에 따른 조건별 mAP@50(좌) 및 mAP@50-95(우) 변화. 안개가 짙어질수록 기준선(회색)의 박스 정밀도(mAP@50-95)가 가장 크게 붕괴됨.</div>
</div>

<h2>4. 확장 과제 — 다중 객체 추적(SORT vs ByteTrack) &amp; Depth 거리별 분석</h2>
<p>안개 환경에서는 객체의 검출 confidence가 낮아져 트랙이 자주 끊깁니다. <code>person</code> 클래스(GT=44)를 대상으로 고신뢰 1차 매칭만 쓰는 <strong>SORT</strong>와 저신뢰 검출(0.10~0.35)을 2차 매칭에 활용하는 <strong>ByteTrack</strong>을 4가지 전처리 조건에서 비교했습니다.</p>

<table>
  <thead>
    <tr>
      <th>Dehazing 조건</th>
      <th>추적기</th>
      <th class="num">MOTA (%)</th>
      <th class="num">IDF1 (%)</th>
      <th class="num">HOTA (%)</th>
      <th class="num">IDSW</th>
      <th class="num">FP</th>
      <th class="num">FN</th>
    </tr>
  </thead>
  <tbody>
    {''.join(t3_rows)}
  </tbody>
</table>

<div class="two-col">
  <div class="card">
    <h4>추적 핵심 발견</h4>
    <ul>
      <li><strong>ByteTrack 단독 효과</strong>: 무처리 안개(<code>identity</code>)에서 SORT→ByteTrack 전환만으로 <strong>MOTA +11.37 pp</strong>, <strong>IDF1 +13.08 pp</strong>, <strong>HOTA +9.43 pp</strong> 상승 (FN 26→18).</li>
      <li><strong>최고 조합</strong>: <strong>DCP + ByteTrack</strong>이 전체 최고 <strong>HOTA 55.30%</strong> (기준선 SORT 대비 +15.79 pp).</li>
      <li><strong>실패 사례</strong>: <code>learned + ByteTrack</code>은 미학습 도메인의 저신뢰 오검출(<strong>FP=21</strong>)이 2차 매칭으로 유입되어 MOTA가 <strong>9.09%</strong>로 급락.</li>
    </ul>
  </div>
  <div class="card">
    <h4>Depth 거리별 분석 (유효율 55.06%, 유효 픽셀만 집계)</h4>
    <table style="margin:4px 0 4px 0; font-size:7.8pt;">
      <thead>
        <tr>
          <th>조건</th>
          <th class="num">근거리 (&lt; 2.5m)</th>
          <th class="num">원거리 (≥ 2.5m)</th>
        </tr>
      </thead>
      <tbody>
        {''.join(t4_rows)}
      </tbody>
    </table>
    <p style="font-size:7.6pt; color:#475569; margin:0;">근거리 Recall@0.5는 DCP가 41.67% → <strong>52.08% (+10.41 pp)</strong>로 가장 높으며, 원거리는 스테레오 depth 무효 픽셀 증가로 유효 GT 표본이 확보되지 않음.</p>
  </div>
</div>

<!-- ==================== PAGE 3 ==================== -->
<div class="page-break"></div>

<h2>5. 복원 품질 및 동일 프레임 검출 정성 비교</h2>

<div class="fig-box">
  <img src="{fig1}" alt="조건별 복원 전후 및 Guided Filter 비교" />
  <div class="fig-cap"><strong>그림 2 (fig1_defog_comparison).</strong> 동일 안개 프레임(scene_10) 복원 비교. <strong>Learned</strong>가 PSNR 21.61 dB / SSIM 0.853으로 시각적으로 가장 자연스럽고, <strong>DCP</strong>는 Guided Filter 미적용 시 강한 후광(halo)이 발생하며 적용 시 경계가 정제됨.</div>
</div>

<div class="fig-box">
  <img src="{fig2}" alt="동일 프레임 조건별 검출 결과" />
  <div class="fig-cap"><strong>그림 3 (fig2_detection_comparison).</strong> 동일 프레임 검출 비교(<code>yolov8n.pt, conf=0.25</code>). 무처리(<strong>IDENTITY</strong>)에서는 사람을 완전히 놓쳤으나(<code>dets=0</code>), <strong>CLAHE(0.60)</strong>·<strong>LEARNED(0.42)</strong>·<strong>DCP(0.85)</strong> 모두 검출 회복. 특히 화질 점수가 가장 낮은 DCP가 최고 신뢰도(0.85) 기록.</div>
</div>

<!-- ==================== PAGE 4 ==================== -->
<div class="page-break"></div>

<h2>6. 실패 사례 분석 (Failure Modes)</h2>

<div class="fig-box medium">
  <img src="{fig4}" alt="실패 사례 4종" />
  <div class="fig-cap"><strong>그림 4 (fig4_failure_cases).</strong> (A) 맑은 입력에 DCP 적용 시 금속 문 과암부화, (B) 맑은 입력에 Learned 적용 시 도메인 과보정, (C) DCP Guided Filter 생략 시 선반 경계 Halo 아티팩트(<code>scene_01</code>), (D) <code>scene_01~06</code>의 포장고기·아이스박스는 COCO 80클래스에 없어 제로샷 YOLO 검출 0건.</div>
</div>

<h2>7. 최종 결론 및 실전 적용 제언</h2>

<div class="callout">
  <strong>1. PSNR/SSIM(사람 눈 기준 복원)과 mAP(기계 인지 성능)의 괴리</strong><br/>
  <code>ResidualDehazeNet</code>은 PSNR 21.59 dB / SSIM 0.7840으로 압도적 1위였으나 검출 mAP@50은 17.57%(+2.76 pp)에 머물렀고, 반대로 PSNR 12.93 dB로 최하위였던 <code>DCP</code>가 경계 대비 극대화 효과로 mAP@50 <strong>22.88%(+8.07 pp)</strong>, mAP@50-95 <strong>18.19%(+8.42 pp)</strong> 1위를 달성했습니다. (<em>From Fog to Failure</em>, arXiv:2502.02027 결론과 부합)
</div>

<div class="callout warn">
  <strong>2. 평상시 역효과 및 실시간성 대가 → 조건부 게이팅(Adaptive Gating) 필수</strong><br/>
  <code>CLAHE</code>는 맑은 입력에서 mAP@50이 <strong>-1.97 pp 하락</strong>했고, <code>DCP</code>는 프레임당 <strong>152.2 ms (6.9 FPS)</strong>로 기준선(151.6 FPS) 대비 큰 속도 저하를 유발합니다. 실제 로봇 시스템에서는 Dark Channel 평균값이나 대비 지수로 안개 농도를 먼저 판별해 <strong>안개가 짙을 때만 선택적으로 전처리를 활성화</strong>하고, DCP는 GPU/다운샘플링 투과율 추정으로 가속해야 합니다.
</div>

<div class="two-col">
  <div class="card">
    <h4>3. 추적 파이프라인 설계 교훈</h4>
    <ul>
      <li>안개 환경에서 <strong>ByteTrack 2차 매칭</strong>은 저신뢰 검출을 살려 트랙 단절(FN)을 크게 줄임(<code>identity</code> MOTA +11.37 pp, <code>dcp</code> HOTA 55.30%).</li>
      <li>단, 전처리기가 도메인 시프트로 오검출을 늘리면(<code>learned</code> FP=21) 2차 매칭이 오히려 MOTA를 붕괴시키므로 <strong>저신뢰 구간의 FP 억제가 선행</strong>되어야 함.</li>
    </ul>
  </div>
  <div class="card">
    <h4>4. 도메인·라벨 한계 및 향후 과제</h4>
    <ul>
      <li><code>scene_01~06</code>의 포장고기·아이스박스는 COCO 제로샷 검출이 불가하므로, 냉동창고 특화 객체용 <strong>커스텀 라벨링 + YOLO 파인튜닝</strong>이 필수.</li>
      <li>향후 실제 <strong>Gemini 345Lg 실측 안개 데이터셋 및 공식 수동 라벨</strong> 배포 시, <code>configs/*.yaml</code> 경로만 교체해 본 파이프라인과 Kaggle 노트북(<code>notebooks/kaggle_runner.ipynb</code>)으로 즉시 재평가 가능.</li>
    </ul>
  </div>
</div>

<div class="card" style="margin-top:9px;">
  <h4>재현 명령 및 저장소 산출물</h4>
  <p style="margin-bottom:3px;"><strong>전체 벤치마크 1줄 재현:</strong> <code>.venv/bin/python scripts/run_benchmark.py --learned-ckpt runs/train_learned_local/ckpt_best.pt --stride 4</code></p>
  <p style="margin:0;"><strong>주요 파일:</strong> <code>fogdet/</code> (defog, detector, tracker, evaluate, train_defog) · <code>configs/scene_split.yaml</code> · <code>docs/dataset_inspection.md</code> · <code>docs/experiment_report.md</code> · <code>notebooks/kaggle_runner.ipynb</code> · 단위 테스트 <code>tests/test_pipeline.py</code> (8/8 PASSED)</p>
</div>

<div class="footer-note">
  <span>FogDet Perception Benchmark · Generated from runs/benchmark/benchmark_summary.json</span>
  <span>Robot Vision &amp; AI Perception Project</span>
</div>

</body>
</html>
"""
    return html


def main() -> None:
    res = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    train = json.loads(TRAIN_JSON.read_text(encoding="utf-8"))
    html = build_html(res, train)
    OUT_HTML.write_text(html, encoding="utf-8")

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
    print(f"Generated PDF: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
