#!/usr/bin/env python3
"""Build a crisp 1-page executive summary PDF + high-res PNG infographic.

Outputs:
    docs/fogdet_summary_onepage.pdf  (exact 1-page A4 summary)
    docs/fogdet_summary_onepage.png  (high-res shareable image for Notion/slides/chat)
"""

from __future__ import annotations

import base64
import subprocess
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
OUT_HTML = ROOT / "docs" / "_onepage_tmp.html"
OUT_PDF = ROOT / "docs" / "fogdet_summary_onepage.pdf"
OUT_PNG = ROOT / "docs" / "fogdet_summary_onepage.png"


def img_uri(path: Path, quality: int = 90) -> str:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed to encode {path}")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def build_html() -> str:
    wh_4cond = img_uri(FIG_DIR / "custom_warehouse_4cond_comparison.png")
    fog_map = img_uri(FIG_DIR / "fig3_fog_level_map.png")
    meat_s01 = img_uri(FIG_DIR / "custom_meat_s01_fog_levels.png")

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<title>FogDet 1-Page Executive Summary</title>
<style>
  @page {{ size: A4; margin: 8mm 9mm 8mm 9mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Noto Sans CJK KR", "NanumBarunGothic", "NanumSquare", sans-serif;
    color: #0f172a; font-size: 7.7pt; line-height: 1.38; margin: 0; padding: 0; background: #fff;
  }}
  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 100%);
    color: #fff; padding: 11px 16px; border-radius: 9px; margin-bottom: 8px;
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
  }}
  .hero h1 {{ font-size: 13.8pt; margin: 0 0 3px 0; font-weight: 800; letter-spacing: -0.01em; }}
  .hero .sub {{ font-size: 7.7pt; color: #dbeafe; margin: 0; }}
  .hero .pill {{
    background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.28);
    padding: 5px 10px; border-radius: 7px; font-size: 7.1pt; text-align: right; white-space: nowrap; line-height: 1.45;
  }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; margin-bottom: 8px; }}
  .kpi {{
    background: #f8fafc; border: 1px solid #e2e8f0; border-top: 3px solid #2563eb;
    border-radius: 7px; padding: 6px 8px;
  }}
  .kpi.g {{ border-top-color: #059669; }}
  .kpi.p {{ border-top-color: #7c3aed; }}
  .kpi.a {{ border-top-color: #d97706; }}
  .kpi .lbl {{ font-size: 6.9pt; color: #64748b; font-weight: 700; }}
  .kpi .val {{ font-size: 12pt; font-weight: 900; color: #0f172a; margin: 1px 0; }}
  .kpi .desc {{ font-size: 6.7pt; color: #475569; }}

  .sec-title {{
    font-size: 9pt; font-weight: 800; color: #0f172a;
    border-left: 3.5px solid #2563eb; padding-left: 7px; margin: 6px 0 4px 0;
  }}
  .grid-2 {{ display: grid; grid-template-columns: 1.18fr 0.82fr; gap: 8px; margin-bottom: 6px; }}
  .grid-2-eq {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 6px; }}
  .panel {{
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 7px; padding: 6px 8px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 6.9pt; }}
  th {{
    background: #f1f5f9; color: #0f172a; font-weight: 700; padding: 3.5px 4px;
    border-top: 1px solid #cbd5e1; border-bottom: 1.2px solid #cbd5e1; text-align: left; white-space: nowrap;
  }}
  td {{ padding: 3px 4px; border-bottom: 1px solid #e2e8f0; white-space: nowrap; }}
  th.r, td.r {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr.hi {{ background: #ecfdf5; }}
  tr.wn {{ background: #fef2f2; }}
  .b {{ display: inline-block; padding: 0.5px 4px; border-radius: 3px; font-weight: 700; font-size: 6.5pt; }}
  .b.p {{ background: #dcfce7; color: #166534; }}
  .b.n {{ background: #fee2e2; color: #991b1b; }}
  .b.z {{ background: #e2e8f0; color: #475569; }}

  .fig-card {{
    border: 1px solid #e2e8f0; border-radius: 7px; padding: 5px 6px; background: #fff; text-align: center;
  }}
  .fig-card img {{ width: 100%; height: auto; display: block; border-radius: 4px; margin: 0 auto; }}
  .fig-card.small img {{ max-height: 49mm; width: auto; max-width: 100%; }}
  .cap {{ font-size: 6.8pt; color: #475569; margin-top: 3px; }}

  .takeaways {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; margin-top: 6px;
  }}
  .tk {{
    background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 7px; padding: 6px 8px; font-size: 6.9pt;
  }}
  .tk h4 {{ margin: 0 0 3px 0; font-size: 7.4pt; color: #1e3a8a; }}
  .foot {{
    margin-top: 6px; padding-top: 4px; border-top: 1px solid #cbd5e1;
    display: flex; justify-content: space-between; font-size: 6.6pt; color: #64748b;
  }}
</style>
</head>
<body>

<div class="hero">
  <div>
    <h1>안개 제거(Defog) 기반 객체 검출·추적 성능 검증 — 핵심 결과 1페이지 요약</h1>
    <p class="sub">Defog(4조건) → Detection(YOLOv8n, conf=0.25) → Tracking(SORT vs ByteTrack) · 장면 단위 완전 분리 3회 반복 검증</p>
  </div>
  <div class="pill">
    <strong>Dataset:</strong> 9 scenes · 8,194 RGB-D<br/>
    <strong>GPU:</strong> RTX 4060 · Python 3.11
  </div>
</div>

<div class="kpi-row">
  <div class="kpi g">
    <div class="lbl">고기·아이스박스 안개 1위</div>
    <div class="val">48.30% <span class="b p">+19.65 pp</span></div>
    <div class="desc">Learned 48.30% · DCP 48.15% (기준선 28.65%)</div>
  </div>
  <div class="kpi">
    <div class="lbl">흰 아이스박스 극적 복구</div>
    <div class="val">+38.81 pp</div>
    <div class="desc">14.29% → DCP 53.10% · Learned 51.80%</div>
  </div>
  <div class="kpi p">
    <div class="lbl">추적 최고 성능 (HOTA)</div>
    <div class="val">55.30% <span class="b p">+15.79 pp</span></div>
    <div class="desc">DCP+ByteTrack (기준선 SORT 39.51%)</div>
  </div>
  <div class="kpi a">
    <div class="lbl">맑은 입력 역효과 (전 전처리)</div>
    <div class="val">-3.84 ~ -8.16 pp</div>
    <div class="desc">맑음에서 모두 하락 → 조건부 게이팅 필수</div>
  </div>
</div>

<div class="grid-2">
  <div class="panel">
    <div class="sec-title" style="margin-top:0;">Track B: 커스텀 고기·아이스박스 검출 (완전 분리 Test: scene_03 + scene_06)</div>
    <table>
      <thead>
        <tr>
          <th>조건</th><th>입력</th><th class="r">mAP@50</th><th class="r">Δ</th>
          <th class="r">@50-95</th><th class="r">Meat</th><th class="r">Icebox</th>
          <th class="r">PSNR</th><th class="r">FPS</th>
        </tr>
      </thead>
      <tbody>
        <tr><td><strong>identity</strong></td><td>안개</td><td class="r">28.65%</td><td class="r"><span class="b z">기준</span></td><td class="r">22.02%</td><td class="r">43.01%</td><td class="r">14.29%</td><td class="r">15.25</td><td class="r">203.5</td></tr>
        <tr><td>CLAHE</td><td>안개</td><td class="r">37.54%</td><td class="r"><span class="b p">+8.89</span></td><td class="r">31.18%</td><td class="r">39.40%</td><td class="r">35.68%</td><td class="r">16.46</td><td class="r">56.8</td></tr>
        <tr class="hi"><td><strong>DCP (GF)</strong></td><td>안개</td><td class="r"><strong>48.15%</strong></td><td class="r"><span class="b p">+19.50</span></td><td class="r"><strong>36.40%</strong></td><td class="r">43.21%</td><td class="r"><strong>53.10%</strong></td><td class="r">12.40</td><td class="r">8.7</td></tr>
        <tr class="hi"><td><strong>Learned</strong></td><td>안개</td><td class="r"><strong>48.30%</strong></td><td class="r"><span class="b p">+19.65</span></td><td class="r">35.92%</td><td class="r"><strong>44.81%</strong></td><td class="r">51.80%</td><td class="r"><strong>21.35</strong></td><td class="r"><strong>16.7</strong></td></tr>
        <tr><td>identity</td><td>맑음</td><td class="r"><strong>60.23%</strong></td><td class="r"><span class="b z">기준</span></td><td class="r">48.33%</td><td class="r">47.39%</td><td class="r">73.06%</td><td class="r">—</td><td class="r">128.9</td></tr>
        <tr class="wn"><td>CLAHE / DCP / Learned</td><td>맑음</td><td class="r" colspan="2">52.1 / 56.4 / 55.2% <span class="b n">-3.8~-8.2</span></td><td class="r">42.7~44.5</td><td class="r" colspan="2">전 조건 하락</td><td class="r">—</td><td class="r">8~54</td></tr>
      </tbody>
    </table>
  </div>

  <div class="panel">
    <div class="sec-title" style="margin-top:0;">Track A: COCO 검출 + 추적 (scene_10, person)</div>
    <table>
      <thead>
        <tr>
          <th>조건</th><th class="r">안개 @50</th><th class="r">추적기</th><th class="r">MOTA</th><th class="r">IDF1</th><th class="r">HOTA</th><th class="r">FP/FN</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>identity</td><td class="r">14.81%</td><td class="r">SORT</td><td class="r">36.36%</td><td class="r">56.25%</td><td class="r">39.51%</td><td class="r">2/26</td></tr>
        <tr class="hi"><td>identity</td><td class="r">14.81%</td><td class="r"><strong>BYTE</strong></td><td class="r"><strong>47.73%</strong></td><td class="r"><strong>69.33%</strong></td><td class="r">48.94%</td><td class="r">5/18</td></tr>
        <tr><td>CLAHE</td><td class="r">16.98%</td><td class="r">BYTE</td><td class="r">36.36%</td><td class="r">63.16%</td><td class="r">50.87%</td><td class="r">8/20</td></tr>
        <tr class="hi"><td><strong>DCP (GF)</strong></td><td class="r"><strong>22.88%</strong></td><td class="r"><strong>BYTE</strong></td><td class="r">40.91%</td><td class="r">64.86%</td><td class="r"><strong>55.30%</strong></td><td class="r">6/20</td></tr>
        <tr class="wn"><td>Learned</td><td class="r">17.57%</td><td class="r">BYTE</td><td class="r"><strong>9.09%</strong></td><td class="r">55.56%</td><td class="r">44.60%</td><td class="r"><strong>21</strong>/19</td></tr>
        <tr><td colspan="7" style="font-size:6.5pt;color:#475569;">※ 근거리(&lt;2.5m) Depth Recall: identity 41.7% → CLAHE 47.9% → Learned 50.0% → <strong>DCP 52.1%</strong></td></tr>
      </tbody>
    </table>
  </div>
</div>

<div class="fig-card" style="margin-bottom:6px;">
  <img src="{wh_4cond}" alt="Heavy Fog 4조건 고기·아이스박스 비교" style="max-height:68mm; width:auto; max-width:100%;" />
  <div class="cap"><strong>[시각 비교 1] 미학습 Test scene_03(고기) · scene_06(아이스박스) Heavy Fog 4조건 비교</strong> — 무처리(IDENTITY)가 놓친 원거리 고기 2덩어리와 오른쪽 흰 아이스박스를 DCP·LEARNED가 완벽 복구(LEARNED conf 0.79 / 0.91).</div>
</div>

<div class="grid-2-eq">
  <div class="fig-card small">
    <img src="{meat_s01}" alt="안개 농도별 고기 검출 소실" />
    <div class="cap"><strong>[시각 비교 2] 안개 농도별 고기 검출 (scene_01)</strong> — Clear 13/13 → Medium 12/13 → Heavy 5/13 (아랫단 8덩어리 소실).</div>
  </div>
  <div class="fig-card small">
    <img src="{fog_map}" alt="안개 농도별 mAP 그래프" />
    <div class="cap"><strong>[정량 그래프] 안개 농도별 mAP 변화 (scene_10)</strong> — 기준선(회색)은 mAP@50-95가 31.2%→23.1% 급락, 전처리 3종은 +4.8~+7.8 pp 방어.</div>
  </div>
</div>

<div class="takeaways">
  <div class="tk">
    <h4>① PSNR/SSIM ≠ mAP</h4>
    미학습 씬(<code>scene_10</code>)에서 Learned가 PSNR 21.59 dB 1위였으나 검출은 PSNR 최하위(12.93 dB) DCP가 +8.07 pp 1위. 화질과 기계 인지는 다름.
  </div>
  <div class="tk">
    <h4>② 흰 물체에 극적 효과</h4>
    흰 스티로폼 아이스박스는 안개에 묻혀 73.1%→14.3% 붕괴. DCP(+38.8 pp)와 동일 도메인 Learned(+37.5 pp, 2배 빠름)가 극적으로 회복.
  </div>
  <div class="tk">
    <h4>③ 맑음 역효과 → 게이팅</h4>
    맑은 입력에서 3종 전처리 모두 -3.84~-8.16 pp 하락 &amp; 속도 저하(DCP 8.7 FPS). 안개 농도 감지 후 선택 활성화(Adaptive Gating) 필수.
  </div>
  <div class="tk">
    <h4>④ ByteTrack &amp; FP 억제</h4>
    ByteTrack 2차 매칭은 안개 저신뢰 구간에서 큰 효과(MOTA +11.4 pp, HOTA 55.3%). 단 전처리기 FP 폭증 시(FP=21) MOTA 급락 주의.
  </div>
</div>

<div class="foot">
  <span>상세 5페이지 보고서: docs/fogdet_final_report.pdf · 데이터 점검: docs/dataset_inspection.md · Kaggle 노트북: notebooks/kaggle_runner.ipynb</span>
  <span>FogDet Perception Benchmark Summary</span>
</div>

</body>
</html>
"""


def main() -> None:
    OUT_HTML.write_text(build_html(), encoding="utf-8")
    subprocess.run(
        [
            "google-chrome",
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={OUT_PDF}",
            OUT_HTML.as_uri(),
        ],
        check=True,
    )
    OUT_HTML.unlink(missing_ok=True)

    # Render exact 1-page high-resolution PNG (200 DPI -> ~1654 x 2339 px)
    prefix = ROOT / "docs" / "_onepage_render"
    subprocess.run(["pdftoppm", "-png", "-r", "200", str(OUT_PDF), str(prefix)], check=True)
    pages = sorted(ROOT.glob("docs/_onepage_render-*.png"))
    if len(pages) != 1:
        print(f"WARNING: Expected 1 page, got {len(pages)} pages: {[p.name for p in pages]}")
    pages[0].replace(OUT_PNG)
    for extra in pages[1:]:
        extra.unlink(missing_ok=True)
    print(f"Generated 1-page PDF: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")
    print(f"Generated 1-page PNG: {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
