#!/usr/bin/env python3
"""Render a one-page Korean summary poster of the 8-slide final presentation.
Output: docs/figures/presentation_summary_8slides.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures" / "presentation_summary_8slides.png"

FONT_R = "/usr/share/fonts/truetype/nanum/NanumSquare_acR.ttf"
FONT_B = "/usr/share/fonts/truetype/nanum/NanumSquareB.ttf"
for f in (FONT_R, FONT_B):
    fm.fontManager.addfont(f)
FR = fm.FontProperties(fname=FONT_R)
FB = fm.FontProperties(fname=FONT_B)

INK = "#0f172a"
MUTED = "#475569"
ACCENT = "#1d4ed8"
GREEN = "#047857"
BORDER = "#cbd5e1"
PANEL = "#f8fafc"

SECTIONS = {
    "INTRO": ("#1d4ed8", "#eff6ff"),
    "PROBLEM": ("#b91c1c", "#fef2f2"),
    "METHOD": ("#7c3aed", "#f5f3ff"),
    "VERIFY": ("#047857", "#ecfdf5"),
}

SLIDES = [
    ("INTRO", "01", "Introduction", "0:50",
     "냉동창고 안개로 무너지는 로봇 인지를 공정하게 검증",
     ["검출기 YOLOv8n(conf=0.25) 고정, 앞단 안개 제거 6종만 교체",
      "데이터: 냉동창고 RGB-D 8,194쌍 (S01–S07)",
      "Track A 작업자 안전 · Track B 고기/아이스박스 재고"]),
    ("PROBLEM", "02", "Problem Formulation", "1:00",
     "I(x) = J(x)·t(x) + A·(1 - t(x)) — 하얀 대기광이 물체를 덮음",
     ["고기 검출 13개 → 5개 (Heavy Fog)",
      "흰 아이스박스 73.1% → 14.3% 붕괴, COCO는 0%",
      "RQ1 검출 향상 · RQ2 추적/도메인 · RQ3 화질 vs 검출"]),
    ("METHOD", "03", "Method ① 파이프라인 & 분할", "1:10",
     "RGB-D → Defog 6종 → YOLOv8n + Tracker → 평가",
     ["장면 단위 완전 분리: Train S01·02·04·05 / Test S03·06·S07",
      "인접 프레임 누수 0%",
      "3회 반복(seed 42·43·44), 원본 JSON을 results/에 공개"]),
    ("METHOD", "04", "Method ② 전처리 6종 & 조합", "1:15",
     "identity · CLAHE · DCP+Guided Filter · Learned(ResDehazeNet)",
     ["피드백: DCP가 너무 어두움 (밝기 143 → 46.4)",
      "DCP → CLAHE: 어두운 영역을 다시 밝힘",
      "CLAHE → DCP: 마지막 Guided Filter가 노이즈 억제"]),
    ("METHOD", "05", "Method ③ 라벨링 투트랙", "1:10",
     "Test 100장 고정, 학습 데이터만 두 방향으로 확장 (40 epoch)",
     ["v1 120장 → 방향1 원본 추가 302장 (빈 프레임 18장 제거)",
      "방향2 웹 이미지 +39장 → 341장 (무관 사진 121장 폐기)",
      "Wikimedia 공개 라이선스만 사용, 출처 기록"]),
    ("VERIFY", "06", "Verification ① 전처리 결과", "1:25",
     "PSNR ≠ mAP: Learned는 화질 1등, 검출은 물리 기반이 1등",
     ["DCP → CLAHE: 밝기 +55%, 흰 아이스박스 54.4% (1위)",
      "CLAHE → DCP: Track A 23.1%, HOTA 57.7% (1위, FP=4)",
      "맑은 날 이중 보정은 -10.6 pp 하락"]),
    ("VERIFY", "07", "Verification ② 라벨링 결과", "1:15",
     "원본 확장이 기본, 웹 이미지는 고기에만 선별 적용",
     ["v2_orig: 4조건 모두 상승, DCP 50.3% (첫 50% 돌파)",
      "v2_orig+web: Meat 50.3% (1위), Icebox는 소폭 하락",
      "무처리 안개도 28.7% → 38.5% (+9.8 pp)"]),
    ("VERIFY", "08", "Verification ③ 영상 & 결론", "1:10",
     "4분할 영상 2종: Identity | CLAHE | DCP | DCP→CLAHE",
     ["S07 작업자 추적 · S03/S06 고기·흰 아이스박스",
      "맑을 땐 전처리 OFF (150–200 FPS)",
      "짙은 안개에서만 ON → 적응형 안개 게이팅"]),
]


def main():
    W, H = 16.0, 22.6
    fig = plt.figure(figsize=(W, H), dpi=170)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Header
    ax.add_patch(Rectangle((0.7, H - 0.62), 0.6, 0.08, color=ACCENT))
    ax.text(1.45, H - 0.58, "ROBOT VISION & AI PERCEPTION · FINAL PRESENTATION",
            fontproperties=FB, fontsize=11, color=ACCENT, va="center")
    ax.text(0.7, H - 1.25, "FogDet 최종 발표 한 장 요약 (8 Slides · 10분 · English)",
            fontproperties=FB, fontsize=25, color=INK, va="center")
    ax.text(0.7, H - 1.85,
            "냉동창고 안개 환경에서 앞단 안개 제거가 검출(mAP)·추적(HOTA)을 실제로 높이는지 공정하게 검증",
            fontproperties=FR, fontsize=13.5, color=MUTED, va="center")

    # Legend chips
    lx = 0.7
    for label, key in [("Introduction 1장", "INTRO"), ("Problem 1장", "PROBLEM"),
                       ("Methodology 3장", "METHOD"), ("Verification 3장", "VERIFY")]:
        edge, face = SECTIONS[key]
        ax.add_patch(FancyBboxPatch((lx, H - 2.62), 2.85, 0.42,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=face, ec=edge, lw=1.2))
        ax.text(lx + 1.425, H - 2.41, label, fontproperties=FB, fontsize=11.5,
                color=edge, ha="center", va="center")
        lx += 3.05
    ax.text(W - 0.7, H - 2.41, "목표 9분 20초", fontproperties=FB, fontsize=12,
            color=INK, ha="right", va="center")

    # Slide cards: 2 columns x 4 rows
    col_w, row_h = 7.15, 3.55
    gap_x, gap_y = 0.3, 0.28
    top = H - 3.05
    for i, (sec, num, title, t, lead, bullets) in enumerate(SLIDES):
        r, c = divmod(i, 2)
        x = 0.7 + c * (col_w + gap_x)
        y = top - (r + 1) * row_h - r * gap_y
        edge, face = SECTIONS[sec]
        ax.add_patch(FancyBboxPatch((x, y), col_w, row_h,
                                    boxstyle="round,pad=0.02,rounding_size=0.14",
                                    fc="white", ec=BORDER, lw=1.1))
        ax.add_patch(Rectangle((x, y + row_h - 0.09), col_w, 0.09, color=edge))
        # number badge
        ax.add_patch(FancyBboxPatch((x + 0.25, y + row_h - 0.88), 0.78, 0.58,
                                    boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc=edge, ec=edge))
        ax.text(x + 0.64, y + row_h - 0.59, num, fontproperties=FB, fontsize=17,
                color="white", ha="center", va="center")
        ax.text(x + 1.25, y + row_h - 0.59, title, fontproperties=FB, fontsize=15.5,
                color=INK, va="center")
        ax.text(x + col_w - 0.25, y + row_h - 0.59, t, fontproperties=FB, fontsize=12,
                color=edge, ha="right", va="center")
        # lead strip
        ax.add_patch(FancyBboxPatch((x + 0.25, y + row_h - 1.55), col_w - 0.5, 0.5,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=face, ec="none"))
        ax.text(x + 0.42, y + row_h - 1.30, lead, fontproperties=FB, fontsize=11.6,
                color=edge, va="center")
        # bullets
        for j, b in enumerate(bullets):
            by = y + row_h - 2.05 - j * 0.53
            ax.text(x + 0.42, by, "-", fontproperties=FB, fontsize=13, color=edge, va="center")
            ax.text(x + 0.70, by, b, fontproperties=FR, fontsize=12.2, color=INK, va="center")

    # Key numbers strip
    ky = top - 4 * row_h - 3 * gap_y - 0.35 - 1.45
    ax.add_patch(FancyBboxPatch((0.7, ky), W - 1.4, 1.45,
                                boxstyle="round,pad=0.02,rounding_size=0.14",
                                fc=PANEL, ec=BORDER, lw=1.1))
    ax.text(1.0, ky + 1.17, "발표에서 힘줘서 말할 숫자", fontproperties=FB, fontsize=13,
            color=INK, va="center")
    nums = [("73.1→14.3%", "흰 아이스박스 붕괴"),
            ("54.4%", "DCP→CLAHE 아이스박스 1위"),
            ("57.7%", "CLAHE→DCP HOTA 1위"),
            ("50.3%", "원본 확장 DCP 첫 50%"),
            ("150–200", "맑을 때 FPS (게이팅)")]
    nw = (W - 1.4 - 0.6) / len(nums)
    for k, (v, d) in enumerate(nums):
        cx = 1.0 + k * nw + nw / 2
        ax.text(cx, ky + 0.62, v, fontproperties=FB, fontsize=19, color=ACCENT,
                ha="center", va="center")
        ax.text(cx, ky + 0.2, d, fontproperties=FR, fontsize=11, color=MUTED,
                ha="center", va="center")

    # Conclusion banner
    cy = ky - 0.3 - 1.25
    ax.add_patch(FancyBboxPatch((0.7, cy), W - 1.4, 1.25,
                                boxstyle="round,pad=0.02,rounding_size=0.14",
                                fc="#1e293b", ec="#1e293b"))
    ax.text(1.0, cy + 0.88, "최종 결론 — Fog-Aware Adaptive Gating", fontproperties=FB,
            fontsize=13.5, color="#93c5fd", va="center")
    ax.text(1.0, cy + 0.38,
            "맑을 땐 전처리를 끄고(150–200 FPS), 짙은 안개에서만 켠다:  추적은 CLAHE→DCP,  재고는 DCP→CLAHE 또는 Learned",
            fontproperties=FR, fontsize=12.6, color="white", va="center")

    ax.text(W / 2, 0.35, "github.com/imyeonseog/fog-detection-project   ·   results/ 3회 반복 원본 JSON 공개",
            fontproperties=FR, fontsize=10.5, color=MUTED, ha="center", va="center")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(OUT)


if __name__ == "__main__":
    main()
