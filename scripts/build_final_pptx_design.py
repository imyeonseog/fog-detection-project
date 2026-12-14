#!/usr/bin/env python3
"""Build the "디자인수정본" (design revision) of the final presentation, in English and Korean.

Same content, numbers and embedded videos as scripts/build_final_pptx.py, restyled to match the
midterm deck (FogDet_Balanced_Data_First_4Slides_EN.pdf): off-white canvas, teal top bar,
"NN / SECTION" label, navy title + grey subtitle, rounded white panels, teal tag labels,
teal for gains / orange for losses, thin footer bar.

Readability: body text 15pt and up, captions 13pt, titles 30pt.
Fonts: Arial for Latin text, Malgun Gothic (맑은 고딕, standard on Windows) for Hangul.

Usage:
  python scripts/build_final_pptx_design.py            # both languages
  python scripts/build_final_pptx_design.py --lang ko  # Korean only
Output:
  deliverables/final_submission/01_발표자료_디자인수정본.pptx      (English)
  deliverables/final_submission/01_발표자료_디자인수정본_한국어.pptx (Korean)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"
VID_DIR = ROOT / "docs" / "videos"
OUT_DIR = ROOT / "deliverables" / "final_submission"
OUT = {"en": OUT_DIR / "01_발표자료_디자인수정본.pptx", "ko": OUT_DIR / "01_발표자료_디자인수정본_한국어.pptx"}

BG = RGBColor(0xF8, 0xFA, 0xFC)
TEAL = RGBColor(0x00, 0x8E, 0x91)
TEAL_TINT = RGBColor(0xE3, 0xF4, 0xF2)
NAVY = RGBColor(0x1E, 0x3A, 0x52)
INK = RGBColor(0x1F, 0x29, 0x37)
GREY = RGBColor(0x4B, 0x55, 0x63)
LINE = RGBColor(0xE2, 0xE8, 0xF0)
ORANGE = RGBColor(0xD9, 0x5D, 0x2B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

LATIN = "Arial"
HANGUL = "Malgun Gothic"
TOTAL = 9
L = 0.5
W = 13.333 - 2 * L
LANG = "en"


def T(en: str, ko: str) -> str:
    return ko if LANG == "ko" else en


# ----------------------------------------------------------------------------- primitives
def flat(shape):
    spPr = shape._element.spPr
    if spPr.find(qn("a:effectLst")) is None:
        etree.SubElement(spPr, qn("a:effectLst"))
    return shape


def set_font(run, size, bold, color):
    run.font.name = LATIN
    run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag_name in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag_name))
        if el is None:
            el = etree.SubElement(rPr, qn(tag_name))
        el.set("typeface", HANGUL)


def rect(slide, x, y, w, h, color):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = color; s.line.fill.background()
    return flat(s)


def panel(slide, x, y, w, h, fill=WHITE, border=LINE, shadow=True, radius=0.18):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = min(0.5, radius / min(w, h))
    s.fill.solid(); s.fill.fore_color.rgb = fill
    if border is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = border; s.line.width = Pt(0.75)
    return s if shadow else flat(s)


def text(slide, x, y, w, h, paragraphs, size=15, color=INK, bold=False, align=PP_ALIGN.LEFT,
         spacing=1.15, after=0, anchor=MSO_ANCHOR.TOP):
    """paragraphs: str | list of (str | list of runs); run = str | (text, {size,bold,color})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    if isinstance(paragraphs, str):
        paragraphs = [paragraphs]
    for i, para in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.line_spacing = spacing; p.space_after = Pt(after)
        for run in (para if isinstance(para, list) else [para]):
            t, o = (run, {}) if isinstance(run, str) else run
            r = p.add_run(); r.text = t
            set_font(r, o.get("size", size), o.get("bold", bold), o.get("color", color))
    return tb


def tag(slide, x, y, label):
    width_per = 0.15 if LANG == "ko" else 0.105
    w = 0.34 + width_per * len(label)
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.36))
    s.fill.solid(); s.fill.fore_color.rgb = TEAL_TINT; s.line.color.rgb = RGBColor(0xB8, 0xE0, 0xDC); s.line.width = Pt(0.75)
    flat(s)
    tf = s.text_frame; tf.margin_left = tf.margin_right = Inches(0.12); tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE; tf.word_wrap = False
    r = tf.paragraphs[0].add_run(); r.text = label.upper()
    set_font(r, 12, True, TEAL)
    return s


def picture(slide, path: Path, x, y, max_w, max_h):
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    k = min(max_w / iw, max_h / ih)
    w, h = iw * k, ih * k
    px, py = x + (max_w - w) / 2, y + (max_h - h) / 2
    slide.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))
    return px, py, w, h


def compact_figure(img_path: Path, max_gap: int = 24) -> Path:
    import numpy as np
    from PIL import Image
    arr = np.asarray(Image.open(img_path).convert("RGB"))
    blank = arr.min(axis=(1, 2)) > 245
    keep, run = [], 0
    for y, b in enumerate(blank):
        run = run + 1 if b else 0
        if not b or run <= max_gap:
            keep.append(y)
    out = img_path.parent / f"_slide_{img_path.name}"
    Image.fromarray(arr[keep]).save(out)
    return out


def table(slide, x, y, col_w, row_h, headers, rows, size=15, hl_rows=frozenset(), bold_cells=frozenset(),
          left_cols=frozenset({0})):
    n = len(rows) + 1
    tbl = slide.shapes.add_table(n, len(headers), Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * n)).table
    pr = tbl._tbl.tblPr
    pr.set("firstRow", "0"); pr.set("bandRow", "0")
    sid = pr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(pr, qn("a:tableStyleId"))
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i in range(n):
        tbl.rows[i].height = Inches(row_h)
    for i in range(n):
        for j in range(len(headers)):
            val = headers[j] if i == 0 else rows[i - 1][j]
            hl = i > 0 and (i - 1) in hl_rows
            c = tbl.cell(i, j)
            if hl:
                c.fill.solid(); c.fill.fore_color.rgb = TEAL_TINT
            else:
                c.fill.background()
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.07); c.margin_top = c.margin_bottom = 0
            p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.RIGHT
            r = p.add_run(); r.text = val
            if i == 0:
                set_font(r, size - 4, True, GREY)
            else:
                set_font(r, size, hl or (i - 1, j) in bold_cells, TEAL if hl else INK)
    tw = sum(col_w)
    rect(slide, x, y + row_h - 0.01, tw, 0.02, GREY)
    for i in range(2, n):
        rect(slide, x, y + row_h * i - 0.005, tw, 0.01, LINE)


def footer(slide, number=None):
    rect(slide, L, 7.08, W, 0.035, LINE)
    text(slide, L, 7.16, 8, 0.28, T("FogDet  |  Final Presentation  |  14 Dec 2026", "FogDet  |  최종 발표  |  2026. 12. 14."),
         size=11, color=GREY)
    if number:
        text(slide, 13.333 - L - 1.0, 7.16, 1.0, 0.28, f"{number}/{TOTAL}", size=11, color=GREY, align=PP_ALIGN.RIGHT)


def page(prs, number, section_no, section, title, subtitle):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = BG
    rect(s, 0, 0, 13.333, 0.08, TEAL)
    text(s, L, 0.25, 8, 0.3, f"{section_no:02d} / {section.upper()}", size=13, bold=True, color=TEAL)
    text(s, L, 0.55, W, 0.62, title, size=30, bold=True, color=NAVY)
    text(s, L + 0.03, 1.2, W, 0.4, subtitle, size=16, color=GREY)
    footer(s, number)
    return s


def hbars(slide, x, y, items, scale, label_w=2.05, row_h=0.5, neg_room=1.0):
    zero = x + label_w + neg_room
    for i, (name, val, strong) in enumerate(items):
        cy = y + i * row_h
        text(slide, x, cy, label_w, row_h, name, size=15, bold=strong, color=INK, anchor=MSO_ANCHOR.MIDDLE)
        length = abs(val) * scale
        color = TEAL if val >= 0 else ORANGE
        bx = zero if val >= 0 else zero - length
        rect(slide, bx, cy + row_h * 0.25, max(length, 0.02), row_h * 0.5, color)
        lx = zero + length + 0.07 if val >= 0 else zero - length - 0.82
        text(slide, lx, cy, 0.75, row_h, f"{val:+.1f}", size=15, bold=True, color=color, anchor=MSO_ANCHOR.MIDDLE,
             align=PP_ALIGN.LEFT if val >= 0 else PP_ALIGN.RIGHT)
    rect(slide, zero - 0.006, y, 0.012, row_h * len(items), GREY)


# ----------------------------------------------------------------------------- deck
def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)

    # 1 · Cover ---------------------------------------------------------------
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = BG
    rect(s, 0, 0, 13.333, 0.08, TEAL)
    text(s, L + 0.2, 0.95, 6.2, 0.35, T("PERCEPTION TEAM 1  /  FINAL PRESENTATION", "PERCEPTION TEAM 1  /  최종 발표"),
         size=13, bold=True, color=TEAL)
    text(s, L + 0.2, 1.4, 6.2, 1.2, "FogDet", size=66, bold=True, color=NAVY)
    text(s, L + 0.2, 2.65, 6.0, 1.1, T("Fog Detection & Dehazing Evaluation\nfor Cold-Storage Warehouse Robots",
                                      "냉동창고 로봇을 위한\n안개 제거 기반 검출·추적 성능 검증"),
         size=23, bold=True, color=INK, spacing=1.15)
    text(s, L + 0.2, 3.95, 5.9, 1.1, T("Does front-end dehazing really improve detection and tracking in fog, and what does it cost?",
                                      "안개 제거 전처리가 검출과 추적을 실제로 얼마나 개선하는지, 그 대가는 무엇인지 검증했습니다."),
         size=17, color=GREY, spacing=1.3)
    panel(s, 6.75, 0.85, 6.08, 4.35)
    tag(s, 7.0, 1.05, T("Same frame · fog vs. dehazed", "같은 장면 · 안개 vs 안개 제거"))
    px, py, pw, ph = picture(s, FIG_DIR / "cover_hero_fog_vs_dcp.png", 7.0, 1.55, 5.58, 3.15)
    text(s, px, py + ph + 0.08, pw / 2, 0.3, T("Heavy fog (identity)", "짙은 안개 (원본)"), size=13, color=GREY)
    text(s, px + pw / 2 + 0.08, py + ph + 0.08, pw / 2, 0.3, T("DCP + guided filter", "DCP + 가이드 필터"),
         size=13, color=TEAL, bold=True)
    panel(s, L, 5.45, W, 1.45, shadow=False)
    mx = L + 0.3
    for (k, v), cw in zip([(T("MEMBERS", "팀원"), T("Yeonseok Lee · Byeongheon Chae · Seoyeon Kim\nManel · Thomas · Maxence",
                                                   "이연석 · 채병헌 · 김서연\nManel · Thomas · Maxence")),
                           (T("DATE", "날짜"), T("December 14, 2026", "2026년 12월 14일")),
                           ("GITHUB", "imyeonseog/fog-detection-project")],
                          [5.6, 2.6, 3.8]):
        text(s, mx, 5.62, cw - 0.15, 1.2, [[(k, {"size": 12, "bold": True, "color": TEAL})], v],
             size=15, color=INK, spacing=1.25, after=3)
        mx += cw
    footer(s)

    # 2 · Introduction -------------------------------------------------------
    s = page(prs, 2, 1, T("Introduction", "서론"), T("Does Dehazing Help a Warehouse Robot See?", "안개 제거가 로봇의 눈을 밝혀줄까?"),
             T("Keep YOLOv8n fixed, swap only the dehazing front-end, measure detection, tracking and speed.",
               "YOLOv8n은 고정하고 안개 제거 전처리만 바꿔 검출·추적·속도를 비교했습니다."))
    lw = 7.55
    panel(s, L, 1.8, lw, 5.1)
    tag(s, L + 0.3, 2.0, T("Controlled testbed", "통제된 실험 환경"))
    stats = [("8,194", T("RGB-D frame pairs", "RGB-D 프레임 쌍"), T("real cold-storage warehouse, 1280×720 at ~30 fps", "실제 냉동창고 촬영, 1280×720 · 약 30 fps")),
             ("6", T("dehazing front-ends", "안개 제거 조건"), T("identity, CLAHE, DCP, learned CNN, two DCP + CLAHE orders", "원본, CLAHE, DCP, 학습형 CNN, DCP+CLAHE 순서 2종")),
             ("3×", T("repeated evaluation", "반복 평가"), T("seeds 42 / 43 / 44, scene-disjoint split (0% leakage)", "시드 42 / 43 / 44, 장면 단위 분리 (누수 0%)"))]
    for i, (num, head, desc) in enumerate(stats):
        y = 2.55 + i * 1.42
        if i:
            rect(s, L + 0.3, y - 0.16, lw - 0.6, 0.012, LINE)
        text(s, L + 0.3, y, 1.95, 1.0, num, size=44, bold=True, color=TEAL)
        text(s, L + 2.3, y + 0.04, lw - 2.6, 1.15, [[(head, {"bold": True, "size": 18, "color": NAVY})], desc],
             size=15, color=GREY, spacing=1.2, after=3)
    rx, rw = L + lw + 0.25, W - lw - 0.25
    panel(s, rx, 1.8, rw, 5.1)
    tag(s, rx + 0.3, 2.0, T("Two-track scope", "두 가지 트랙"))
    tracks = [(T("Track A · Safety", "Track A · 작업자 안전"), T("Worker detection and tracking at the warehouse entry (S07, COCO).", "창고 입구 작업자 검출·추적 (S07, COCO)")),
              (T("Track B · Cargo", "Track B · 화물"), T("Meat and white icebox detection on held-out shelves (S03, S06).", "테스트 전용 선반의 고기·흰 아이스박스 검출 (S03, S06)"))]
    for i, (h, d) in enumerate(tracks):
        text(s, rx + 0.3, 2.55 + i * 1.3, rw - 0.6, 1.2, [[(h, {"bold": True, "size": 18, "color": NAVY})], d],
             size=15, color=GREY, spacing=1.2, after=4)
    panel(s, rx + 0.3, 5.25, rw - 0.6, 1.4, fill=TEAL_TINT, border=None, shadow=False)
    text(s, rx + 0.5, 5.25, rw - 1.0, 1.4,
         [[(T("Stack", "실행 환경"), {"bold": True, "color": NAVY})],
          "Ubuntu 24.04 · Python 3.11 · PyTorch 2.6 · RTX 4060 8 GB · " + T("11/11 unit tests pass", "단위 테스트 11/11 통과")],
         size=13, color=INK, spacing=1.2, after=2, anchor=MSO_ANCHOR.MIDDLE)

    # 3 · Problem formulation ------------------------------------------------
    s = page(prs, 3, 2, T("Problem Formulation", "문제 정의"), T("Fog Erases What the Robot Needs to See", "안개는 로봇이 봐야 할 것부터 지운다"),
             T("Airlight washes out contrast; white cargo disappears and COCO has no meat or icebox class.",
               "대기광이 대비를 지워 흰 화물이 사라지고, COCO에는 고기·아이스박스 클래스가 없습니다."))
    lw = 5.75
    panel(s, L, 1.8, lw, 4.5)
    qs = [("Q1", T("DETECTION", "검출"), T("How much does dehazing raise mAP?", "안개 제거로 mAP가 얼마나 오를까?")),
          ("Q2", T("TRACKING & DOMAIN", "추적 · 도메인"), T("Do tracking and a learned model hold up in an unseen zone?", "처음 보는 구역에서도 추적과 학습 모델이 버틸까?")),
          ("Q3", T("TRADE-OFFS", "트레이드오프"), T("Does higher PSNR mean higher mAP? What about clear air?", "PSNR이 높으면 mAP도 높을까? 맑은 날은?"))]
    for i, (q, h, d) in enumerate(qs):
        y = 2.0 + i * 1.4
        panel(s, L + 0.22, y, lw - 0.44, 1.22)
        text(s, L + 0.42, y, 0.7, 1.22, q, size=22, bold=True, color=TEAL, anchor=MSO_ANCHOR.MIDDLE)
        text(s, L + 1.2, y, lw - 1.6, 1.22, [[(h, {"bold": True, "size": 12, "color": NAVY})], d],
             size=15, color=INK, spacing=1.15, after=3, anchor=MSO_ANCHOR.MIDDLE)
    rx, rw = L + lw + 0.25, W - lw - 0.25
    panel(s, rx, 1.8, rw, 4.5)
    tag(s, rx + 0.3, 2.0, T("Heavy fog · scene_01 meat", "짙은 안개 · scene_01 고기"))
    picture(s, FIG_DIR / "custom_meat_s01_fog_levels.png", rx + 0.3, 2.45, rw - 0.6, 3.2)
    text(s, rx + 0.3, 5.75, rw - 0.6, 0.45, T("Fine-tuned detector: 13/13 boxes in clear air → 5/13 in heavy fog (−62%).",
                                             "파인튜닝 검출기: 맑을 때 13/13 → 짙은 안개 5/13 (−62%)"),
         size=13, color=GREY)
    panel(s, L, 6.42, W, 0.56, fill=TEAL_TINT, border=None, shadow=False, radius=0.1)
    text(s, L + 0.25, 6.42, W - 0.5, 0.56,
         [[("I(x) = J(x)·t(x) + A·(1 − t(x))", {"bold": True}),
           T("    •    White icebox AP@50 ", "    •    흰 아이스박스 AP@50 "), ("73.1% → 14.3%", {"bold": True, "color": ORANGE}),
           T("    •    COCO zero-shot meat / icebox ", "    •    COCO 고기·아이스박스 "), ("0%", {"bold": True, "color": ORANGE})]],
         size=15, color=INK, anchor=MSO_ANCHOR.MIDDLE)

    # 4 · Methodology 1/3 ----------------------------------------------------
    s = page(prs, 4, 3, T("Methodology  1/3", "방법론  1/3"), T("Controlled Defog → Detection → Tracking", "통제된 안개 제거 → 검출 → 추적"),
             T("One fixed detector, swappable dehazers, scene-disjoint split, three repeated runs.",
               "검출기는 고정, 전처리만 교체, 장면 단위 분리, 3회 반복 평가."))
    lw = 6.35
    panel(s, L, 1.8, lw, 5.1)
    ix, iw = L + 0.25, lw - 0.5

    def box(x, y, w, h, lines, fill=RGBColor(0xEE, 0xF2, 0xF6)):
        panel(s, x, y, w, h, fill=fill, border=LINE, shadow=False, radius=0.1)
        text(s, x + 0.15, y, w - 0.3, h, lines, size=15, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE, spacing=1.1)

    def arrow(y):
        text(s, ix, y, iw, 0.3, "↓", size=16, bold=True, color=TEAL, align=PP_ALIGN.CENTER)

    box(ix, 1.98, iw, 0.62, [[T("RGB-D input", "RGB-D 입력"), (T("  ·  heavy fog + depth", "  ·  짙은 안개 + 깊이"), {"bold": False, "color": INK, "size": 14})]])
    arrow(2.62)
    names = [(T("Identity", "원본"), T("baseline", "기준선")), ("CLAHE", T("contrast", "대비 향상")), ("DCP", T("physics prior", "물리 기반")),
             (T("Learned", "학습형"), "ResDehaze"), ("DCP → CLAHE", T("serial", "직렬")), ("CLAHE → DCP", T("serial", "직렬"))]
    cw = (iw - 0.2) / 3
    for k, (n, d) in enumerate(names):
        cx = ix + (k % 3) * (cw + 0.1); cy = 2.95 + (k // 3) * 0.78
        panel(s, cx, cy, cw, 0.68, fill=TEAL_TINT, border=None, shadow=False, radius=0.1)
        text(s, cx, cy, cw, 0.68, [[(n, {"bold": True, "color": TEAL, "size": 14})], d],
             size=12, color=GREY, align=PP_ALIGN.CENTER, spacing=1.05, anchor=MSO_ANCHOR.MIDDLE)
    arrow(4.5)
    box(ix + 0.5, 4.82, iw - 1.0, 0.58, [[T("YOLOv8n  ·  fixed weights", "YOLOv8n  ·  가중치 고정")]])
    arrow(5.42)
    half = (iw - 0.15) / 2
    box(ix, 5.75, half, 0.95, [[T("Detection", "검출")], [("mAP@50 / 50:95", {"bold": False, "size": 13, "color": INK})]], fill=WHITE)
    box(ix + half + 0.15, 5.75, half, 0.95, [["SORT / ByteTrack"], [("MOTA / IDF1 / HOTA", {"bold": False, "size": 13, "color": INK})]], fill=WHITE)
    rx, rw = L + lw + 0.25, W - lw - 0.25
    panel(s, rx, 1.8, rw, 5.1)
    tag(s, rx + 0.3, 2.0, T("Scene-disjoint split · 0% leakage", "장면 단위 분리 · 누수 0%"))
    rows = [["S01, S02", T("Static meat", "정지 고기"), "2,123", T("Train", "학습")],
            ["S04, S05", T("Meat / icebox", "고기·아이스박스"), "2,119", T("Train", "학습")],
            ["S03", T("Moving meat", "이동 고기"), "934", T("Test · B", "테스트 · B")],
            ["S06", T("White icebox", "흰 아이스박스"), "992", T("Test · B", "테스트 · B")],
            ["S07", T("Worker entry", "작업자 진입"), "860", T("Test · A", "테스트 · A")]]
    table(s, rx + 0.25, 2.55, [1.15, 1.85, 0.9, rw - 0.5 - 3.9], 0.48,
          [T("SCENE", "장면"), T("CONTENT", "내용"), T("FRAMES", "프레임"), T("ROLE", "용도")], rows,
          size=15, hl_rows={2, 3, 4}, left_cols={0, 1, 3})
    panel(s, rx + 0.25, 5.6, rw - 0.5, 1.1, fill=TEAL_TINT, border=None, shadow=False, radius=0.1)
    text(s, rx + 0.45, 5.6, rw - 0.9, 1.1,
         T("Train and test never share a scene. Every seed's COCO JSON and SHA-256 hash is in results/.",
           "학습과 테스트는 장면을 공유하지 않습니다. 시드별 COCO JSON과 SHA-256 해시는 results/에 있습니다."),
         size=14, color=INK, spacing=1.2, anchor=MSO_ANCHOR.MIDDLE)

    # 5 · Methodology 2/3 ----------------------------------------------------
    s = page(prs, 5, 3, T("Methodology  2/3", "방법론  2/3"), T("Six Dehazing Conditions", "안개 제거 6가지 조건"),
             T("Four core front-ends plus the serial DCP + CLAHE orders added after midterm feedback.",
               "기본 4종에 중간발표 피드백으로 DCP + CLAHE 직렬 조합 2종을 추가했습니다."))
    lw = 6.9
    panel(s, L, 1.8, lw, 5.1)
    tag(s, L + 0.3, 2.0, T("S07 visual check", "S07 시각 비교"))
    picture(s, compact_figure(FIG_DIR / "fig1_defog_comparison.png"), L + 0.25, 2.45, lw - 0.5, 3.4)
    text(s, L + 0.3, 5.95, lw - 0.6, 0.85, T("No guided filter (top right) leaves halos. Learned gets the best PSNR here (21.6 dB).",
                                            "가이드 필터가 없으면(우상단) 후광이 생깁니다. 이 장면의 PSNR 1위는 학습형(21.6 dB)."),
         size=13, color=GREY, spacing=1.2)
    rx, rw = L + lw + 0.25, W - lw - 0.25
    panel(s, rx, 1.8, rw, 5.1)
    items = [(T("Identity", "원본 (identity)"), T("raw frames · 150–203 FPS", "무처리 · 150–203 FPS"), NAVY),
             ("CLAHE", T("local contrast · 30–57 FPS", "국소 대비 향상 · 30–57 FPS"), NAVY),
             (T("DCP + guided filter", "DCP + 가이드 필터"), T("physics prior, no halo · ~9 FPS", "물리 기반, 후광 제거 · 약 9 FPS"), NAVY),
             ("ResidualDehazeNet", T("85K-param CNN · 10–17 FPS", "85K 파라미터 CNN · 10–17 FPS"), NAVY),
             ("DCP → CLAHE", T("dehaze, then brighten shadows", "안개 제거 후 어두운 영역 복원"), TEAL),
             ("CLAHE → DCP", T("contrast first, filter last", "대비 먼저, 필터는 마지막"), TEAL)]
    y = 1.95
    for k, (n, d, col) in enumerate(items):
        if k == 4:
            tag(s, rx + 0.3, y + 0.02, T("Midterm feedback", "중간발표 피드백"))
            y += 0.45
        text(s, rx + 0.3, y, rw - 0.6, 0.6, [[(n, {"bold": True, "color": col, "size": 16})], d],
             size=13, color=GREY, spacing=1.05, after=1)
        y += 0.58
    panel(s, rx + 0.25, 5.88, rw - 0.5, 0.88, fill=TEAL_TINT, border=None, shadow=False, radius=0.1)
    text(s, rx + 0.4, 5.88, rw - 0.8, 0.88,
         [[(T("vs. AOD-Net: ", "AOD-Net 대비: "), {"bold": True, "color": NAVY}),
           T("PSNR 21.46 vs 20.11 dB · +6.6 pp", "PSNR 21.46 vs 20.11 dB · +6.6 pp")]],
         size=13, color=INK, spacing=1.15, anchor=MSO_ANCHOR.MIDDLE)

    # 6 · Methodology 3/3 ----------------------------------------------------
    s = page(prs, 6, 3, T("Methodology  3/3", "방법론  3/3"), T("Two Ways to Grow the Labels", "라벨 데이터를 늘리는 두 가지 방법"),
             T("In-domain warehouse frames vs. open-license web images, both visually audited.",
               "같은 창고의 추가 프레임 vs 공개 라이선스 웹 이미지, 둘 다 눈으로 검수했습니다."))
    cards = [(T("Baseline v1", "기준 v1"), "120",
              [T("Train scenes S01, S02, S04, S05", "학습 장면 S01, S02, S04, S05"), T("Classes: meat, icebox, person", "클래스: 고기, 아이스박스, 사람"),
               T("Test: 100 held-out frames", "테스트: 분리된 100장")], False),
             (T("Dir 1 · v2_orig", "방향 1 · v2_orig"), "302",
              [T("+200 frames from train scenes", "학습 장면에서 200장 추가"), T("Audit removed 18 empty frames", "검수로 빈 프레임 18장 제거"),
               T("+182 frames, 1,222 boxes", "최종 +182장, 박스 1,222개")], True),
             (T("Dir 1+2 · + web", "방향 1+2 · + 웹"), "341",
              [T("Wikimedia, CC0 / PD / CC-BY", "Wikimedia, CC0 / PD / CC-BY"), T("Audit purged 121 off-topic photos", "무관한 사진 121장 폐기"),
               T("+39 images (23 meat, 16 icebox)", "+39장 (고기 23, 아이스박스 16)")], False)]
    cw = (W - 0.5) / 3
    for i, (h, num, bullets, star) in enumerate(cards):
        x = L + i * (cw + 0.25)
        panel(s, x, 1.8, cw, 3.9, border=TEAL if star else LINE)
        tag(s, x + 0.3, 2.0, h)
        text(s, x + 0.3, 2.5, cw - 0.6, 0.95, [[(num, {"size": 48, "bold": True, "color": TEAL if star else NAVY}),
                                              (T("  train images", "  장 (학습)"), {"size": 15, "color": GREY})]], size=15)
        text(s, x + 0.3, 3.6, cw - 0.5, 2.0, [[("•  ", {"color": TEAL, "bold": True}), b] for b in bullets],
             size=15, color=INK, spacing=1.15, after=8)
    panel(s, L, 5.9, W, 1.0, fill=TEAL_TINT, border=None, shadow=False, radius=0.12)
    text(s, L + 0.3, 5.9, W - 0.6, 1.0,
         [[(T("Same recipe for all three  ", "세 모델 모두 같은 조건  "), {"bold": True, "color": TEAL}),
           T("40 epochs · imgsz 640 · seed 42 · same 100 held-out frames · fog & clear × 4 dehazers × 3 repeats",
             "40 epoch · imgsz 640 · seed 42 · 같은 테스트 100장 · 안개/맑음 × 전처리 4종 × 3회 반복")]],
         size=15, color=INK, spacing=1.2, anchor=MSO_ANCHOR.MIDDLE)

    # 7 · Verification 1/3 ---------------------------------------------------
    s = page(prs, 7, 4, T("Verification  1/3", "검증  1/3"), T("Order Matters: CLAHE → DCP Tracks Best", "순서가 중요하다: 추적은 CLAHE → DCP가 1위"),
             T("Heavy fog, six conditions, mean of 3 seeds.", "짙은 안개, 6가지 조건, 3회 반복 평균."))
    lw = 4.75
    panel(s, L, 1.8, lw, 3.5)
    text(s, L + 0.3, 1.98, lw - 0.6, 0.35, T("HOTA CHANGE vs IDENTITY (pp)", "원본 대비 HOTA 변화 (pp)"), size=13, bold=True, color=NAVY)
    hbars(s, L + 0.25, 2.45, [("CLAHE", 2.0, False), ("DCP", 6.4, False), ("DCP → CLAHE", 1.8, False),
                              ("CLAHE → DCP", 8.8, True), (T("Learned", "학습형"), -4.3, False)], scale=0.14, label_w=1.75, neg_room=0.95)
    rx, rw = L + lw + 0.25, W - lw - 0.25
    panel(s, rx, 1.8, rw, 3.5)
    rows = [[T("Identity", "원본"), "14.8", "44.4", "48.9", "14.6", "15.2", "203.5"],
            ["CLAHE", "17.0", "50.9", "50.9", "36.1", "16.3", "56.8"],
            ["DCP", "22.9", "53.8", "55.3", "53.2", "12.3", "8.7"],
            ["DCP → CLAHE", "19.0", "42.3", "50.7", "54.4", "15.6", "9.7"],
            ["CLAHE → DCP", "23.1", "54.5", "57.7", "54.3", "13.2", "9.9"],
            [T("Learned", "학습형"), "17.6", "52.7", "44.6", "52.3", "21.3", "16.7"]]
    tw = rw - 0.5
    table(s, rx + 0.25, 1.98, [1.7] + [(tw - 1.7) / 6] * 6, 0.43,
          [T("METHOD", "조건"), "TRACK A", T("PERSON", "사람"), "HOTA", T("ICEBOX", "박스"), "PSNR*", "FPS"], rows,
          size=15, hl_rows={4}, bold_cells={(3, 4), (5, 5), (0, 6)})
    text(s, rx + 0.25, 1.98 + 0.43 * 7 + 0.05, tw, 0.3,
         T("mAP/AP@50 (%) · *PSNR dB on Track B · bold = best", "mAP/AP@50 (%) · *PSNR은 Track B 기준(dB) · 굵게 = 열 최고"),
         size=11, color=GREY, align=PP_ALIGN.RIGHT)
    panel(s, L, 5.48, W, 1.45, fill=TEAL_TINT, border=None, shadow=False)
    finds = [("57.7% HOTA", T("CLAHE → DCP: #1 tracking, Track A 23.1%", "CLAHE → DCP: 추적 1위, Track A 23.1%"), NAVY),
             (T("54.4% icebox", "아이스박스 54.4%"), T("DCP → CLAHE: #1 white icebox (+39.8 pp)", "DCP → CLAHE: 흰 아이스박스 1위 (+39.8 pp)"), NAVY),
             ("PSNR ≠ mAP", T("best PSNR (Learned) ≠ best detection", "PSNR 1위(학습형) ≠ 검출 1위"), NAVY),
             ("−10.6 pp", T("clear air, always-on: 61.3% → 50.7%", "맑은 날 상시 적용 시 61.3% → 50.7%"), ORANGE)]
    fw = (W - 0.5) / 4
    for i, (h, d, col) in enumerate(finds):
        text(s, L + 0.3 + i * fw, 5.6, fw - 0.2, 1.25, [[(h, {"bold": True, "size": 19, "color": col})], d],
             size=14, color=INK, spacing=1.15, after=4)

    # 8 · Verification 2/3 ---------------------------------------------------
    s = page(prs, 8, 4, T("Verification  2/3", "검증  2/3"), T("In-Domain Labels Beat Web Images", "같은 창고 데이터가 웹 이미지보다 낫다"),
             T("Same 100 held-out frames (S03 + S06), 40 epochs, heavy fog unless noted.",
               "같은 테스트 100장(S03 + S06), 40 epoch, 별도 표기 외에는 짙은 안개."))
    panel(s, L, 1.8, W, 4.0)
    picture(s, FIG_DIR / "fig_labeling_twotrack_comparison.png", L + 0.2, 1.9, W - 0.4, 3.8)
    cw = (W - 0.25) / 2
    panel(s, L, 5.95, cw, 1.0, fill=TEAL_TINT, border=None, shadow=False)
    text(s, L + 0.3, 5.95, cw - 0.5, 1.0,
         [[(T("In-domain wins every condition. ", "같은 창고 데이터가 전 조건 1위. "), {"bold": True, "color": TEAL}),
           T("DCP 50.3% (first above 50%), icebox 56.1%.", "DCP 50.3% (첫 50% 돌파), 아이스박스 56.1%.")]],
         size=15, color=INK, spacing=1.2, anchor=MSO_ANCHOR.MIDDLE)
    panel(s, L + cw + 0.25, 5.95, cw, 1.0, shadow=False)
    text(s, L + cw + 0.55, 5.95, cw - 0.5, 1.0,
         [[(T("Web images help meat only. ", "웹 이미지는 고기에만 효과. "), {"bold": True, "color": NAVY}),
           T("Meat up in all 4, icebox down.", "고기는 4조건 모두 상승, 아이스박스는 하락.")]],
         size=15, color=INK, spacing=1.2, anchor=MSO_ANCHOR.MIDDLE)

    # 9 · Verification 3/3 ---------------------------------------------------
    s = page(prs, 9, 4, T("Verification  3/3", "검증  3/3"), T("Dehaze Only When It Is Foggy", "안개가 짙을 때만 켜라"),
             T("Embedded 4-way videos: identity · CLAHE · DCP · DCP → CLAHE.",
               "4분할 결과 영상: 원본 · CLAHE · DCP · DCP → CLAHE"))
    vw = (W - 0.25) / 2
    for i, (vid, poster, label, cap) in enumerate([
        ("demo_s07_person_tracking_4way.mp4", "video_poster_s07.jpg", T("Video 1 · S07 worker", "영상 1 · S07 작업자"),
         T("Raw fog hides the worker; dehazed panels track him.", "원본은 작업자가 안 보이고, 전처리 후에는 계속 추적됩니다.")),
        ("demo_warehouse_meat_icebox_4way.mp4", "video_poster_warehouse.jpg", T("Video 2 · S03 / S06 cargo", "영상 2 · S03 / S06 화물"),
         T("DCP → CLAHE brings back the white iceboxes.", "DCP → CLAHE에서 흰 아이스박스가 다시 잡힙니다.")),
    ]):
        x = L + i * (vw + 0.25)
        panel(s, x, 1.8, vw, 3.95)
        tag(s, x + 0.3, 1.97, label)
        mh = 2.75; mw = mh * 16 / 9
        s.shapes.add_movie(str(VID_DIR / vid), Inches(x + (vw - mw) / 2), Inches(2.45), width=Inches(mw), height=Inches(mh),
                           poster_frame_image=str(FIG_DIR / poster), mime_type="video/mp4")
        text(s, x + 0.3, 5.28, vw - 0.6, 0.4, cap, size=14, color=GREY)
    panel(s, L, 5.88, W, 1.12, fill=TEAL_TINT, border=None, shadow=False)
    cw = (W - 0.5) / 2
    text(s, L + 0.3, 5.88, 3.6, 1.12, [[(T("Clear air → bypass", "맑은 날 → 끄기"), {"bold": True, "color": NAVY, "size": 18})],
                                         T("identity, 150–200 FPS, no penalty", "원본 그대로, 150–200 FPS, 손해 없음")],
         size=15, color=INK, spacing=1.15, after=2, anchor=MSO_ANCHOR.MIDDLE)
    text(s, L + 4.1, 5.88, W - 4.4, 1.12, [[(T("Heavy fog → switch on", "짙은 안개 → 켜기"), {"bold": True, "color": TEAL, "size": 18})],
                                        T("tracking: CLAHE → DCP (57.7%) · cargo: DCP → CLAHE (54.4%) or Learned (49.3%)",
                                          "추적: CLAHE → DCP (57.7%) · 화물: DCP → CLAHE (54.4%) 또는 학습형 (49.3%)")],
         size=15, color=INK, spacing=1.15, after=2, anchor=MSO_ANCHOR.MIDDLE)

    out = OUT[LANG]
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    print(f"Generated PPTX: {out} ({out.stat().st_size / 1048576:.2f} MB, {len(prs.slides)} slides)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "ko", "both"], default="both")
    args = ap.parse_args()
    for lang in (["en", "ko"] if args.lang == "both" else [args.lang]):
        LANG = lang
        build()
