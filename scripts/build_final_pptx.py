#!/usr/bin/env python3
"""Build a concise, high-impact academic/engineering Final Presentation (.pptx)
for Perception Team 1 (FogDet — Robot Vision & AI Perception).

Clean seminar-talk design:
  - White canvas, ink + muted grey + one deep blue accent (#1E40AF).
  - Concise, presenter-friendly phrases (no dense prose walls); 100% real data & failure analysis.
  - Distinct purpose-built layout on every slide; LaTeX booktabs tables; zero decorative cards.

Output:
  deliverables/final_submission/01_발표자료.pptx
"""

from __future__ import annotations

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
OUT_PPTX = ROOT / "deliverables" / "final_submission" / "01_발표자료.pptx"

WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x11, 0x18, 0x27)
BODY = RGBColor(0x37, 0x41, 0x51)
GREY = RGBColor(0x6B, 0x72, 0x80)
RULE = RGBColor(0xD1, 0xD5, 0xDB)
SUBTLE = RGBColor(0xF8, 0xFA, 0xFC)
ACCENT = RGBColor(0x1E, 0x40, 0xAF)
ACCENT_BG = RGBColor(0xEF, 0xF4, 0xFF)

FONT_SCALE = 1.12
FONT = "Arial"
TOTAL = 9
LEFT = 0.70
WIDTH = 13.333 - 2 * LEFT


def _flat(shape):
    spPr = shape._element.spPr
    if spPr.find(qn("a:effectLst")) is None:
        etree.SubElement(spPr, qn("a:effectLst"))
    return shape


def rect(slide, x, y, w, h, fill, border=None, border_pt=0.75):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if border is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = border
        s.line.width = Pt(border_pt)
    return _flat(s)


def text(
    slide, x, y, w, h, paragraphs, size=13.5, color=BODY, bold=False,
    align=PP_ALIGN.LEFT, spacing=1.24, after=5, anchor=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    if isinstance(paragraphs, str):
        paragraphs = [paragraphs]
    for i, para in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(after)
        runs = para if isinstance(para, list) else [para]
        for run in runs:
            t, opt = (run, {}) if isinstance(run, str) else run
            r = p.add_run()
            r.text = t
            r.font.name = FONT
            r.font.size = Pt(round(opt.get("size", size) * FONT_SCALE * 2) / 2)
            r.font.bold = opt.get("bold", bold)
            r.font.color.rgb = opt.get("color", color)
    return tb


def picture(slide, path: Path, x, y, max_w, max_h, align="left"):
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    px = x if align == "left" else x + (max_w - w) / 2.0
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(y), width=Inches(w), height=Inches(h))
    return pic, w, h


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


SECTION_NO = {"Introduction": 1, "Problem Formulation": 2, "Methodology": 3, "Verification": 4}


def page(prs, number: int, section: str, title: str, part: str = ""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE

    sec_label = f"{SECTION_NO[section]}. {section.upper()}" + (f"  ({part})" if part else "")
    text(s, LEFT, 0.34, 8.0, 0.25, sec_label, size=12, color=ACCENT, bold=True, after=0)
    text(s, 13.333 - LEFT - 4.0, 0.34, 4.0, 0.25, "FogDet · Perception Team 1", size=11.5, color=GREY, align=PP_ALIGN.RIGHT, after=0)
    rect(s, LEFT, 0.62, WIDTH, 0.015, RULE)

    text(s, LEFT, 0.72, WIDTH, 0.56, title, size=26, color=INK, bold=True, after=0)

    rect(s, LEFT, 7.00, WIDTH, 0.01, RULE)
    text(s, LEFT, 7.06, 9.0, 0.24, "Robot Vision & AI Perception · Final Presentation (December 14, 2026)", size=11, color=GREY, after=0)
    text(s, 13.333 - LEFT - 1.2, 7.06, 1.2, 0.24, f"{number} / {TOTAL}", size=11.5, color=INK, bold=True, align=PP_ALIGN.RIGHT, after=0)
    return s


def booktabs_table(
    slide, x, y, col_widths, row_h, headers, rows, size=12,
    bold_cells=frozenset(), accent_rows=frozenset(), left_cols=frozenset({0}),
):
    n_rows = len(rows) + 1
    total_w = sum(col_widths)
    shape = slide.shapes.add_table(n_rows, len(headers), Inches(x), Inches(y), Inches(total_w), Inches(row_h * n_rows))
    tbl = shape.table
    tblPr = tbl._tbl.tblPr
    for flag in ("firstRow", "bandRow"):
        tblPr.set(flag, "0")
    style = tblPr.find(qn("a:tableStyleId"))
    if style is None:
        style = etree.SubElement(tblPr, qn("a:tableStyleId"))
    style.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"

    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)
    for i in range(n_rows):
        tbl.rows[i].height = Inches(row_h)

    def set_cell(i, j, val, is_bold, col, bg=None):
        cell = tbl.cell(i, j)
        if bg is None:
            cell.fill.background()
        else:
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = cell.margin_right = Inches(0.08)
        cell.margin_top = cell.margin_bottom = 0
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.RIGHT
        r = p.add_run()
        r.text = val
        r.font.name = FONT
        r.font.size = Pt(round((size if i > 0 else size - 2) * FONT_SCALE * 2) / 2)
        r.font.bold = is_bold
        r.font.color.rgb = col

    for j, h in enumerate(headers):
        set_cell(0, j, h, True, INK)
    for i, row in enumerate(rows, start=1):
        is_acc = (i - 1) in accent_rows
        for j, val in enumerate(row):
            is_b = is_acc or (i - 1, j) in bold_cells or j == 0
            col = ACCENT if (is_acc or (i - 1, j) in bold_cells) else (INK if j == 0 else BODY)
            set_cell(i, j, val, is_b, col, ACCENT_BG if is_acc else None)

    rect(slide, x, y, total_w, 0.025, INK)
    rect(slide, x, y + row_h - 0.008, total_w, 0.018, INK)
    for i in range(2, n_rows):
        rect(slide, x, y + row_h * i - 0.004, total_w, 0.008, RULE)
    rect(slide, x, y + row_h * n_rows - 0.012, total_w, 0.025, INK)
    return shape


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # =========================================================================
    # SLIDE 1 · COVER
    # =========================================================================
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE

    rect(s, 0.0, 0.0, 13.333, 0.14, ACCENT)
    text(s, LEFT, 0.72, 11.9, 0.30,
         "ROBOT VISION & AI PERCEPTION  ·  FINAL PRESENTATION",
         size=11, color=ACCENT, bold=True, after=0)

    text(s, LEFT, 1.35, 6.2, 1.95,
         "FogDet: Controlled Evaluation\nof Front-End Dehazing for\nCold-Storage Robot Perception",
         size=25, color=INK, bold=True, spacing=1.20, after=0)
    rect(s, LEFT, 3.52, 2.0, 0.03, ACCENT)
    text(s, LEFT, 3.76, 6.0, 0.85,
         "Fixed YOLOv8n · 6 Dehazing Front-Ends · 8,194 RGB-D Warehouse Frames",
         size=17, color=BODY, spacing=1.30, after=0)

    rect(s, LEFT, 5.05, 6.0, 0.015, RULE)
    text(s, LEFT, 5.15, 6.2, 1.8, [
        [("Team:  ", {"bold": True, "color": INK}), "Perception Team 1"],
        [("Members:  ", {"bold": True, "color": INK}), "Yeonseok Lee, Byeongheon Chae, Seoyeon Kim, Manel, Thomas, Maxence"],
        [("Date:  ", {"bold": True, "color": INK}), "December 14, 2026"],
        [("GitHub:  ", {"bold": True, "color": INK}), "github.com/imyeonseog/fog-detection-project"],
    ], size=14, color=BODY, spacing=1.25, after=4)

    _, hw, hh = picture(s, FIG_DIR / "cover_hero_fog_vs_dcp.png", 7.15, 1.42, 5.48, 4.10)
    rect(s, 7.15, 1.42 + hh + 0.12, hw, 0.012, RULE)
    text(s, 7.15, 1.42 + hh + 0.20, hw, 0.55,
         "S07 cold-storage sequence: Raw heavy fog (left) vs. DCP + Guided Filter (right).",
         size=13, color=GREY, after=0)

    # =========================================================================
    # SLIDE 2 · 1. INTRODUCTION
    # =========================================================================
    s = page(prs, 2, "Introduction", "Motivation and Controlled Evaluation Scope")

    text(s, LEFT, 1.58, 5.60, 4.90, [
        [("Goal", {"bold": True, "size": 18, "color": INK})],
        "Fix YOLOv8n, swap only the dehazer\n(6 methods), measure mAP, HOTA and FPS.",
        [("Dataset & Two Tracks", {"bold": True, "size": 18, "color": INK})],
        [("• Base Data: ", {"bold": True, "color": INK}), "8,194 RGB-D pairs (S01–S07)."],
        [("• Track A (Safety): ", {"bold": True, "color": INK}), "Worker MOT & depth (S07)."],
        [("• Track B (Cargo): ", {"bold": True, "color": INK}), "Meat & white icebox (S03, S06)."],
        [("Setup", {"bold": True, "size": 18, "color": INK})],
        "RTX 4060 · PyTorch 2.6 · 3 seeds · 11/11 tests",
    ], size=16, color=BODY, spacing=1.2, after=7)

    _, iw, ih = picture(s, FIG_DIR / "fig2_detection_comparison.png", 6.60, 1.55, 6.03, 4.2)
    rect(s, 6.60, 1.55 + ih + 0.10, iw, 0.012, RULE)
    text(s, 6.60, 1.55 + ih + 0.18, iw, 0.65,
         "Figure 1. Same S07 heavy-fog frame: raw fog misses the worker (0 dets); dehazing recovers him.",
         size=13, color=GREY, spacing=1.25, after=0)

    # =========================================================================
    # SLIDE 3 · 2. PROBLEM FORMULATION
    # =========================================================================
    s = page(prs, 3, "Problem Formulation", "Fog Physics, White-Object Collapse, and Research Questions")

    _, iw, ih = picture(s, FIG_DIR / "custom_meat_s01_fog_levels.png", LEFT, 1.52, 6.6, 4.4)
    rect(s, LEFT, 1.52 + ih + 0.10, iw, 0.012, RULE)
    text(s, LEFT, 1.52 + ih + 0.18, iw, 0.55,
         "Figure 2. Fine-tuned meat detector on S01: 13/13 (clear) → 5/13 (heavy fog).",
         size=13, color=GREY, after=0)

    rx = 7.65
    rw = 13.333 - LEFT - rx
    text(s, rx, 1.52, rw, 5.30, [
        [("Scattering Model", {"bold": True, "size": 18, "color": INK})],
        [("I(x) = J(x)·t(x) + A·(1 − t(x))", {"bold": True, "size": 18, "color": ACCENT})],
        [("Why Perception Fails", {"bold": True, "size": 18, "color": INK})],
        [("• White icebox: ", {"bold": True, "color": INK}), "AP@50 73.1% → 14.3%"],
        [("• COCO gap: ", {"bold": True, "color": INK}), "0% on meat / icebox"],
        [("• Depth holes: ", {"bold": True, "color": INK}), "41–53% missing"],
        [("Research Questions", {"bold": True, "size": 18, "color": INK})],
        "RQ1. Does dehazing raise mAP?",
        "RQ2. Does tracking survive domain shift?",
        "RQ3. PSNR vs. mAP? Clear-air cost?",
    ], size=16, color=BODY, spacing=1.2, after=7)

    # =========================================================================
    # SLIDE 4 · 3. METHODOLOGY (1/3)
    # =========================================================================
    s = page(prs, 4, "Methodology", "Modular Pipeline Architecture and Scene-Disjoint Data Split", "1 / 3")

    stages = [
        ("1. RGB-D Input", "1280×720 (~30 fps)\nHeavy fog + depth"),
        ("2. Defog (6)", "Unified BGR uint8 I/O\nSingle + DCP/CLAHE"),
        ("3. Fixed YOLOv8n", "conf = 0.25 fixed\nSORT / ByteTrack MOT"),
        ("4. 3-Repeat Eval", "Seeds 42, 43, 44\nmAP · HOTA · FPS"),
    ]
    bw, gap = 2.74, 0.32
    for i, (st_h, st_b) in enumerate(stages):
        sx = LEFT + i * (bw + gap)
        rect(s, sx, 1.45, bw, 1.25, SUBTLE if i != 1 else ACCENT_BG, border=ACCENT if i == 1 else RULE, border_pt=1.0)
        text(s, sx + 0.16, 1.55, bw - 0.32, 1.1, [
            [(st_h, {"bold": True, "size": 15.5, "color": ACCENT if i == 1 else INK})],
            st_b,
        ], size=13.5, color=BODY, spacing=1.15, after=4)
        if i < 3:
            text(s, sx + bw, 1.90, gap, 0.35, "→", size=16, color=INK, bold=True, align=PP_ALIGN.CENTER, after=0)

    headers_s4 = ["Scene", "Code", "Scenario", "Frames", "Valid Depth", "Split & Role"]
    rows_s4 = [
        ["scene_01", "S01", "Multi-meat, static", "1,054", "47.9%", "Train only (Defog + Track B)"],
        ["scene_02", "S02", "Single-meat, static", "1,069", "56.5%", "Train only (Defog + Track B)"],
        ["scene_04", "S04", "Multi-meat, moving", "1,062", "48.6%", "Train only (Defog + Track B)"],
        ["scene_05", "S05", "White icebox, static", "1,057", "47.3%", "Train only (Defog + Track B)"],
        ["scene_03", "S03", "Single-meat, moving", "934", "58.4%", "Held-out Test (Track B, 0% leak)"],
        ["scene_06", "S06", "White icebox, moving", "992", "49.2%", "Held-out Test (Track B, 0% leak)"],
        ["scene_10", "S07", "Warehouse entry (30s)", "860", "55.1%", "Held-out Test (Track A MOT)"],
    ]
    booktabs_table(
        s, LEFT, 2.92, [1.3, 0.8, 2.85, 1.05, 1.5, 4.43], 0.44,
        headers_s4, rows_s4, size=14, accent_rows={4, 5, 6}, left_cols={0, 1, 2, 5},
    )

    text(s, LEFT, 6.56, WIDTH, 0.38,
         "Strict scene-level split (0% leakage). Per-seed COCO JSONs & SHA-256 hashes in results/.",
         size=13, color=GREY, after=0)

    # =========================================================================
    # SLIDE 5 · 3. METHODOLOGY (2/3)
    # =========================================================================
    s = page(prs, 5, "Methodology", "Dehazing Front-Ends and Serial DCP + CLAHE Order Design", "2 / 3")

    _, iw, ih = picture(s, compact_figure(FIG_DIR / "fig1_defog_comparison.png"), LEFT, 1.50, 6.45, 4.65)
    rect(s, LEFT, 1.50 + ih + 0.10, iw, 0.012, RULE)
    text(s, LEFT, 1.50 + ih + 0.18, iw, 0.55,
         "Figure 3. No Guided Filter → halos (top-right). Learned has the best PSNR (21.6 dB).",
         size=13, color=GREY, after=0)

    rx = 7.45
    rw = 13.333 - LEFT - rx
    text(s, rx, 1.52, rw, 5.30, [
        [("Baseline Methods (4)", {"bold": True, "size": 18, "color": INK})],
        [("• identity: ", {"bold": True, "color": INK}), "raw fog, 150–203 FPS"],
        [("• CLAHE: ", {"bold": True, "color": INK}), "local contrast, 30–57 FPS"],
        [("• DCP + Guided Filter: ", {"bold": True, "color": INK}), "physics prior, ~9 FPS"],
        [("• ResidualDehazeNet: ", {"bold": True, "color": INK}), "85K CNN, +6.6 pp vs AOD-Net"],
        [("Midterm Feedback: Serial Combos", {"bold": True, "size": 18, "color": ACCENT})],
        [("• DCP → CLAHE: ", {"bold": True, "color": INK}), "lift dark shadows (+55% luma)"],
        [("• CLAHE → DCP: ", {"bold": True, "color": INK}), "filter last, less noise"],
    ], size=16, color=BODY, spacing=1.2, after=9)

    # =========================================================================
    # SLIDE 6 · 3. METHODOLOGY (3/3)
    # =========================================================================
    s = page(prs, 6, "Methodology", "Track B Dataset Expansion: In-Domain vs. Web Images", "3 / 3")

    headers_s6 = ["Training Set", "Images", "Added Source", "Boxes"]
    rows_s6 = [
        ["Baseline", "120", "Train scenes S01, S02, S04, S05", "697"],
        ["+ Our frames", "302", "+182 extra Train-scene frames", "+1,222"],
        ["+ Web images", "341", "+39 Wikimedia (CC0/PD/CC-BY)", "+69"],
    ]
    booktabs_table(
        s, LEFT, 1.55, [2.0, 0.85, 3.6, 1.15], 0.62,
        headers_s6, rows_s6, size=14, accent_rows={1}, left_cols={0, 2},
    )

    text(s, LEFT, 4.25, 7.45, 2.5, [
        [("Controlled 40-Epoch Protocol", {"bold": True, "size": 18, "color": INK})],
        "• Same training: 40 epochs, imgsz 640, seed 42.",
        "• Same test: 100 held-out frames (S03, S06, S07).",
        "• Web licenses logged in attribution.csv.",
        "• Why web? 120 images lack variety; test if open photos help.",
    ], size=16, color=BODY, spacing=1.25, after=8)

    rect(s, 8.45, 1.55, 4.18, 4.95, SUBTLE, border=RULE, border_pt=0.8)
    text(s, 8.70, 1.76, 3.68, 4.55, [
        [("Visual Contact-Sheet Audit", {"bold": True, "size": 18, "color": ACCENT})],
        [("1. Empty Rack Frames", {"bold": True, "size": 16, "color": INK})],
        "Removed 18 empty scene_04 frames (200 → 182).",
        [("2. Off-Topic Web Photos", {"bold": True, "size": 16, "color": INK})],
        "Purged 121 off-topic photos: 160 → 39 kept (23 meat, 16 icebox).",
    ], size=15, color=BODY, spacing=1.25, after=10)

    # =========================================================================
    # SLIDE 7 · 4. VERIFICATION (1/3)
    # =========================================================================
    s = page(prs, 7, "Verification", "Six-Condition Results: Order Effects and Failure Modes", "1 / 3")

    headers_s7 = ["Condition", "Track A\n@50", "Track A\n50-95", "Person\n@50", "Byte\nHOTA", "Icebox\n@50", "Luma\n(L)", "PSNR\n(dB)*", "FPS"]
    rows_s7 = [
        ["identity (raw)", "14.8", "9.8", "44.4", "48.9", "14.6", "143.1", "15.2", "203.5"],
        ["CLAHE", "17.0", "12.6", "50.9", "50.9", "36.1", "138.8", "16.3", "56.8"],
        ["DCP (Guided)", "22.9", "18.2", "53.8", "55.3", "53.2", "46.4", "12.3", "8.7"],
        ["DCP → CLAHE", "19.0", "15.1", "42.3", "50.7", "54.4", "71.8", "15.6", "9.7"],
        ["CLAHE → DCP", "23.1", "19.3", "54.5", "57.7", "54.3", "54.5", "13.2", "9.9"],
        ["Learned (ResD.)", "17.6", "11.3", "52.7", "44.6", "52.3", "102.8", "21.3", "16.7"],
    ]
    booktabs_table(
        s, LEFT, 1.45, [2.33, 1.2, 1.25, 1.2, 1.2, 1.2, 1.1, 1.2, 1.05], 0.47,
        headers_s7, rows_s7, size=15,
        bold_cells={(4, 1), (4, 2), (4, 3), (4, 4), (3, 5), (5, 7), (0, 8)}, left_cols={0},
    )

    text(s, LEFT, 4.78, WIDTH, 0.3,
         "Heavy fog, mean of 3 seeds (%). *PSNR & Luma on Track B. Blue bold = best in column.",
         size=12.5, color=GREY, after=0)

    rect(s, LEFT, 5.15, WIDTH, 0.015, RULE)

    col_w = (WIDTH - 0.55) / 2.0
    text(s, LEFT, 5.27, col_w, 1.70, [
        [("Order Effects", {"bold": True, "size": 17, "color": INK})],
        "• DCP → CLAHE: #1 icebox (54.4%), noisier (FP 14)",
        "• CLAHE → DCP: #1 tracking (HOTA 57.7%, FP 4)",
    ], size=15, color=BODY, spacing=1.15, after=5)

    text(s, LEFT + col_w + 0.55, 5.27, col_w, 1.70, [
        [("Limitations", {"bold": True, "size": 17, "color": INK})],
        "• PSNR ≠ mAP: Learned best PSNR, MOTA 9.1%",
        "• Clear air: always-on cascade −10.6 pp",
        "• Track A truth: YOLOv8m output, not human labels",
    ], size=15, color=BODY, spacing=1.15, after=5)

    # =========================================================================
    # SLIDE 8 · 4. VERIFICATION (2/3)
    # =========================================================================
    s = page(prs, 8, "Verification", "Track B Scaling: In-Domain Frames vs. Web Images", "2 / 3")

    _, iw, ih = picture(s, FIG_DIR / "fig_labeling_twotrack_comparison_named.png", LEFT, 1.40, WIDTH, 3.55, align="center")
    rect(s, LEFT, 1.44 + ih + 0.14, WIDTH, 0.015, RULE)

    y_txt = 1.44 + ih + 0.26
    text(s, LEFT, y_txt, col_w, 1.45, [
        [("+ Our Frames (302) Wins Overall", {"bold": True, "size": 17, "color": ACCENT})],
        "• All 4 conditions up: DCP 50.3%, Icebox 56.1%.",
        "• Clear Learned 55.2% → 61.5%.",
    ], size=15, color=BODY, spacing=1.15, after=5)

    text(s, LEFT + col_w + 0.55, y_txt, col_w, 1.45, [
        [("+ Web Images (341): Meat Only", {"bold": True, "size": 17, "color": INK})],
        "• Meat up in all 4 (Learned Meat 50.3%).",
        "• Icebox drops → use web data for meat only.",
    ], size=15, color=BODY, spacing=1.15, after=5)

    # =========================================================================
    # SLIDE 9 · 4. VERIFICATION (3/3)
    # =========================================================================
    s = page(prs, 9, "Verification", "4-Way Video Verification and Deployment Strategy", "3 / 3")

    gap = 0.33
    vw = (WIDTH - gap) / 2.0
    vh = vw * 9 / 16
    vy = 2.15
    for i, (vid, poster, head, watch) in enumerate([
        ("demo_s07_person_tracking_4way_slide.mp4", "video_poster_s07_slide.jpg",
         "Video 1 · S07 worker (Safety)",
         "raw & CLAHE lose him, DCP keeps tracking."),
        ("demo_warehouse_meat_icebox_4way_slide.mp4", "video_poster_warehouse_slide.jpg",
         "Video 2 · S03 / S06 cargo",
         "raw finds 1 icebox, DCP → CLAHE finds 5–7."),
    ]):
        vx = LEFT + i * (vw + gap)
        text(s, vx, 1.42, vw, 0.85, [
            [(head, {"bold": True, "size": 15, "color": ACCENT})],
            [("Watch: ", {"bold": True, "color": INK}), watch],
        ], size=15, color=BODY, spacing=1.05, after=2)
        s.shapes.add_movie(
            str(VID_DIR / vid), Inches(vx), Inches(vy), width=Inches(vw), height=Inches(vh),
            poster_frame_image=str(FIG_DIR / poster), mime_type="video/mp4",
        )

    y_c = vy + vh + 0.20
    rect(s, LEFT, y_c, WIDTH, 0.02, INK)
    text(s, LEFT, y_c + 0.10, WIDTH, 0.9, [
        [("Deployment: ", {"bold": True, "color": ACCENT}),
         "clear air → bypass (150–200 FPS) · heavy fog → CLAHE→DCP (safety) or DCP→CLAHE (cargo)."],
        [("Cost: ", {"bold": True, "color": INK}),
         "DCP runs ~9 FPS → gate by fog level, half-res DCP, or Learned (16.7 FPS)."],
    ], size=15, color=BODY, spacing=1.1, after=3)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Generated PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size / (1024 * 1024):.2f} MB, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
