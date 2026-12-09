#!/usr/bin/env python3
"""Build the 8-slide English Final Presentation (.pptx) strictly matching the course rubric:
  1. Introduction (1 slide)
  2. Problem Formulation (1 slide)
  3. Methodology (3 slides)
  4. Verification (3 slides, including embedded 4-way comparison MP4 videos)

Output:
  deliverables/final_submission/01_발표자료.pptx
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"
VID_DIR = ROOT / "docs" / "videos"
OUT_PPTX = ROOT / "deliverables" / "final_submission" / "01_발표자료.pptx"

# Palette (Minimalist Engineering / Academic Lab)
C_BG = RGBColor(0xFF, 0xFF, 0xFF)
C_INK = RGBColor(0x0F, 0x17, 0x2A)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_LIGHT = RGBColor(0x64, 0x74, 0x8B)
C_ACCENT = RGBColor(0x1D, 0x4E, 0xD8)
C_ACCENT_BG = RGBColor(0xEF, 0xF6, 0xFF)
C_GREEN = RGBColor(0x04, 0x78, 0x57)
C_GREEN_BG = RGBColor(0xEC, 0xFD, 0xF5)
C_RED = RGBColor(0xB9, 0x1C, 0x1C)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_PANEL = RGBColor(0xF8, 0xFA, 0xFC)
C_DARK_HDR = RGBColor(0x1E, 0x29, 0x3B)

FONT = "DejaVu Sans"


def set_bg(slide, color=C_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, section: str, tag: str, title: str, page_num: int, total: int = 8):
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.32), Inches(0.45), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_ACCENT
    bar.line.fill.background()

    # Section label
    tb = slide.shapes.add_textbox(Inches(1.10), Inches(0.22), Inches(7.5), Inches(0.28))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = section
    r.font.name = FONT
    r.font.size = Pt(11)
    r.font.bold = True
    r.font.color.rgb = C_ACCENT

    # Right tag
    tb_r = slide.shapes.add_textbox(Inches(8.8), Inches(0.22), Inches(3.98), Inches(0.28))
    tf_r = tb_r.text_frame
    tf_r.margin_left = tf_r.margin_top = tf_r.margin_right = tf_r.margin_bottom = 0
    p_r = tf_r.paragraphs[0]
    p_r.alignment = PP_ALIGN.RIGHT
    r_r = p_r.add_run()
    r_r.text = tag
    r_r.font.name = FONT
    r_r.font.size = Pt(9.5)
    r_r.font.color.rgb = C_LIGHT

    # Thin divider
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.54), Inches(12.23), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = C_BORDER
    line.line.fill.background()

    # Main title
    tb_t = slide.shapes.add_textbox(Inches(0.55), Inches(0.64), Inches(12.23), Inches(0.62))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    tf_t.margin_left = tf_t.margin_top = tf_t.margin_right = tf_t.margin_bottom = 0
    p_t = tf_t.paragraphs[0]
    r_t = p_t.add_run()
    r_t.text = title
    r_t.font.name = FONT
    r_t.font.size = Pt(20)
    r_t.font.bold = True
    r_t.font.color.rgb = C_INK

    # Footer divider + text
    fline = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(7.02), Inches(12.23), Inches(0.012))
    fline.fill.solid()
    fline.fill.fore_color.rgb = C_BORDER
    fline.line.fill.background()

    ft_l = slide.shapes.add_textbox(Inches(0.55), Inches(7.09), Inches(9.0), Inches(0.26))
    p_fl = ft_l.text_frame.paragraphs[0]
    r_fl = p_fl.add_run()
    r_fl.text = "FogDet · Robot Vision & AI Perception Final Presentation (Perception Track)"
    r_fl.font.name = FONT
    r_fl.font.size = Pt(9)
    r_fl.font.color.rgb = C_LIGHT

    ft_r = slide.shapes.add_textbox(Inches(10.8), Inches(7.09), Inches(1.98), Inches(0.26))
    p_fr = ft_r.text_frame.paragraphs[0]
    p_fr.alignment = PP_ALIGN.RIGHT
    r_fr = p_fr.add_run()
    r_fr.text = f"{page_num} / {total}"
    r_fr.font.name = FONT
    r_fr.font.size = Pt(9.5)
    r_fr.font.bold = True
    r_fr.font.color.rgb = C_INK


def add_card(slide, x, y, w, h, title: str, bullets: list[str], fill_color=C_PANEL, accent_top: bool = False, title_color=C_INK, font_size=11):
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill_color
    box.line.color.rgb = C_BORDER
    box.line.width = Pt(0.75)

    if accent_top:
        top = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.055))
        top.fill.solid()
        top.fill.fore_color.rgb = C_ACCENT
        top.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y + 0.14), Inches(w - 0.32), Inches(h - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(6)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT
    r0.font.size = Pt(12.5)
    r0.font.bold = True
    r0.font.color.rgb = title_color

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(4.5)
        r = p.add_run()
        r.text = f"• {b}"
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.color.rgb = C_MUTED


def add_table(slide, x, y, w, h, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None, highlight_rows: set[int] | None = None, font_size: float = 9.5):
    highlight_rows = highlight_rows or set()
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_DARK_HDR
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, row in enumerate(rows):
        is_hl = i in highlight_rows
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C_ACCENT_BG if is_hl else (C_BG if i % 2 == 0 else C_PANEL)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = is_hl or j == 0
            if "#1" in val or "+9.8" in val or "50.29" in val or "57.70" in val or "54.39" in val:
                r.font.color.rgb = C_GREEN
            elif "(dark)" in val or "14.56%" in val:
                r.font.color.rgb = C_RED
            else:
                r.font.color.rgb = C_INK if is_hl or j == 0 else C_MUTED
    return shape


def add_picture_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float):
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    px = x + (max_w - w) / 2.0
    py = y + (max_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: 1. INTRODUCTION (1 slide)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1)
    add_header(
        s1,
        "1. INTRODUCTION",
        "PERCEPTION TRACK · FINAL PRESENTATION",
        "FogDet: Defog-Based Object Detection & Tracking in Cold-Storage Warehouses",
        1,
    )

    # Top lead banner
    banner = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.42), Inches(12.23), Inches(1.05))
    banner.fill.solid()
    banner.fill.fore_color.rgb = C_ACCENT_BG
    banner.line.color.rgb = C_ACCENT
    banner.line.width = Pt(1.0)
    tb = s1.shapes.add_textbox(Inches(0.75), Inches(1.52), Inches(11.83), Inches(0.88))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "Motivation: "
    r.font.name = FONT; r.font.size = Pt(12); r.font.bold = True; r.font.color.rgb = C_ACCENT
    r2 = p.add_run()
    r2.text = (
        "Cold-storage warehouse doors generate persistent condensation fog that washes out local contrast, "
        "erases object boundaries, and breaks robotic safety & inventory perception. We build a controlled, "
        "reproducible testbed to measure whether front-end dehazing truly improves detection (mAP) and tracking (HOTA)."
    )
    r2.font.name = FONT; r2.font.size = Pt(11.5); r2.font.color.rgb = C_INK

    # 3 KPI / Project Scope cards
    add_card(
        s1, 0.55, 2.72, 3.88, 2.70,
        "01 · Standardized Modular Testbed",
        [
            "Unified BGR uint8 interface: Defog -> YOLOv8n -> SORT/ByteTrack -> Eval.",
            "Detector weights & conf=0.25 strictly fixed; only front-end defog varies.",
            "6 conditions tested: identity, CLAHE, DCP, Learned, DCP->CLAHE, CLAHE->DCP.",
        ],
        accent_top=True,
    )
    add_card(
        s1, 4.72, 2.72, 3.88, 2.70,
        "02 · Two-Track Perception Scope",
        [
            "Dataset: 8,194 cold-storage RGB-D pairs (9 scenes / S01-S07 scenarios).",
            "Track A (Safety): Zero-shot COCO worker detection, MOT & RGB-D depth on S07.",
            "Track B (Inventory): Custom-labeled meat & white styrofoam icebox on S03, S06.",
        ],
        accent_top=True,
    )
    add_card(
        s1, 8.90, 2.72, 3.88, 2.70,
        "03 · Deployment-Ready Engineering",
        [
            "Scene-disjoint Train/Test split (0% adjacent-frame leakage).",
            "3-repeat verification (seeds 42, 43, 44) with tracked raw JSON evidence.",
            "Quantifies PSNR-vs-mAP gap, clear-weather penalty, FPS cost -> Adaptive Gating.",
        ],
        accent_top=True,
    )

    # Bottom metadata bar
    meta = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(5.72), Inches(12.23), Inches(0.95))
    meta.fill.solid(); meta.fill.fore_color.rgb = C_DARK_HDR; meta.line.fill.background()
    tbm = s1.shapes.add_textbox(Inches(0.80), Inches(5.86), Inches(11.73), Inches(0.70))
    tfm = tbm.text_frame; tfm.word_wrap = True
    pm = tfm.paragraphs[0]
    rm = pm.add_run()
    rm.text = "Hardware & Stack: Ubuntu 24.04 · Python 3.11 · PyTorch 2.6 (CUDA 12.4) · NVIDIA RTX 4060 8GB · Ultralytics YOLOv8n"
    rm.font.name = FONT; rm.font.size = Pt(11); rm.font.bold = True; rm.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    pm2 = tfm.add_paragraph(); pm2.space_before = Pt(5)
    rm2 = pm2.add_run()
    rm2.text = "Repository & Raw 3-Repeat Evidence: github.com/imyeonseog/fog-detection-project  (results/ · 11/11 unit tests PASSED)"
    rm2.font.name = FONT; rm2.font.size = Pt(10.5); rm2.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    # =========================================================================
    # SLIDE 2: 2. PROBLEM FORMULATION (1 slide)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    add_header(
        s2,
        "2. PROBLEM FORMULATION",
        "PHYSICS · PERCEPTION FAILURES · RQs",
        "Atmospheric Scattering Causes Cascading Detection, Tracking & Vocabulary Failures",
        2,
    )

    # Left: Physics + 2 coupled failures
    add_card(
        s2, 0.55, 1.40, 6.20, 2.40,
        "Physical Degradation Model:  I(x) = J(x)·t(x) + A·(1 - t(x))",
        [
            "Transmission t(x) = exp(-beta·d(x)) decays exponentially with distance d(x).",
            "Global airlight A (bright white fog) dominates distant regions, collapsing local contrast.",
            "Worst case: white styrofoam iceboxes merge into white airlight (AP@50 drops 73.1% -> 14.3%).",
            "Stereo RGB-D depth loses 41%-53% valid pixels on reflective metallic racks & walls.",
        ],
        fill_color=C_PANEL,
        accent_top=True,
    )
    add_card(
        s2, 0.55, 4.02, 6.20, 2.75,
        "Three Core Research Questions (Controlled Variables)",
        [
            "RQ1 (Detection Gain): How much do physics, contrast, learned, and cascaded defog modules raise mAP@50 & mAP@50-95?",
            "RQ2 (Tracking & Domain Shift): Does ByteTrack two-stage matching prevent ID loss, and how do dehazers generalize across unseen vs. in-domain zones?",
            "RQ3 (Quality, Side Effects & Scaling): Does higher PSNR predict higher mAP? What are clear-frame penalties and optimal labeling expansion strategies?",
        ],
        fill_color=C_ACCENT_BG,
        title_color=C_ACCENT,
    )

    # Right: Visual failure evidence (meat loss across fog levels)
    frame = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(7.00), Inches(1.40), Inches(5.78), Inches(5.37))
    frame.fill.solid(); frame.fill.fore_color.rgb = C_PANEL; frame.line.color.rgb = C_BORDER
    add_picture_fit(s2, FIG_DIR / "custom_meat_s01_fog_levels.png", 7.12, 1.52, 5.54, 4.15)
    cap = s2.shapes.add_textbox(Inches(7.15), Inches(5.76), Inches(5.48), Inches(0.92))
    cap.text_frame.word_wrap = True
    pc = cap.text_frame.paragraphs[0]
    rc1 = pc.add_run(); rc1.text = "Observed Failure (scene_01): "; rc1.font.name = FONT; rc1.font.size = Pt(10); rc1.font.bold = True; rc1.font.color.rgb = C_INK
    rc2 = pc.add_run(); rc2.text = "Even a fine-tuned detector drops from 13/13 meat detections in Clear/Light fog to 5/13 in Heavy fog (-62% recall). Meanwhile, off-the-shelf COCO YOLOv8n achieves 0% zero-shot recall on meat & icebox."; rc2.font.name = FONT; rc2.font.size = Pt(9.8); rc2.font.color.rgb = C_MUTED

    # =========================================================================
    # SLIDE 3: 3. METHODOLOGY (1/3) — Pipeline & Scene-Disjoint Split
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    add_header(
        s3,
        "3. METHODOLOGY (1/3)",
        "ARCHITECTURE & EVALUATION PROTOCOL",
        "Modular Defog-Detection-Tracking Pipeline with Strict Scene-Disjoint Split",
        3,
    )

    # 4-stage flow diagram
    stages = [
        ("Stage 1 · RGB-D Input", "1280x720 (~30 fps)\nHeavy Fog RGB + Depth\nframes.csv 1:1 synced", C_PANEL),
        ("Stage 2 · Defog (6)", "identity | CLAHE | DCP\nDCP->CLAHE | CLAHE->DCP\nLearned (ResDehazeNet)", C_ACCENT_BG),
        ("Stage 3 · Detector & MOT", "Fixed YOLOv8n (conf=0.25)\nTrack A: COCO + SORT/Byte\nTrack B: Custom meat/icebox", C_PANEL),
        ("Stage 4 · 3-Repeat Eval", "Seeds 42, 43, 44 (mean±std)\nmAP@50/50-95 · HOTA · MOTA\nPSNR · SSIM · Luma · FPS", C_GREEN_BG),
    ]
    for idx, (st_t, st_b, bgc) in enumerate(stages):
        sx = 0.55 + idx * 3.12
        box = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(sx), Inches(1.38), Inches(2.86), Inches(1.48))
        box.fill.solid(); box.fill.fore_color.rgb = bgc
        box.line.color.rgb = C_ACCENT if idx == 1 else (C_GREEN if idx == 3 else C_BORDER)
        box.line.width = Pt(1.2 if idx in (1, 3) else 0.8)
        tb = s3.shapes.add_textbox(Inches(sx + 0.14), Inches(1.48), Inches(2.58), Inches(1.28))
        tf = tb.text_frame; tf.word_wrap = True
        p0 = tf.paragraphs[0]; p0.space_after = Pt(5)
        r0 = p0.add_run(); r0.text = st_t; r0.font.name = FONT; r0.font.size = Pt(11.5); r0.font.bold = True; r0.font.color.rgb = C_INK
        p1 = tf.add_paragraph()
        r1 = p1.add_run(); r1.text = st_b; r1.font.name = FONT; r1.font.size = Pt(9.8); r1.font.color.rgb = C_MUTED
        if idx < 3:
            arr = s3.shapes.add_textbox(Inches(sx + 2.86), Inches(1.88), Inches(0.26), Inches(0.4))
            pa = arr.text_frame.paragraphs[0]; pa.alignment = PP_ALIGN.CENTER
            ra = pa.add_run(); ra.text = "→"; ra.font.name = FONT; ra.font.size = Pt(16); ra.font.bold = True; ra.font.color.rgb = C_ACCENT

    # Scene-disjoint split table
    headers_s3 = ["Scene", "Code", "Scenario", "Frames", "Valid Depth", "Split & Experimental Role"]
    rows_s3 = [
        ["scene_01", "S01", "Multi-meat · Static", "1,054", "47.9%", "Train (Defog + Track B v1/v2)"],
        ["scene_02", "S02", "Single-meat · Static", "1,069", "56.5%", "Train (Defog + Track B v1/v2)"],
        ["scene_04", "S04", "Multi-meat · Moving", "1,062", "48.6%", "Train (Defog + Track B v1/v2)"],
        ["scene_05", "S05", "White icebox · Static", "1,057", "47.3%", "Train (Defog + Track B v1/v2)"],
        ["scene_03", "S03", "Single-meat · Moving", "934", "58.4%", "Held-Out Test (Track B, 0% leak)"],
        ["scene_06", "S06", "White icebox · Moving", "992", "49.2%", "Held-Out Test (Track B, 0% leak)"],
        ["scene_10", "S07", "Warehouse entry (30s)", "860", "55.1%", "Held-Out Test (Track A COCO+MOT)"],
    ]
    add_table(s3, 0.55, 3.08, 12.23, 3.05, headers_s3, rows_s3, col_widths=[1.45, 0.90, 2.65, 1.15, 1.35, 4.73], highlight_rows={4, 5, 6}, font_size=9.5)

    # Bottom verification note
    note = s3.shapes.add_textbox(Inches(0.55), Inches(6.28), Inches(12.23), Inches(0.55))
    note.text_frame.word_wrap = True
    pn = note.text_frame.paragraphs[0]
    rn1 = pn.add_run(); rn1.text = "Reproducibility & Auditability: "; rn1.font.name = FONT; rn1.font.size = Pt(10); rn1.font.bold = True; rn1.font.color.rgb = C_ACCENT
    rn2 = pn.add_run(); rn2.text = "Every condition is executed 3x (seeds 42, 43, 44). Raw per-seed COCO detections and SHA-256 audit hashes are version-controlled in results/repeat_evidence_per_seed.json (deterministic fixed-weight mAP std=0.00; runtime FPS mean±std recorded)."; rn2.font.name = FONT; rn2.font.size = Pt(9.8); rn2.font.color.rgb = C_MUTED

    # =========================================================================
    # SLIDE 4: 3. METHODOLOGY (2/3) — 6 Dehazing Methods & Serial DCP+CLAHE
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    add_header(
        s4,
        "3. METHODOLOGY (2/3)",
        "FRONT-END DEHAZING & ORDER ABLATION",
        "Physics, Contrast, Learned Dehazers & Serial DCP + CLAHE Order Ablation",
        4,
    )

    add_card(
        s4, 0.55, 1.38, 5.75, 2.55,
        "Four Core Front-End Dehazing Conditions",
        [
            "identity: Raw heavy-fog frames (150-203 FPS upper-bound speed).",
            "CLAHE: LAB L-channel local histogram equalization (30-57 FPS).",
            "DCP + Guided Filter: Dark Channel Prior (patch 15x15, omega=0.95) with edge-preserving Guided Filter (eliminates blocky halos).",
            "Learned (ResidualDehazeNet): Lightweight CNN trained solely on scene-disjoint Train pairs (Val PSNR 22.86 dB, 10-17 FPS).",
        ],
        accent_top=True,
        font_size=10.2,
    )
    add_card(
        s4, 0.55, 4.12, 5.75, 2.68,
        "Professor Feedback: Serial DCP + CLAHE Cascade",
        [
            "Motivation: Single DCP recovers edges well but severely over-darkens metallic doors & racks (Mean Luma drops 143 -> 46.4).",
            "Order 1 (DCP -> CLAHE, clip=1.8): Removes haze first, then lifts dark shadows via local contrast (+55% luminance, +3.36 dB PSNR).",
            "Order 2 (CLAHE -> DCP): Pre-normalizes contrast first; final Guided Filter smooths CLAHE high-frequency noise (cuts ByteTrack FP).",
            "Non-commutative behavior verified by unit tests (tests/test_pipeline.py).",
        ],
        fill_color=C_ACCENT_BG,
        title_color=C_ACCENT,
        font_size=10.2,
    )

    # Right: Visual comparison figure
    f4 = s4.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.55), Inches(1.38), Inches(6.23), Inches(5.42))
    f4.fill.solid(); f4.fill.fore_color.rgb = C_PANEL; f4.line.color.rgb = C_BORDER
    add_picture_fit(s4, FIG_DIR / "fig1_defog_comparison.png", 6.67, 1.50, 5.99, 4.30)
    c4 = s4.shapes.add_textbox(Inches(6.70), Inches(5.88), Inches(5.93), Inches(0.85))
    c4.text_frame.word_wrap = True
    p4 = c4.text_frame.paragraphs[0]
    r4a = p4.add_run(); r4a.text = "Restoration Quality & Guided Filter Ablation: "; r4a.font.name = FONT; r4a.font.size = Pt(9.8); r4a.font.bold = True; r4a.font.color.rgb = C_INK
    r4b = p4.add_run(); r4b.text = "Omitting Guided Filter leaves bright halos along frames/racks (top-right). Learned yields highest PSNR (21.6 dB), while DCP maximizes edge contrast."; r4b.font.name = FONT; r4b.font.size = Pt(9.6); r4b.font.color.rgb = C_MUTED

    # =========================================================================
    # SLIDE 5: 3. METHODOLOGY (3/3) — Two-Track Labeling Expansion & Auditing
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    add_header(
        s5,
        "3. METHODOLOGY (3/3)",
        "CUSTOM ANNOTATION & VISUAL CURATION",
        "Two-Track Labeling Expansion: In-Domain Warehouse Frames vs. Open-License Web",
        5,
    )

    add_card(
        s5, 0.55, 1.40, 3.88, 3.65,
        "Baseline v1 (120 Train / 100 Test)",
        [
            "Custom classes: 0=meat, 1=icebox, 2=person.",
            "Built via prepare_labeling_subset.py + local web reviewer (label_reviewer.py).",
            "Train: 120 frames (S01, S02, S04, S05).",
            "Held-Out Test: 100 frames (S03 moving meat, S06 moving icebox, S07).",
            "Test set is NEVER modified across v1/v2.",
        ],
        accent_top=True,
        font_size=10.3,
    )
    add_card(
        s5, 4.72, 1.40, 3.88, 3.65,
        "Dir 1 · In-Domain v2_orig (302 Train)",
        [
            "Sampled +200 extra non-overlapping frames strictly from Train scenes (S01,02,04,05).",
            "Pre-labeled on time-aligned clear frames using v1 model + YOLO-World.",
            "Visual Audit Catch: Detected & removed 18 empty moving-rack frames (scene_04) that would have injected false negatives.",
            "Final audited set: +182 frames (1,222 boxes) -> 302 Train images.",
        ],
        fill_color=C_ACCENT_BG,
        title_color=C_ACCENT,
        font_size=10.3,
    )
    add_card(
        s5, 8.90, 1.40, 3.88, 3.65,
        "Dir 1+2 · Web Augmented (341 Train)",
        [
            "Reproducible Wikimedia Commons API collector (collect_web_images.py).",
            "Open licenses ONLY (CC0 / PD / CC-BY / CC-BY-SA), logged in attribution.csv.",
            "Downloaded 160 raw candidates (80 meat, 80 icebox).",
            "Visual Contact-Sheet Audit: Purged 121 irrelevant/partial frames (insects, buildings, cooked dishes).",
            "Final curated web set: +39 clean images (23 meat, 16 icebox) -> 341 Train.",
        ],
        fill_color=C_GREEN_BG,
        title_color=C_GREEN,
        font_size=10.3,
    )

    # Bottom summary strip
    strip = s5.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(5.30), Inches(12.23), Inches(1.45))
    strip.fill.solid(); strip.fill.fore_color.rgb = C_PANEL; strip.line.color.rgb = C_BORDER
    tbs = s5.shapes.add_textbox(Inches(0.75), Inches(5.42), Inches(11.83), Inches(1.22))
    tfs = tbs.text_frame; tfs.word_wrap = True
    ps0 = tfs.paragraphs[0]; ps0.space_after = Pt(5)
    rs0 = ps0.add_run(); rs0.text = "Controlled Training & Comparison Protocol (40 Epochs Each):"; rs0.font.name = FONT; rs0.font.size = Pt(11.5); rs0.font.bold = True; rs0.font.color.rgb = C_INK
    ps1 = tfs.add_paragraph()
    rs1 = ps1.add_run()
    rs1.text = (
        "All three YOLOv8n models (v1: 120 imgs, v2_orig: 302 imgs, v2_orig+web: 341 imgs) are trained from scratch with identical "
        "hyperparameters (epochs=40, imgsz=640, seed=42) and evaluated on the EXACT same 100-frame held-out Test set (manual_gt_test_coco.json) "
        "across Heavy Fog & Clear inputs x 4 defog conditions x 3 repeats."
    )
    rs1.font.name = FONT; rs1.font.size = Pt(10.3); rs1.font.color.rgb = C_MUTED

    # =========================================================================
    # SLIDE 6: 4. VERIFICATION (1/3) — Track A & Serial DCP+CLAHE Results
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    set_bg(s6)
    add_header(
        s6,
        "4. VERIFICATION (1/3)",
        "TRACK A & DCP + CLAHE ORDER ABLATION",
        "DCP->CLAHE Brightens +55% (#1 Icebox 54.4%); CLAHE->DCP Sets Track A Records",
        6,
    )

    headers_s6 = ["Defog Condition", "Track A @50/50-95", "Person @50", "Byte HOTA", "Track B @50", "Icebox @50", "Luma (L)", "PSNR", "FPS"]
    rows_s6 = [
        ["identity (Raw)", "14.81 / 9.77%", "44.43%", "48.94%", "28.81%", "14.56%", "143.1", "15.18 dB", "203.5"],
        ["CLAHE Only", "16.98 / 12.62%", "50.93%", "50.87%", "38.22%", "36.11%", "138.8", "16.25 dB", "56.8"],
        ["DCP Only", "22.88 / 18.19%", "53.80%", "55.30%", "49.73%", "53.19%", "46.4 (dark)", "12.27 dB", "8.7"],
        ["DCP -> CLAHE", "19.04 / 15.05%", "42.27%", "50.67%", "45.05%", "54.39% (#1)", "71.8 (+55%)", "15.63 dB", "9.7"],
        ["CLAHE -> DCP", "23.10 / 19.25% (#1)", "54.46% (#1)", "57.70% (#1)", "45.10%", "54.33%", "54.5", "13.16 dB", "9.9"],
        ["Learned (ResDehaze)", "17.57 / 11.32%", "52.70%", "44.60%", "49.13%", "52.33%", "102.8", "21.29 dB", "16.7"],
    ]
    add_table(s6, 0.55, 1.36, 12.23, 2.38, headers_s6, rows_s6, col_widths=[2.05, 1.85, 1.15, 1.25, 1.15, 1.25, 1.35, 1.18, 1.00], highlight_rows={3, 4}, font_size=8.8)

    # Bottom: Visual grid + key insights
    f6 = s6.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(3.88), Inches(7.70), Inches(3.00))
    f6.fill.solid(); f6.fill.fore_color.rgb = C_PANEL; f6.line.color.rgb = C_BORDER
    add_picture_fit(s6, FIG_DIR / "fig_combo_dcp_clahe.png", 0.65, 3.94, 7.50, 2.88)

    add_card(
        s6, 8.45, 3.88, 4.33, 3.00,
        "Key Findings (3-Repeat Mean ± Std)",
        [
            "PSNR != mAP: Learned leads PSNR (21.3 dB), yet physics-based DCP/CLAHE->DCP lead unseen Track A detection.",
            "DCP->CLAHE fixes severe dark crush (+55% luma, +3.36 dB) -> #1 Icebox AP (54.39%, +39.8 pp).",
            "CLAHE->DCP puts Guided Filter last, cutting noise (FP=4) -> #1 Track A mAP (23.10%), HOTA (57.70%), Near Depth Recall (54.17%).",
            "Clear-frame cascade drops -10.6 pp -> Gating mandatory.",
        ],
        fill_color=C_GREEN_BG,
        title_color=C_GREEN,
        font_size=9.5,
    )

    # =========================================================================
    # SLIDE 7: 4. VERIFICATION (2/3) — Two-Track Labeling Expansion Results
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    set_bg(s7)
    add_header(
        s7,
        "4. VERIFICATION (2/3)",
        "TRACK B · TWO-TRACK LABELING (40 EPOCHS)",
        "In-Domain Expansion Breaks 50% (DCP 50.3%); Web Images Boost Meat to 50.3%",
        7,
    )

    # Left: Chart
    f7 = s7.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.40), Inches(7.45), Inches(5.38))
    f7.fill.solid(); f7.fill.fore_color.rgb = C_PANEL; f7.line.color.rgb = C_BORDER
    add_picture_fit(s7, FIG_DIR / "fig_labeling_twotrack_comparison.png", 0.67, 1.65, 7.21, 4.10)
    c7 = s7.shapes.add_textbox(Inches(0.70), Inches(5.88), Inches(7.15), Inches(0.80))
    c7.text_frame.word_wrap = True
    p7 = c7.text_frame.paragraphs[0]
    r7a = p7.add_run(); r7a.text = "Identical Held-Out Test (scene_03 + scene_06, 100 frames): "; r7a.font.name = FONT; r7a.font.size = Pt(9.8); r7a.font.bold = True; r7a.font.color.rgb = C_INK
    r7b = p7.add_run(); r7b.text = "Left: Heavy Fog 2-class mAP@50 (v2_orig wins all 4 conditions). Right: Per-class breakdown showing web images boost meat while v2_orig dominates icebox & robustness."; r7b.font.name = FONT; r7b.font.size = Pt(9.6); r7b.font.color.rgb = C_MUTED

    # Right: Compact Table + Takeaways
    headers_s7 = ["Heavy Defog", "v1 (120)", "orig+ (302)", "orig+web (341)"]
    rows_s7 = [
        ["identity", "28.65%", "38.48% (+9.8)", "29.10%"],
        ["CLAHE", "37.54%", "47.34% (+9.8)", "43.94%"],
        ["DCP", "48.15%", "50.29% (#1)", "49.91%"],
        ["Learned", "48.30%", "49.29%", "48.35%"],
    ]
    add_table(s7, 8.20, 1.40, 4.58, 1.90, headers_s7, rows_s7, col_widths=[1.15, 1.00, 1.28, 1.15], highlight_rows={2, 3}, font_size=9.0)

    add_card(
        s7, 8.20, 3.48, 4.58, 1.55,
        "Dir 1 · In-Domain v2_orig (Best Overall)",
        [
            "Lifts ALL 4 conditions: DCP 50.29% (first >50% Track B model, Icebox 56.12%), raw fog +9.83 pp.",
            "Eliminates clear-frame degradation (Clear Learned 61.49% vs. v1 55.18%).",
        ],
        fill_color=C_ACCENT_BG,
        title_color=C_ACCENT,
        font_size=9.8,
    )
    add_card(
        s7, 8.20, 5.20, 4.58, 1.58,
        "Dir 1+2 · Web Images (Class-Selective Gain)",
        [
            "Meat AP@50 rises across ALL 4 conditions -> Learned Meat 50.26% (#1 overall).",
            "Icebox drops slightly due to web takeout-box vs. warehouse-cooler shape shift -> apply web data selectively to meat.",
        ],
        fill_color=C_GREEN_BG,
        title_color=C_GREEN,
        font_size=9.8,
    )

    # =========================================================================
    # SLIDE 8: 4. VERIFICATION (3/3) — Embedded 4-Way Result Videos & Conclusion
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    set_bg(s8)
    add_header(
        s8,
        "4. VERIFICATION (3/3)",
        "EMBEDDED 4-WAY VIDEOS & DEPLOYMENT",
        "Live 4-Way Detection & Tracking Verification and Adaptive Gating Conclusion",
        8,
    )

    # Video 1 (Left): S07 Worker Tracking
    v1_box = s8.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.36), Inches(5.95), Inches(3.98))
    v1_box.fill.solid(); v1_box.fill.fore_color.rgb = C_PANEL; v1_box.line.color.rgb = C_BORDER
    s8.shapes.add_movie(
        str(VID_DIR / "demo_s07_person_tracking_4way.mp4"),
        Inches(0.67), Inches(1.46), width=Inches(5.71), height=Inches(3.21),
        poster_frame_image=str(FIG_DIR / "video_poster_s07.jpg"),
        mime_type="video/mp4",
    )
    vc1 = s8.shapes.add_textbox(Inches(0.67), Inches(4.73), Inches(5.71), Inches(0.56))
    vc1.text_frame.word_wrap = True
    pvc1 = vc1.text_frame.paragraphs[0]
    rvc1a = pvc1.add_run(); rvc1a.text = "Video 1 (02_영상/demo_s07_person_tracking_4way.mp4): "; rvc1a.font.name = FONT; rvc1a.font.size = Pt(9.2); rvc1a.font.bold = True; rvc1a.font.color.rgb = C_INK
    rvc1b = pvc1.add_run(); rvc1b.text = "S07 warehouse entry worker detection + ByteTrack ID & trail across Identity | CLAHE | DCP | DCP->CLAHE."; rvc1b.font.name = FONT; rvc1b.font.size = Pt(9.0); rvc1b.font.color.rgb = C_MUTED

    # Video 2 (Right): Warehouse Meat & Icebox
    v2_box = s8.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.83), Inches(1.36), Inches(5.95), Inches(3.98))
    v2_box.fill.solid(); v2_box.fill.fore_color.rgb = C_PANEL; v2_box.line.color.rgb = C_BORDER
    s8.shapes.add_movie(
        str(VID_DIR / "demo_warehouse_meat_icebox_4way.mp4"),
        Inches(6.95), Inches(1.46), width=Inches(5.71), height=Inches(3.21),
        poster_frame_image=str(FIG_DIR / "video_poster_warehouse.jpg"),
        mime_type="video/mp4",
    )
    vc2 = s8.shapes.add_textbox(Inches(6.95), Inches(4.73), Inches(5.71), Inches(0.56))
    vc2.text_frame.word_wrap = True
    pvc2 = vc2.text_frame.paragraphs[0]
    rvc2a = pvc2.add_run(); rvc2a.text = "Video 2 (02_영상/demo_warehouse_meat_icebox_4way.mp4): "; rvc2a.font.name = FONT; rvc2a.font.size = Pt(9.2); rvc2a.font.bold = True; rvc2a.font.color.rgb = C_INK
    rvc2b = pvc2.add_run(); rvc2b.text = "Held-out S03 (moving meat) & S06 (white icebox): DCP->CLAHE restores bright rack detail & lost boxes simultaneously."; rvc2b.font.name = FONT; rvc2b.font.size = Pt(9.0); rvc2b.font.color.rgb = C_MUTED

    # Bottom Conclusion Banner
    conc = s8.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(5.52), Inches(12.23), Inches(1.32))
    conc.fill.solid(); conc.fill.fore_color.rgb = C_DARK_HDR; conc.line.fill.background()
    tbc = s8.shapes.add_textbox(Inches(0.78), Inches(5.63), Inches(11.78), Inches(1.12))
    tfc = tbc.text_frame; tfc.word_wrap = True
    pc0 = tfc.paragraphs[0]; pc0.space_after = Pt(4)
    rc0 = pc0.add_run()
    rc0.text = "Final Deployment Conclusion — Fog-Aware Adaptive Gating + Hybrid Dehazing"
    rc0.font.name = FONT; rc0.font.size = Pt(12); rc0.font.bold = True; rc0.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)
    pc1 = tfc.add_paragraph()
    rc1 = pc1.add_run()
    rc1.text = (
        "1) Clear / Light Fog: Bypass to identity (150-200 FPS, zero over-dehazing penalty).   "
        "2) Heavy Fog: Trigger CLAHE->DCP for unseen safety tracking (HOTA 57.7%) or DCP->CLAHE / Learned for white-box inventory (up to 54.4% / 50.3% mAP).   "
        "3) Data Scaling: Prioritize in-domain warehouse labeling + class-selective web augmentation for meat."
    )
    rc1.font.name = FONT; rc1.font.size = Pt(10.0); rc1.font.color.rgb = RGBColor(0xF8, 0xFA, 0xFC)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Generated PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size / (1024*1024):.2f} MB, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
