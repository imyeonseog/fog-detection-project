#!/usr/bin/env python3
"""Build the English final presentation (.pptx): Cover + 8 content slides following the course rubric.

  1. Introduction (1)  2. Problem Formulation (1)  3. Methodology (3)  4. Verification (3, embedded videos)

Design rules (editorial, "made by a person" look):
  - White canvas, one accent colour, ink + grey for everything else.
  - One message per slide: a short sentence-case title and a single highlighted number or row.
  - Figures and videos as large as the slide allows; no stacks of boxed cards.
  - Arial everywhere so the deck renders the same on Windows/macOS PowerPoint
    (Linux renders it with metric-compatible Liberation Sans).

Output: deliverables/final_submission/01_발표자료.pptx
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

INK = RGBColor(0x11, 0x18, 0x27)
GREY = RGBColor(0x6B, 0x72, 0x80)
LINE = RGBColor(0xE5, 0xE7, 0xEB)
ACCENT = RGBColor(0x25, 0x52, 0xE0)
ACCENT_TINT = RGBColor(0xEE, 0xF2, 0xFE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
NIGHT = RGBColor(0x0B, 0x12, 0x20)
SLATE = RGBColor(0x94, 0xA3, 0xB8)

FONT = "Arial"
TOTAL = 9
LEFT = 0.75
WIDTH = 13.333 - 2 * LEFT


# ----------------------------------------------------------------------------- helpers
def _plain(shape):
    """Remove theme shadow so shapes stay flat."""
    spPr = shape._element.spPr
    if spPr.find(qn("a:effectLst")) is None:
        etree.SubElement(spPr, qn("a:effectLst"))
    return shape


def rect(slide, x, y, w, h, color):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = color; s.line.fill.background()
    return _plain(s)


def text(slide, x, y, w, h, paragraphs, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT,
         spacing=1.15, after=0, anchor=MSO_ANCHOR.TOP):
    """paragraphs: str | list of (str | list of runs). A run is str or (text, {bold, color, size})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    if isinstance(paragraphs, str):
        paragraphs = [paragraphs]
    for i, para in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.line_spacing = spacing; p.space_after = Pt(after)
        runs = para if isinstance(para, list) else [para]
        for run in runs:
            t, opt = (run, {}) if isinstance(run, str) else run
            r = p.add_run(); r.text = t
            r.font.name = FONT
            r.font.size = Pt(opt.get("size", size))
            r.font.bold = opt.get("bold", bold)
            r.font.color.rgb = opt.get("color", color)
    return tb


SECTION_NO = {"Introduction": 1, "Problem formulation": 2, "Methodology": 3, "Verification": 4}


def page(prs, number: int, section: str, title: str, part: str = ""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
    text(s, LEFT, 0.42, 8.0, 0.3, [[(f"{SECTION_NO[section]:02d}   ", {"color": ACCENT, "bold": True}), section.upper(),
                                 (f"   {part}" if part else "", {"color": GREY, "bold": False})]],
         size=11, color=GREY, bold=True)
    text(s, LEFT, 0.78, WIDTH, 0.6, title, size=28, bold=True)
    text(s, LEFT, 7.02, 6.0, 0.25, "FogDet · Perception Team 1 · Robot Vision & AI", size=9, color=GREY)
    text(s, 13.333 - LEFT - 1.0, 7.02, 1.0, 0.25, f"{number} / {TOTAL}", size=9, color=GREY, align=PP_ALIGN.RIGHT)
    return s


def picture(slide, path: Path, x, y, max_w, max_h, align="left"):
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    px = x if align == "left" else x + (max_w - w) / 2
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(y), width=Inches(w), height=Inches(h))
    return pic, w, h


def compact_figure(img_path: Path, max_gap: int = 24) -> Path:
    """Remove tall blank bands between figure rows so panels render larger."""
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


def table(slide, x, y, col_widths, row_h, headers, rows, size=12, bold_cells=frozenset(),
          accent_rows=frozenset(), left_cols=frozenset({0})):
    """Editorial table: no grid, grey header, hairlines between rows, emphasis via weight/colour only."""
    n_rows = len(rows) + 1
    shape = slide.shapes.add_table(n_rows, len(headers), Inches(x), Inches(y), Inches(sum(col_widths)), Inches(row_h * n_rows))
    tbl = shape.table
    tblPr = tbl._tbl.tblPr
    for flag in ("firstRow", "bandRow"):
        tblPr.set(flag, "0")
    style = tblPr.find(qn("a:tableStyleId"))
    if style is None:
        style = etree.SubElement(tblPr, qn("a:tableStyleId"))
    style.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # No Style, No Grid
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)
    for i in range(n_rows):
        tbl.rows[i].height = Inches(row_h)

    def fill(i, j, val, bold, color, bg=None):
        cell = tbl.cell(i, j)
        if bg is None:
            cell.fill.background()
        else:
            cell.fill.solid(); cell.fill.fore_color.rgb = bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = cell.margin_right = Inches(0.10)
        cell.margin_top = cell.margin_bottom = 0
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.RIGHT
        r = p.add_run(); r.text = val
        r.font.name = FONT; r.font.size = Pt(size if i else size - 1.5); r.font.bold = bold; r.font.color.rgb = color

    for j, h in enumerate(headers):
        fill(0, j, h, True, GREY)
    for i, row in enumerate(rows, start=1):
        acc = (i - 1) in accent_rows
        for j, val in enumerate(row):
            fill(i, j, val, acc or (i - 1, j) in bold_cells or j == 0, ACCENT if acc else INK, ACCENT_TINT if acc else None)

    total_w = sum(col_widths)
    rect(slide, x, y + row_h - 0.01, total_w, 0.02, INK)
    for i in range(2, n_rows):
        rect(slide, x, y + row_h * i - 0.005, total_w, 0.01, LINE)
    rect(slide, x, y + row_h * n_rows - 0.01, total_w, 0.015, LINE)
    return shape


def stat(slide, x, y, w, number, label, color=INK, size=48):
    rect(slide, x, y, w, 0.02, LINE)
    text(slide, x, y + 0.2, w, 0.9, number, size=size, bold=True, color=color)
    text(slide, x, y + 0.2 + size / 72 + 0.15, w, 1.2, label, size=13, color=GREY, spacing=1.25)


# ----------------------------------------------------------------------------- deck
def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    half = WIDTH / 2

    # 1 · Cover ------------------------------------------------------------------
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = NIGHT
    _, hw, hh = picture(s, FIG_DIR / "cover_hero_fog_vs_dcp.png", 6.75, 1.05, 5.83, 4.0)
    text(s, 6.75, 1.05 + hh + 0.14, hw / 2, 0.3, "Heavy fog", size=11, color=SLATE)
    text(s, 6.75 + hw / 2 + 0.1, 1.05 + hh + 0.14, hw / 2, 0.3, "DCP + guided filter", size=11, color=RGBColor(0x93, 0xC5, 0xFD))

    text(s, LEFT, 1.05, 5.6, 0.3, "PERCEPTION TEAM 1  ·  ROBOT VISION & AI  ·  FINAL PRESENTATION", size=10.5,
         color=SLATE, bold=True)
    text(s, LEFT, 1.55, 5.8, 1.2, "FogDet", size=72, bold=True, color=WHITE)
    text(s, LEFT, 2.85, 5.6, 1.0, "Does dehazing help a warehouse robot see through cold-storage fog?",
         size=24, color=RGBColor(0xCB, 0xD5, 0xE1), spacing=1.15)
    rect(s, LEFT, 5.62, WIDTH, 0.01, RGBColor(0x33, 0x41, 0x55))
    mx = LEFT
    for (k, v), w in zip(
        [("Team", "Perception Team 1"),
         ("Members", "Yeonseok Lee · Byeongheon Chae · Seoyeon Kim\nManel · Thomas · Maxence"),
         ("Date", "December 14, 2026"),
         ("Code", "github.com/imyeonseog/fog-detection-project")],
        [2.0, 4.4, 2.0, 3.43],
    ):
        text(s, mx, 5.82, w - 0.1, 1.2, [[(k, {"color": SLATE, "size": 10, "bold": True})], v],
             size=12, color=WHITE, spacing=1.3, after=3)
        mx += w

    # 2 · Introduction --------------------------------------------------------
    s = page(prs, 2, "Introduction", "Does dehazing actually help a warehouse robot see?")
    text(s, LEFT, 1.65, 9.6, 1.2,
         "Fog in a cold-storage warehouse wipes out contrast. We keep one detector fixed (YOLOv8n), swap only "
         "the dehazing front-end, and measure what changes in detection, tracking and speed.",
         size=18, color=GREY, spacing=1.3)
    cols = [("8,194", "RGB-D frame pairs recorded in a real\ncold-storage warehouse"),
            ("6", "dehazing front-ends, from raw input\nto a learned CNN"),
            ("2 tracks", "worker tracking (COCO, S07) and\ncargo detection (meat, icebox)")]
    for i, (num, lab) in enumerate(cols):
        stat(s, LEFT + i * 4.0, 3.55, 3.6, num, lab, color=ACCENT if i == 1 else INK)
    text(s, LEFT, 6.35, WIDTH, 0.3,
         "Ubuntu 24.04 · Python 3.11 · PyTorch 2.6 + CUDA 12.4 · RTX 4060 8 GB · seeds 42 / 43 / 44 · 11 of 11 unit tests pass",
         size=11, color=GREY)

    # 3 · Problem formulation -------------------------------------------------
    s = page(prs, 3, "Problem formulation", "Fog erases exactly what the robot needs to see")
    _, iw, ih = picture(s, FIG_DIR / "custom_meat_s01_fog_levels.png", LEFT, 1.6, 7.2, 4.6)
    text(s, LEFT, 1.6 + ih + 0.12, iw, 0.5,
         "Our fine-tuned meat detector on the same S01 shelf: 13 of 13 boxes in clear air, 5 of 13 in heavy fog.",
         size=11, color=GREY)
    rx = 8.55
    rw = 13.333 - LEFT - rx
    text(s, rx, 1.55, rw, 0.9, "73% → 14%", size=44, bold=True, color=ACCENT)
    text(s, rx, 2.4, rw, 0.6, "AP@50 of the white icebox, clear air vs. heavy fog", size=13, color=GREY)
    rect(s, rx, 3.15, rw, 0.015, LINE)
    text(s, rx, 3.3, rw, 1.3, [
        [("I(x) = J(x) t(x) + A (1 − t(x))", {"bold": True, "size": 16, "color": INK})],
        "Fog lowers transmission t and adds white airlight A, so white boxes dissolve into the background. "
        "COCO also has no meat or icebox class (0% zero-shot).",
    ], size=12.5, color=GREY, spacing=1.25, after=6)
    rect(s, rx, 4.85, rw, 0.015, LINE)
    text(s, rx, 5.0, rw, 1.8, [
        [("Research questions", {"bold": True, "color": INK})],
        "1   How much does dehazing raise mAP?",
        "2   Do tracking and a learned model hold up in an unseen zone?",
        "3   Does a higher PSNR mean better detection?",
    ], size=12.5, color=GREY, spacing=1.2, after=5)

    # 4 · Methodology 1/3 -----------------------------------------------------
    s = page(prs, 4, "Methodology", "One fixed detector, swappable dehazers, zero leakage", "1 / 3")
    steps = [("RGB-D input", "1280×720 at ~30 fps,\nheavy fog + depth"),
             ("Dehaze", "6 front-ends behind\none BGR interface"),
             ("Detect & track", "YOLOv8n (conf 0.25)\nSORT / ByteTrack"),
             ("Evaluate ×3", "mAP · HOTA · FPS\nseeds 42, 43, 44")]
    sw = WIDTH / 4
    for i, (t, d) in enumerate(steps):
        x = LEFT + i * sw
        rect(s, x, 1.65, sw - 0.3, 0.03, ACCENT if i == 1 else INK)
        text(s, x, 1.8, sw - 0.3, 1.2, [[(f"{i + 1:02d}  ", {"color": ACCENT}), t],
                                       [(d, {"bold": False, "size": 12, "color": GREY})]],
             size=15, bold=True, spacing=1.2, after=4)
    headers = ["Scene", "Content", "Frames", "Valid depth", "Role"]
    rows = [["S01, S02", "Static meat (2 scenes)", "2,123", "52.2%", "Train"],
            ["S04, S05", "Moving meat / static icebox", "2,119", "47.9%", "Train"],
            ["S03", "Single moving meat", "934", "58.4%", "Held-out test · Track B"],
            ["S06", "Moving white icebox", "992", "49.2%", "Held-out test · Track B"],
            ["S07", "Warehouse entry, worker (30 s)", "860", "55.1%", "Held-out test · Track A"]]
    table(s, LEFT, 3.35, [1.6, 4.1, 1.3, 1.6, 3.23], 0.46, headers, rows, size=12.5, left_cols={0, 1, 4})
    text(s, LEFT, 6.3, WIDTH, 0.5,
         "Scenes never cross the train/test line. Every per-seed COCO JSON, mean ± std summary and SHA-256 hash is in results/ on GitHub.",
         size=11, color=GREY)

    # 5 · Methodology 2/3 -----------------------------------------------------
    s = page(prs, 5, "Methodology", "Six ways to clear the fog", "2 / 3")
    _, iw, ih = picture(s, compact_figure(FIG_DIR / "fig1_defog_comparison.png"), LEFT, 1.65, 7.6, 4.4)
    text(s, LEFT, 1.65 + ih + 0.12, iw, 0.6,
         "Same S07 frame. Without the guided filter (top right) DCP leaves blocky halos; the learned model "
         "gets the highest PSNR on this frame (21.6 dB).", size=11, color=GREY, spacing=1.2)
    rx = 8.85
    rw = 13.333 - LEFT - rx
    methods = [("identity", "raw frames, 150–203 FPS"),
               ("CLAHE", "local contrast on the L channel, 30–57 FPS"),
               ("DCP + guided filter", "dark channel prior, halo-free, ~9 FPS"),
               ("ResidualDehazeNet", "85K-param CNN, +6.6 pp over AOD-Net"),
               (None, "Added after midterm feedback"),
               ("DCP → CLAHE", "dehaze, then lift the dark shadows"),
               ("CLAHE → DCP", "contrast first, guided filter cleans noise")]
    y = 1.6
    for name, desc in methods:
        if name is None:
            rect(s, rx, y + 0.08, rw, 0.015, LINE)
            text(s, rx, y + 0.2, rw, 0.3, desc.upper(), size=9.5, bold=True, color=ACCENT)
            y += 0.55
            continue
        text(s, rx, y, rw, 0.7, [[(name, {"bold": True, "color": INK, "size": 14})], desc],
             size=12, color=GREY, spacing=1.15, after=1)
        y += 0.72

    # 6 · Methodology 3/3 -----------------------------------------------------
    s = page(prs, 6, "Methodology", "More labels: our own frames vs. web images", "3 / 3")
    cols = [("120", "Baseline v1", "Train scenes S01, S02, S04, S05.\nClasses: meat, icebox, person.", INK),
            ("302", "+ our own frames (v2_orig)", "+200 frames from train scenes. A visual audit dropped 18 empty "
             "scene_04 frames, leaving +182 frames and 1,222 boxes.", ACCENT),
            ("341", "+ web images (v2_orig + web)", "160 Wikimedia images (CC0 / PD / CC-BY, attribution logged). "
             "121 off-topic ones were discarded, leaving +39 (23 meat, 16 icebox).", INK)]
    for i, (num, head, desc, col) in enumerate(cols):
        x = LEFT + i * 4.0
        rect(s, x, 1.75, 3.6, 0.02, LINE)
        text(s, x, 1.95, 3.6, 1.1, num, size=60, bold=True, color=col)
        text(s, x, 3.1, 3.6, 0.4, head, size=15, bold=True)
        text(s, x, 3.55, 3.5, 2.0, desc, size=13, color=GREY, spacing=1.3)
    rect(s, LEFT, 5.75, WIDTH, 0.015, LINE)
    text(s, LEFT, 5.9, WIDTH, 0.8, [[("Same recipe for all three: ", {"bold": True, "color": INK}),
                                      "40 epochs, imgsz 640, seed 42, tested on the same 100 held-out frames (S03, S06, S07) "
                                      "under heavy fog and clear air, 4 dehazers, 3 repeats."]],
         size=13, color=GREY, spacing=1.25)

    # 7 · Verification 1/3 ----------------------------------------------------
    s = page(prs, 7, "Verification", "Order matters: CLAHE → DCP tracks best", "1 / 3")
    lw = 3.55
    text(s, LEFT, 1.6, lw, 1.0, "57.7%", size=60, bold=True, color=ACCENT)
    text(s, LEFT, 2.7, lw, 0.8, "ByteTrack HOTA with CLAHE → DCP, the best of six (raw input: 48.9%)",
         size=13, color=GREY, spacing=1.25)
    notes = [("54.4%", "icebox AP@50 with the opposite order, DCP → CLAHE (raw: 14.6%)"),
             ("21.3 dB", "best PSNR goes to the learned model, yet it is not the best detector"),
             ("−10.6 pp", "lost in clear air when dehazing always runs (61.3% → 50.7%)")]
    y = 3.55
    for num, lab in notes:
        rect(s, LEFT, y, lw, 0.015, LINE)
        text(s, LEFT, y + 0.12, lw, 0.9, [[(num + "  ", {"bold": True, "color": INK, "size": 16}), lab]],
             size=12, color=GREY, spacing=1.2)
        y += 0.98
    headers = ["Condition", "Track A", "Person", "HOTA", "Icebox", "Luma", "PSNR*", "FPS"]
    rows = [["identity (raw)", "14.8", "44.4", "48.9", "14.6", "143.1", "15.2", "203.5"],
            ["CLAHE", "17.0", "50.9", "50.9", "36.1", "138.8", "16.3", "56.8"],
            ["DCP", "22.9", "53.8", "55.3", "53.2", "46.4", "12.3", "8.7"],
            ["DCP → CLAHE", "19.0", "42.3", "50.7", "54.4", "71.8", "15.6", "9.7"],
            ["CLAHE → DCP", "23.1", "54.5", "57.7", "54.3", "54.5", "13.2", "9.9"],
            ["Learned", "17.6", "52.7", "44.6", "52.3", "102.8", "21.3", "16.7"]]
    tx = LEFT + lw + 0.55
    tw = 13.333 - LEFT - tx
    cw = [2.05] + [(tw - 2.05) / 7] * 7
    table(s, tx, 1.65, cw, 0.62, headers, rows, size=13.5, accent_rows={4},
          bold_cells={(3, 4), (5, 6), (0, 7)})
    text(s, tx, 1.65 + 0.62 * 7 + 0.15, tw, 0.6,
         "Heavy fog, mean of 3 seeds. Track A = S07 COCO mAP@50 (%), Person and Icebox = AP@50 (%), HOTA = ByteTrack (%). "
         "*PSNR in dB on Track B held-out frames. Bold = best in column.", size=10, color=GREY, spacing=1.2)

    # 8 · Verification 2/3 ----------------------------------------------------
    s = page(prs, 8, "Verification", "In-domain labels beat web images", "2 / 3")
    _, iw, ih = picture(s, FIG_DIR / "fig_labeling_twotrack_comparison.png", LEFT, 1.55, WIDTH, 4.3, align="center")
    y = 1.55 + ih + 0.25
    rect(s, LEFT, y, WIDTH, 0.015, LINE)
    text(s, LEFT, y + 0.15, half - 0.4, 0.9, [[("Our own frames win everywhere. ", {"bold": True, "color": ACCENT}),
                                               "DCP crosses 50% (50.3%) and icebox reaches 56.1%."]],
         size=13.5, color=GREY, spacing=1.25)
    text(s, LEFT + half, y + 0.15, half, 0.9, [[("Web images help meat only. ", {"bold": True, "color": INK}),
                                                "Meat rises in all four settings, icebox drops, so we add them for meat."]],
         size=13.5, color=GREY, spacing=1.25)

    # 9 · Verification 3/3 ----------------------------------------------------
    s = page(prs, 9, "Verification", "Dehaze only when it is foggy", "3 / 3")
    vw = 5.75
    vh = vw * 9 / 16
    for i, (vid, poster, cap) in enumerate([
        ("demo_s07_person_tracking_4way.mp4", "video_poster_s07.jpg",
         "S07 worker tracking · identity, CLAHE, DCP, DCP → CLAHE"),
        ("demo_warehouse_meat_icebox_4way.mp4", "video_poster_warehouse.jpg",
         "S03 / S06 meat and icebox · DCP → CLAHE restores the white boxes"),
    ]):
        x = LEFT + i * (WIDTH - vw)
        s.shapes.add_movie(str(VID_DIR / vid), Inches(x), Inches(1.6), width=Inches(vw), height=Inches(vh),
                           poster_frame_image=str(FIG_DIR / poster), mime_type="video/mp4")
        text(s, x, 1.6 + vh + 0.1, vw, 0.3, cap, size=11, color=GREY)
    y = 1.6 + vh + 0.65
    rect(s, LEFT, y, WIDTH, 0.015, LINE)
    text(s, LEFT, y + 0.18, half - 0.4, 1.0, [[("Clear air → skip it", {"bold": True, "color": INK, "size": 17})],
                                             "identity at 150–200 FPS, no over-dehazing penalty."],
         size=13, color=GREY, spacing=1.25, after=3)
    text(s, LEFT + half, y + 0.18, half, 1.0, [[("Heavy fog → switch it on", {"bold": True, "color": ACCENT, "size": 17})],
                                              "CLAHE → DCP for worker tracking (HOTA 57.7%), DCP → CLAHE for white icebox (54.4%)."],
         size=13, color=GREY, spacing=1.25, after=3)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Generated PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size / (1024 * 1024):.2f} MB, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
