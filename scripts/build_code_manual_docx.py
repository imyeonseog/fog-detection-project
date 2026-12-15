#!/usr/bin/env python3
"""Build the Code Manual (.docx) strictly matching the course rubric:
  1. 동작 환경 (OS, Python, GPU/VRAM, key package versions)
  2. 설치 절차 (step-by-step commands + intermediate verification checks)
  3. 데이터 준비 (dataset download/paths + visual folder structure diagram)
  4. 실행 명령 (one-line reproducibility commands with config paths)
  5. 결과 확인 방법 (metric extraction, baseline comparison, 3-repeat raw JSON audit)

Output:
  deliverables/final_submission/01_실행매뉴얼.docx
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG_PATH = ROOT / "docs" / "figures" / "fig_folder_structure.png"
OUT_DOCX = ROOT / "deliverables" / "final_submission" / "01_실행매뉴얼.docx"


def build_folder_diagram(out_png: Path) -> None:
    """Create a crisp visual diagram of the required dataset + workspace folder layout."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(12.2, 4.8), dpi=220)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    def draw_box(x, y, w, h, title, lines, edge="#1d4ed8", face="#eff6ff", title_col="#0f172a"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            linewidth=1.3, edgecolor=edge, facecolor=face,
        )
        ax.add_patch(rect)
        ax.text(x + 0.16, y + h - 0.22, title, fontsize=9.2, fontweight="bold", color=title_col, va="top")
        body = "\n".join(lines)
        ax.text(x + 0.16, y + h - 0.56, body, fontsize=7.4, family="monospace", color="#334155", va="top", linespacing=1.45)

    # Left: Workspace repo
    draw_box(
        0.15, 0.25, 5.55, 4.30,
        "1. Code Workspace (/home/<user>/robotvisionai_ws)",
        [
            "robotvisionai_ws/",
            "├─ fogdet/          # Core defog, YOLO, tracker, eval",
            "├─ configs/         # YAML configs (scene_split, dcp_yolo)",
            "├─ scripts/         # Benchmark, combo, v2 labeling",
            "├─ tests/           # Unit tests (11/11 PASSED)",
            "├─ results/         # Tracked 3-repeat raw JSON evidence",
            "│  ├─ benchmark_summary.json (seeds 42, 43, 44)",
            "│  ├─ repeat_evidence_per_seed.json (SHA-256)",
            "│  └─ raw_seed_detections/ (per-seed COCO JSON)",
            "├─ data/            # Auto-generated subsets & yamls",
            "├─ runs/            # Generated checkpoints & outputs",
            "└─ requirements.txt # Pinned Python dependencies",
        ],
        edge="#1d4ed8", face="#f8fafc", title_col="#1d4ed8",
    )

    # Top-right: Fog RGB-D dataset
    draw_box(
        6.25, 2.45, 5.75, 2.10,
        "2. Fog RGB-D Dataset (Desktop / Custom Path)",
        [
            "robotvision&ai_perception_dataset/",
            "├─ scene_01/ .. scene_06/  # Meat & Icebox (S01-S06)",
            "│  ├─ rgb/000001.png ...   # 1280x720 Heavy Fog RGB",
            "│  ├─ depth/000001.png ... # 16-bit Depth (mm)",
            "│  └─ frames.csv           # 1:1 timestamp sync",
            "└─ scene_10/               # Warehouse Entry (S07)",
        ],
        edge="#047857", face="#ecfdf5", title_col="#047857",
    )

    # Bottom-right: Clear reference videos
    draw_box(
        6.25, 0.25, 5.75, 1.95,
        "3. Clear Reference Videos (no_fog, Optional)",
        [
            "robotvision&ai_perception_original_rgb_no_fog/",
            "├─ S01_meat_multi_static/original_rgb_no_fog.mp4",
            "├─ S02_meat_single_static/original_rgb_no_fog.mp4",
            "├─ ... (7 clear videos in configs/scene_split.yaml)",
            "└─ S07_warehouse_entry_30s/original_rgb_no_fog.mp4",
        ],
        edge="#475569", face="#f1f5f9", title_col="#0f172a",
    )

    # Arrows connecting configs -> datasets
    ax.annotate("", xy=(6.18, 3.50), xytext=(5.78, 3.50), arrowprops=dict(arrowstyle="->", lw=1.6, color="#047857"))
    ax.annotate("", xy=(6.18, 1.25), xytext=(5.78, 1.25), arrowprops=dict(arrowstyle="->", lw=1.6, color="#475569"))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def set_cell_shading(cell, fill_hex: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_code_block(doc: Document, code: str):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, "F1F5F9")
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="single" w:sz="16" w:space="0" w:color="1D4ED8"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '</w:tcBorders>'
    )
    tcPr.append(borders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(code.strip())
    r.font.name = "Consolas"
    r.font.size = Pt(8.8)
    r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        set_cell_shading(cell, "1E293B")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(9.2)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            if i % 2 == 1:
                set_cell_shading(cell, "F8FAFC")
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            r = p.add_run(val)
            r.font.size = Pt(9.0)
            if j == 0:
                r.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(3)


def add_heading_1(doc: Document, text: str):
    p = doc.add_heading(text, level=1)
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    for r in p.runs:
        r.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)
        r.font.size = Pt(14)


def add_heading_2(doc: Document, text: str):
    p = doc.add_heading(text, level=2)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    for r in p.runs:
        r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        r.font.size = Pt(11.5)


def build_docx():
    build_folder_diagram(FIG_PATH)

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    normal = doc.styles["Normal"]
    normal.font.name = "Malgun Gothic"
    normal.font.size = Pt(10)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    normal.paragraph_format.line_spacing = 1.35

    # Title block
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    tp.paragraph_format.space_after = Pt(4)
    tr = tp.add_run("FogDet 실행 매뉴얼 및 재현 가이드 (Code Manual)")
    tr.bold = True
    tr.font.size = Pt(19)
    tr.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    sub = doc.add_paragraph()
    sub.paragraph_format.space_after = Pt(10)
    sr = sub.add_run(
        "연구 분야 / 팀: perception01 (Perception Team 1 · 팀장 이연석 · 팀원 채병헌, 김서연, Manel, Thomas, Maxence)\n"
        "GitHub 저장소: https://github.com/imyeonseog/fog-detection-project (main 브랜치)\n"
        "목적: 처음 보는 평가자도 이 문서만 보고 환경 설치 → 데이터 배치 → 1줄 실행 → 3회 반복 지표 확인까지 100% 재현할 수 있도록 작성"
    )
    sr.font.size = Pt(9.5)
    sr.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    # =========================================================================
    # 1. 동작 환경
    # =========================================================================
    add_heading_1(doc, "1. 동작 환경 (Runtime Environment)")
    doc.add_paragraph(
        "본 프로젝트의 모든 정량 벤치마크(3회 반복, seeds 42·43·44)와 40-epoch 커스텀 파인튜닝, 4분할 비교 동영상 생성은 "
        "아래 하드웨어 및 소프트웨어 환경에서 검증되었습니다."
    )
    add_styled_table(
        doc,
        ["구분", "사양 / 버전", "비고"],
        [
            ["운영체제 (OS)", "Ubuntu 24.04.5 LTS (Linux 7.0.0-44-generic, x86_64)", "Linux bash 기준 (Windows WSL2 동일 동작)"],
            ["Python 버전", "Python 3.11.18 (가상환경 .venv 권장)", "시스템 Python과 완전 격리"],
            ["GPU / VRAM", "NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB / 8 GB)", "Driver 595.99.02, CUDA 12.4"],
            ["PyTorch / TorchVision", "torch 2.6.0+cu124", "GPU 가속 학습·추론 (CPU 폴백 지원)"],
            ["객체 검출기", "ultralytics 8.4.216 (YOLOv8n / YOLO-World v2)", "고정 가중치 conf=0.25 통제 평가"],
            ["영상 처리 / 평가", "opencv-python 5.1.0, scikit-image 0.26.0, pycocotools 2.0.x", "PSNR/SSIM 및 COCO mAP 계산"],
            ["수치·유틸·테스트", "numpy 2.4.6, scipy, pyyaml, tqdm, pytest", "단위 테스트 11/11 PASSED"],
        ],
    )

    # =========================================================================
    # 2. 설치 절차
    # =========================================================================
    add_heading_1(doc, "2. 설치 절차 (Installation & Verification)")
    doc.add_paragraph(
        "아래 명령을 순서대로 실행합니다. 각 단계의 [확인] 명령으로 정상 설치 여부를 점검한 뒤 다음 단계로 진행하세요."
    )

    add_heading_2(doc, "2-1. GPU 및 드라이버 사전 확인")
    add_code_block(doc, """nvidia-smi
# [확인] GPU 모델명(예: RTX 4060)과 CUDA Version(12.x 이상)이 정상 출력되어야 합니다.""")

    add_heading_2(doc, "2-2. 코드원본 압축 해제 (또는 Git 클론)")
    add_code_block(doc, """# 방법 A: 제출된 02_코드원본.zip 압축 해제
unzip 02_코드원본.zip -d robotvisionai_ws
cd robotvisionai_ws

# 방법 B: GitHub에서 직접 클론
git clone https://github.com/imyeonseog/fog-detection-project.git robotvisionai_ws
cd robotvisionai_ws""")

    add_heading_2(doc, "2-3. Python 3.11 가상환경 생성 및 패키지 설치")
    add_code_block(doc, """# 1) 가상환경 생성 (uv 권장, 또는 python3.11 -m venv .venv)
uv venv --python 3.11 .venv
source .venv/bin/activate

# 2) 프로젝트 고정 의존성 일괄 설치 (requirements.txt 상단에 CUDA 12.4 인덱스 포함)
uv pip install -r requirements.txt
# (일반 pip 사용 시: pip install -r requirements.txt)""")

    add_heading_2(doc, "2-4. 설치 완료 중간 확인 (필수)")
    doc.add_paragraph(
        "※ Ubuntu에 ROS 2(Jazzy 등)가 설치된 PC에서는 시스템 pytest 플러그인 충돌을 막기 위해 반드시 "
        "`PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`을 붙여 실행합니다."
    )
    add_code_block(doc, """# 1) Python & CUDA GPU 인식 확인
.venv/bin/python -c "import torch, cv2, ultralytics; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# [확인] 출력 예: CUDA: True NVIDIA GeForce RTX 4060 Laptop GPU

# 2) 파이프라인 계약 및 평가 지표 단위 테스트 (11개 전체 통과 확인)
PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -v
# [확인] 마지막 줄에 '11 passed'가 표시되면 설치 완료!""")

    # =========================================================================
    # 3. 데이터 준비
    # =========================================================================
    add_heading_1(doc, "3. 데이터 준비 (Dataset Setup & Folder Structure)")
    doc.add_paragraph(
        "강의에서 배포된 냉동창고 안개 RGB-D 데이터셋(`robotvision&ai_perception_dataset`, 9개 폴더 8,194 RGB-D 쌍; "
        "학생 배포본 `S01~S07` 7개 핵심 시나리오 대응)과 맑은 참조 영상(`robotvision&ai_perception_original_rgb_no_fog`, 7개 MP4)을 "
        "로컬 디스크에 배치합니다. 기본 경로는 `/home/lys/Desktop/`으로 설정되어 있으며, 평가 PC의 다른 폴더에 둔 경우 아래 1줄 명령으로 `configs/*.yaml` 경로를 일괄 변경하면 됩니다."
    )
    add_code_block(doc, """# 데이터셋을 다른 폴더(예: /home/evaluator/datasets)에 둔 경우 1줄로 경로 일괄 변경
sed -i "s|/home/lys/Desktop|/home/evaluator/datasets|g" configs/*.yaml""")

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.add_run().add_picture(str(FIG_PATH), width=Inches(6.5))
    cap = doc.add_paragraph("그림 1. FogDet 코드 워크스페이스, 안개 RGB-D 데이터셋 및 맑은 참조 영상의 권장 폴더 구조")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].font.size = Pt(8.8)
    cap.runs[0].font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    add_styled_table(
        doc,
        ["폴더명 (배포 코드)", "시나리오", "프레임 수", "장면 분할 역할 (configs/scene_split.yaml)"],
        [
            ["scene_01 (S01)", "포장고기 여러 개 · 고정", "1,054", "Train (Defog 학습 + Track B 학습)"],
            ["scene_02 (S02)", "포장고기 한 개 · 고정", "1,069", "Train (Defog 학습 + Track B 학습)"],
            ["scene_04 (S04)", "포장고기 여러 개 · 이동", "1,062", "Train (Defog 학습 + Track B 학습)"],
            ["scene_05 (S05)", "스티로폼 아이스박스 · 고정", "1,057", "Train (Defog 학습 + Track B 학습)"],
            ["scene_03 (S03)", "포장고기 한 개 · 이동", "934", "Held-Out Test (Track B 평가 전용, 누수 0%)"],
            ["scene_06 (S06)", "스티로폼 아이스박스 · 이동", "992", "Held-Out Test (Track B 평가 전용, 누수 0%)"],
            ["scene_10 (S07)", "창고 진입 30초 풀버전", "860", "Held-Out Test (Track A COCO+MOT+Depth)"],
        ],
    )

    # =========================================================================
    # 4. 실행 명령
    # =========================================================================
    add_heading_1(doc, "4. 실행 명령 (One-Line Reproducibility Commands)")
    doc.add_paragraph(
        "모든 실험은 워크스페이스 루트(`robotvisionai_ws/`)에서 아래 1줄 명령으로 그대로 재현할 수 있습니다. "
        "설정 파일 경로(`configs/*.yaml`)가 명시되어 있습니다."
    )

    add_heading_2(doc, "4-1. 단일 조건 파이프라인 즉시 실행 (Config 경로 포함)")
    add_code_block(doc, """# 1) Track A 최고 조합 (CLAHE -> DCP + YOLOv8n + ByteTrack) 즉시 실행
PYTHONPATH=. .venv/bin/python -m fogdet.run --config configs/clahe_dcp_yolo.yaml

# 2) 기타 조건 config (단일 줄 교체 실행 가능):
#    configs/identity_yolo.yaml | configs/clahe_yolo.yaml | configs/dcp_yolo.yaml
#    configs/dcp_clahe_yolo.yaml | configs/learned_yolo.yaml""")

    add_heading_2(doc, "4-2. Track A 전체 3회 반복 벤치마크 (COCO 검출 + 농도 스윕 + MOT + Depth)")
    add_code_block(doc, """# (선택) 학습 기반 ResidualDehazeNet 사전 학습 (장면 단위 분할)
PYTHONPATH=. .venv/bin/python -m fogdet.train_defog --config configs/train_learned_local.yaml

# Track A 4조건 x 3회 반복(seeds 42, 43, 44) 전체 재현 -> runs/benchmark/benchmark_summary.json
PYTHONPATH=. .venv/bin/python scripts/run_benchmark.py --learned-ckpt runs/train_learned_local/ckpt_best.pt --stride 4""")

    add_heading_2(doc, "4-3. 심화 1 — DCP + CLAHE 직렬 조합(정순/역순) 및 4분할 비교 동영상 재현")
    add_code_block(doc, """# 6조건 정량 평가 + 4분할 비교 MP4 2종 & HTML 플레이어 자동 생성
PYTHONPATH=. .venv/bin/python scripts/run_combo_experiment_and_videos.py""")

    add_heading_2(doc, "4-4. 심화 2 — Track B 커스텀 고기·아이스박스 (v1 & 라벨링 투트랙 v2) 40-epoch 재현")
    add_code_block(doc, """# v1 기준 (120장) 40-epoch 학습 + 4조건 x 3회 반복 평가
PYTHONPATH=. .venv/bin/python scripts/run_custom_warehouse_benchmark.py --learned-ckpt runs/train_learned_local/ckpt_best.pt --epochs 40

# 방향 1 (v2_orig, 원본 추가 302장) 및 방향 1+2 (v2_orig+web, 웹 보강 341장) 재현
PYTHONPATH=. .venv/bin/python scripts/build_yolo_warehouse_v2.py --no-web --reviewed-only --out data/yolo_warehouse_v2_orig
PYTHONPATH=. .venv/bin/python scripts/run_custom_warehouse_benchmark.py --dataset v2 --yolo-yaml data/yolo_warehouse_v2_orig/dataset.yaml --out-dir runs/benchmark_warehouse_v2_orig --epochs 40

# (참고) AOD-Net vs ResidualDehazeNet 동일 조건 20-epoch 비교 재현
PYTHONPATH=. .venv/bin/python -m fogdet.train_defog --config configs/train_aodnet_local.yaml
PYTHONPATH=. .venv/bin/python scripts/eval_aodnet_comparison.py""")

    # =========================================================================
    # 5. 결과 확인 방법
    # =========================================================================
    add_heading_1(doc, "5. 결과 확인 방법 및 3회 반복 원본 증빙 (Verification)")
    doc.add_paragraph(
        "재현 실행이 끝나면 `runs/` 하위에 JSON 결과 파일이 생성됩니다. 또한 GitHub 저장소 및 제출용 `02_코드원본.zip` 안의 "
        "`results/` 폴더에 **실제 3회 반복(seed 42, 43, 44) 원본 JSON 증빙 파일**이 그대로 보존되어 있어, 재실행 전에도 "
        "평균·표준편차와 각 시드별 원본 검출 결과를 즉시 대조할 수 있습니다."
    )

    add_heading_2(doc, "5-1. 3회 반복 원본 JSON 증빙 확인 명령")
    add_code_block(doc, """# 1) Track A 조건별 3회 반복(seed 42, 43, 44) mAP@50, mAP@50-95, FPS 평균±표준편차 확인
.venv/bin/python -c "
import json
d = json.load(open('results/benchmark_summary.json'))
for cond, v in d['heavy'].items():
    seeds = [round(r['mAP@50'], 2) for r in v.get('repeats', [])]
    print(f'{cond:10s} | mAP@50: {v[\"mAP@50_mean\"]:5.2f} ± {v[\"mAP@50_std\"]:.2f} (seeds={seeds}) | FPS: {v[\"fps_mean\"]:5.1f} ± {v.get(\"fps_std\",0):.1f}')
"

# 2) Track A/B 전체 시드별 원본 파일 해시(SHA-256) 및 검출 수 증빙 확인
cat results/repeat_evidence_per_seed.json | head -n 45""")

    doc.add_paragraph(
        "※ mAP 표준편차가 `± 0.00`인 이유: 고정 가중치 YOLOv8n 모델에 결정론적 입력 이미지를 넣으면 시드 42·43·44에서 "
        "동일한 바운딩 박스가 산출되기 때문입니다(`results/raw_seed_detections/` 내 3개 시드 파일의 SHA-256 해시 일치로 입증). "
        "반면 실행 속도(`FPS`)는 반복마다 미세 변동이 존재하며 `fps_mean ± fps_std`로 함께 기록되어 있습니다."
    )

    add_heading_2(doc, "5-2. 기준선(identity) 대비 핵심 재현 기준표 (Heavy Fog)")
    add_styled_table(
        doc,
        ["전처리 조건", "Track A @50 / 50-95", "ByteTrack HOTA", "Track B v1 @50 (Icebox)", "Track B v2_orig @50", "FPS"],
        [
            ["identity (기준선)", "14.81% / 9.77%", "48.94%", "28.81% (14.56%)", "38.48% (+9.83 pp)", "203.5"],
            ["CLAHE 단독", "16.98% / 12.62%", "50.87%", "38.22% (36.11%)", "47.34% (+9.80 pp)", "56.8"],
            ["DCP (Guided Filter)", "22.88% / 18.19%", "55.30%", "49.73% (53.19%)", "50.29% (#1, >50%)", "8.7"],
            ["DCP -> CLAHE", "19.04% / 15.05%", "50.67%", "45.05% (54.39% #1)", "—", "9.7"],
            ["CLAHE -> DCP", "23.10% / 19.25% (#1)", "57.70% (#1)", "45.10% (54.33%)", "—", "9.9"],
            ["Learned (ResDehaze)", "17.57% / 11.32%", "44.60%", "49.13% (52.33%)", "49.29% (Web Meat 50.26%)", "16.7"],
        ],
    )

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Generated DOCX: {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_docx()
