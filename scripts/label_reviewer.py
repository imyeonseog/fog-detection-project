#!/usr/bin/env python3
"""Zero-dependency local web label reviewer for Stage 1-2 Option 1 manual GT verification.

Features:
- Loads data/labeling_subset/annotations.json and images/.
- Drag to draw new bbox, click bbox + Delete/Backspace to remove, drag bbox to move.
- Shortcuts: [1] meat, [2] icebox, [3] person, [A/D or Left/Right] prev/next (auto-saves),
  [C] copy previous frame's boxes (huge speedup on static scenes!), [R] toggle reviewed, [X] clear frame.
- One-click Export to:
  1) data/labels/manual_gt_train_coco.json & manual_gt_test_coco.json (pycocotools ready)
  2) data/yolo_warehouse/{images,labels}/{train,val} + dataset.yaml (Ultralytics training ready)

Usage:
    .venv/bin/python scripts/label_reviewer.py --port 8765
"""

from __future__ import annotations

import argparse
import json
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<title>FogDet 라벨 검수기 (Meat / Icebox / Person)</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc; display: flex; flex-direction: column; height: 100vh; }
  header { background: #1e293b; padding: 10px 16px; display: flex; align-items: center; gap: 12px; border-bottom: 1px solid #334155; flex-wrap: wrap; }
  .title { font-weight: 800; font-size: 15px; color: #93c5fd; margin-right: 8px; }
  button { background: #334155; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 6px 11px; cursor: pointer; font-size: 13px; font-weight: 600; }
  button:hover { background: #475569; }
  button.primary { background: #2563eb; border-color: #3b82f6; }
  button.primary:hover { background: #1d4ed8; }
  button.success { background: #059669; border-color: #10b981; }
  button.success:hover { background: #047857; }
  button.danger { background: #dc2626; border-color: #ef4444; }
  button.active-cls { outline: 2px solid #ffffff; transform: scale(1.03); }
  .cls-0 { background: #b91c1c; }
  .cls-1 { background: #1d4ed8; }
  .cls-2 { background: #15803d; }
  main { flex: 1; display: flex; overflow: hidden; }
  .canvas-wrap { flex: 1; display: flex; align-items: center; justify-content: center; background: #020617; position: relative; overflow: auto; padding: 12px; }
  canvas { max-width: 100%; max-height: 100%; cursor: crosshair; border: 1px solid #334155; }
  aside { width: 290px; background: #1e293b; border-left: 1px solid #334155; padding: 12px; display: flex; flex-direction: column; gap: 10px; overflow-y: auto; }
  .meta { font-size: 12.5px; background: #0f172a; padding: 9px; border-radius: 6px; line-height: 1.5; }
  .box-list { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 5px; }
  .box-item { display: flex; justify-content: space-between; align-items: center; background: #0f172a; padding: 6px 8px; border-radius: 5px; font-size: 12px; border: 1px solid #334155; cursor: pointer; }
  .box-item.selected { border-color: #facc15; background: #1e293b; }
  .keys { font-size: 11.5px; color: #94a3b8; line-height: 1.55; background: #0f172a; padding: 8px; border-radius: 6px; }
  .status { font-size: 12.5px; color: #4ade80; margin-left: auto; }
  select { background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 5px 8px; font-size: 12.5px; }
</style>
</head>
<body>
<header>
  <span class="title">FogDet 라벨 검수기</span>
  <button onclick="prevFrame()">◀ 이전 (A)</button>
  <select id="frameSelect" onchange="goTo(parseInt(this.value))"></select>
  <button onclick="nextFrame()">다음 (D) ▶</button>
  <span style="width:1px;height:20px;background:#475569;"></span>
  <button id="btnCls0" class="cls-0 active-cls" onclick="setClass(0)">1: meat (고기)</button>
  <button id="btnCls1" class="cls-1" onclick="setClass(1)">2: icebox (아이스박스)</button>
  <button id="btnCls2" class="cls-2" onclick="setClass(2)">3: person (사람)</button>
  <span style="width:1px;height:20px;background:#475569;"></span>
  <button onclick="copyPrevBoxes()" title="고정 씬에서 이전 프레임 박스 그대로 복사">이전 박스 복사 (C)</button>
  <button onclick="deleteSelected()">선택 삭제 (Del)</button>
  <button class="danger" onclick="clearFrame()">전체 삭제 (X)</button>
  <button class="primary" onclick="saveCurrent(true)">저장 (S)</button>
  <button class="success" onclick="exportDataset()">Export COCO + YOLO</button>
  <span class="status" id="statusMsg">로딩 중...</span>
</header>
<main>
  <div class="canvas-wrap"><canvas id="cv"></canvas></div>
  <aside>
    <div class="meta" id="metaBox"></div>
    <div style="font-size:13px;font-weight:700;">현재 프레임 박스 (<span id="boxCount">0</span>)</div>
    <div class="box-list" id="boxList"></div>
    <div class="keys">
      <strong>단축키 안내</strong><br/>
      • <b>드래그</b>: 새 박스 그리기<br/>
      • <b>클릭 + Del</b>: 선택 박스 삭제<br/>
      • <b>1 / 2 / 3</b>: meat / icebox / person<br/>
      • <b>A / D (← / →)</b>: 자동저장 &amp; 이동<br/>
      • <b>C</b>: 이전 프레임 박스 복사 (고정 씬 꿀팁!)<br/>
      • <b>S</b>: 수동 저장 · <b>X</b>: 현재 프레임 비우기
    </div>
  </aside>
</main>
<script>
const COLORS = {0: "#ef4444", 1: "#3b82f6", 2: "#22c55e"};
const NAMES = {0: "meat", 1: "icebox", 2: "person"};

let state = { images: [], annotationsByImg: {}, idx: 0, curClass: 0, selectedIdx: -1 };
let imgObj = new Image();
let drawing = false, startX = 0, startY = 0, curX = 0, curY = 0;

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");

async function init() {
  const res = await fetch("/api/data");
  const data = await res.json();
  state.images = data.images;
  state.annotationsByImg = {};
  for (const im of data.images) state.annotationsByImg[im.id] = [];
  for (const ann of data.annotations) {
    if (!state.annotationsByImg[ann.image_id]) state.annotationsByImg[ann.image_id] = [];
    state.annotationsByImg[ann.image_id].push({
      category_id: ann.category_id,
      bbox: ann.bbox.map(Number)
    });
  }
  const sel = document.getElementById("frameSelect");
  sel.innerHTML = "";
  state.images.forEach((im, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = `${i+1}/${state.images.length} [${im.split}] ${im.scene} #${im.frame_id} ${im.reviewed ? "✓" : ""}`;
    sel.appendChild(opt);
  });
  setStatus(`총 ${state.images.length}프레임 로드 완료`);
  loadFrame(0);
}

function setStatus(msg) { document.getElementById("statusMsg").textContent = msg; }

function setClass(c) {
  state.curClass = c;
  [0,1,2].forEach(k => document.getElementById("btnCls"+k).classList.toggle("active-cls", k===c));
}

function currentImage() { return state.images[state.idx]; }
function currentBoxes() { return state.annotationsByImg[currentImage().id] || []; }

function loadFrame(idx) {
  state.idx = Math.max(0, Math.min(state.images.length - 1, idx));
  state.selectedIdx = -1;
  document.getElementById("frameSelect").value = state.idx;
  const im = currentImage();
  // Auto-select likely class for convenience
  if (im.scene === "scene_05" || im.scene === "scene_06") setClass(1);
  else if (im.scene === "scene_10") setClass(2);
  else setClass(0);

  imgObj = new Image();
  imgObj.onload = () => {
    cv.width = imgObj.naturalWidth;
    cv.height = imgObj.naturalHeight;
    render();
  };
  imgObj.src = "/images/" + im.file_name;
  updateSidebar();
}

function updateSidebar() {
  const im = currentImage();
  const reviewedCount = state.images.filter(x => x.reviewed).length;
  document.getElementById("metaBox").innerHTML =
    `<b>Split:</b> ${im.split.toUpperCase()} &nbsp; <b>Scene:</b> ${im.scene}<br/>` +
    `<b>Frame:</b> #${im.frame_id} (${state.idx+1}/${state.images.length})<br/>` +
    `<b>검수 진행률:</b> ${reviewedCount} / ${state.images.length} (${Math.round(100*reviewedCount/Math.max(state.images.length,1))}%)`;

  const boxes = currentBoxes();
  document.getElementById("boxCount").textContent = boxes.length;
  const list = document.getElementById("boxList");
  list.innerHTML = "";
  boxes.forEach((b, i) => {
    const div = document.createElement("div");
    div.className = "box-item" + (i === state.selectedIdx ? " selected" : "");
    div.innerHTML = `<span style="color:${COLORS[b.category_id]};font-weight:700;">${NAMES[b.category_id]}</span>` +
      `<span>${b.bbox.map(v => Math.round(v)).join(", ")}</span>`;
    div.onclick = () => { state.selectedIdx = i; render(); updateSidebar(); };
    list.appendChild(div);
  });
}

function render() {
  if (!imgObj.complete) return;
  ctx.drawImage(imgObj, 0, 0);
  const boxes = currentBoxes();
  boxes.forEach((b, i) => {
    const [x, y, w, h] = b.bbox;
    const col = COLORS[b.category_id] || "#fff";
    ctx.lineWidth = (i === state.selectedIdx) ? 4 : 2.5;
    ctx.strokeStyle = (i === state.selectedIdx) ? "#facc15" : col;
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = col;
    const tag = `${NAMES[b.category_id]} #${i+1}`;
    ctx.font = "bold 16px sans-serif";
    const tw = ctx.measureText(tag).width + 10;
    ctx.fillRect(x, Math.max(0, y - 22), tw, 22);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(tag, x + 5, Math.max(16, y - 6));
  });
  if (drawing) {
    const x = Math.min(startX, curX), y = Math.min(startY, curY);
    const w = Math.abs(curX - startX), h = Math.abs(curY - startY);
    ctx.strokeStyle = COLORS[state.curClass];
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
  }
}

function canvasCoords(e) {
  const r = cv.getBoundingClientRect();
  return [
    (e.clientX - r.left) * (cv.width / r.width),
    (e.clientY - r.top) * (cv.height / r.height)
  ];
}

cv.addEventListener("mousedown", e => {
  const [x, y] = canvasCoords(e);
  // Check if clicking an existing box (topmost first)
  const boxes = currentBoxes();
  for (let i = boxes.length - 1; i >= 0; i--) {
    const [bx, by, bw, bh] = boxes[i].bbox;
    if (x >= bx && x <= bx + bw && y >= by && y <= by + bh && e.shiftKey) {
      state.selectedIdx = i; render(); updateSidebar(); return;
    }
  }
  drawing = true; startX = curX = x; startY = curY = y;
});

cv.addEventListener("mousemove", e => {
  if (!drawing) return;
  [curX, curY] = canvasCoords(e);
  render();
});

cv.addEventListener("mouseup", e => {
  if (!drawing) return;
  drawing = false;
  [curX, curY] = canvasCoords(e);
  const x = Math.min(startX, curX), y = Math.min(startY, curY);
  const w = Math.abs(curX - startX), h = Math.abs(curY - startY);
  if (w >= 10 && h >= 10) {
    currentBoxes().push({ category_id: state.curClass, bbox: [x, y, w, h] });
    state.selectedIdx = currentBoxes().length - 1;
  } else {
    // Small click: select box under cursor
    const boxes = currentBoxes();
    state.selectedIdx = -1;
    for (let i = boxes.length - 1; i >= 0; i--) {
      const [bx, by, bw, bh] = boxes[i].bbox;
      if (curX >= bx && curX <= bx + bw && curY >= by && curY <= by + bh) {
        state.selectedIdx = i; break;
      }
    }
  }
  render(); updateSidebar();
});

function deleteSelected() {
  const boxes = currentBoxes();
  if (state.selectedIdx >= 0 && state.selectedIdx < boxes.length) {
    boxes.splice(state.selectedIdx, 1);
    state.selectedIdx = -1;
    render(); updateSidebar();
  }
}

function clearFrame() {
  state.annotationsByImg[currentImage().id] = [];
  state.selectedIdx = -1;
  render(); updateSidebar();
}

function copyPrevBoxes() {
  if (state.idx <= 0) return;
  const prevId = state.images[state.idx - 1].id;
  const prevBoxes = state.annotationsByImg[prevId] || [];
  state.annotationsByImg[currentImage().id] = prevBoxes.map(b => ({ category_id: b.category_id, bbox: [...b.bbox] }));
  state.selectedIdx = -1;
  render(); updateSidebar();
  setStatus(`이전 프레임 박스 ${prevBoxes.length}개 복사됨`);
}

async function saveCurrent(markReviewed = true) {
  const im = currentImage();
  if (markReviewed) im.reviewed = true;
  const opt = document.getElementById("frameSelect").options[state.idx];
  if (opt) opt.textContent = `${state.idx+1}/${state.images.length} [${im.split}] ${im.scene} #${im.frame_id} ${im.reviewed ? "✓" : ""}`;
  await fetch("/api/save_frame", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ image_id: im.id, reviewed: im.reviewed, boxes: currentBoxes() })
  });
  updateSidebar();
  setStatus(`#${im.frame_id} 저장 완료`);
}

async function goTo(idx) { await saveCurrent(true); loadFrame(idx); }
async function nextFrame() { if (state.idx < state.images.length - 1) { await saveCurrent(true); loadFrame(state.idx + 1); } }
async function prevFrame() { if (state.idx > 0) { await saveCurrent(true); loadFrame(state.idx - 1); } }

async function exportDataset() {
  await saveCurrent(true);
  setStatus("COCO + YOLO 데이터셋 내보내는 중...");
  const res = await fetch("/api/export", { method: "POST" });
  const info = await res.json();
  setStatus(`Export 완료! Train ${info.train_images}장 / Test ${info.test_images}장 (총 ${info.total_boxes}박스)`);
  alert(`Export 완료!\n\n- Train COCO: ${info.train_coco}\n- Test COCO: ${info.test_coco}\n- YOLO dataset: ${info.yolo_yaml}\n- 총 박스 수: ${info.total_boxes}`);
}

window.addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  if (e.key === "1") setClass(0);
  else if (e.key === "2") setClass(1);
  else if (e.key === "3") setClass(2);
  else if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") nextFrame();
  else if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") prevFrame();
  else if (e.key === "c" || e.key === "C") copyPrevBoxes();
  else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); deleteSelected(); }
  else if (e.key === "s" || e.key === "S") { e.preventDefault(); saveCurrent(true); }
  else if (e.key === "x" || e.key === "X") clearFrame();
});

init();
</script>
</body>
</html>
"""


EXPORT_ROOTS: dict[str, Path] = {}


def default_export_roots(subset_dir: Path) -> tuple[Path, Path]:
    """v1 subset keeps legacy outputs; other subsets export to separate dirs (never overwrite v1)."""
    if subset_dir.resolve() == Path("data/labeling_subset").resolve():
        return Path("data/labels"), Path("data/yolo_warehouse")
    suffix = subset_dir.name.replace("labeling_subset_", "").replace("labeling_subset", "v1")
    return Path(f"data/labels_{suffix}"), Path(f"data/yolo_{suffix}")


def export_coco_and_yolo(subset_dir: Path, data: dict) -> dict:
    """Export reviewed annotations to COCO JSON (train/test) and Ultralytics YOLO format.

    Splits starting with "train" (train, train_web, ...) go to YOLO train; everything else to val.
    """
    d_labels, d_yolo = default_export_roots(subset_dir)
    labels_dir = EXPORT_ROOTS.get("labels", d_labels)
    labels_dir.mkdir(parents=True, exist_ok=True)
    yolo_root = EXPORT_ROOTS.get("yolo", d_yolo)
    for split in ("train", "val"):
        (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    anns_by_img: dict[int, list[dict]] = {}
    for ann in data["annotations"]:
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    categories = [{"id": int(c["id"]), "name": c["name"]} for c in data["categories"]]
    split_payloads = {
        "train": {"info": {"description": "Manual reviewed Train GT"}, "images": [], "annotations": [], "categories": categories},
        "test": {"info": {"description": "Manual reviewed Test GT"}, "images": [], "annotations": [], "categories": categories},
    }
    ann_counters = {"train": 1, "test": 1}

    for im in data["images"]:
        sp = "train" if str(im["split"]).startswith("train") else "test"
        y_sp = "train" if sp == "train" else "val"
        split_payloads[sp]["images"].append(
            {
                "id": int(im["id"]),
                "file_name": im["file_name"],
                "width": int(im["width"]),
                "height": int(im["height"]),
                "scene": im.get("scene", ""),
                "frame_id": im.get("frame_id", ""),
                "frame_idx": int(im.get("frame_idx", -1)),
                "split": im["split"],
            }
        )
        src_img = subset_dir / "images" / im["file_name"]
        dst_img = yolo_root / "images" / y_sp / im["file_name"]
        if src_img.is_file():
            shutil.copy2(src_img, dst_img)

        w, h = float(im["width"]), float(im["height"])
        yolo_lines = []
        for ann in anns_by_img.get(int(im["id"]), []):
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            cid = int(ann["category_id"])
            split_payloads[sp]["annotations"].append(
                {
                    "id": ann_counters[sp],
                    "image_id": int(im["id"]),
                    "category_id": cid,
                    "bbox": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                }
            )
            ann_counters[sp] += 1
            cx = max(0.0, min(1.0, (bx + bw / 2.0) / w))
            cy = max(0.0, min(1.0, (by + bh / 2.0) / h))
            nw = max(0.0, min(1.0, bw / w))
            nh = max(0.0, min(1.0, bh / h))
            yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

        lbl_name = Path(im["file_name"]).stem + ".txt"
        (yolo_root / "labels" / y_sp / lbl_name).write_text("".join(yolo_lines), encoding="utf-8")

    train_coco = labels_dir / "manual_gt_train_coco.json"
    test_coco = labels_dir / "manual_gt_test_coco.json"
    train_coco.write_text(json.dumps(split_payloads["train"], indent=2, ensure_ascii=False), encoding="utf-8")
    test_coco.write_text(json.dumps(split_payloads["test"], indent=2, ensure_ascii=False), encoding="utf-8")

    names_yaml = "\n".join(f"  {c['id']}: {c['name']}" for c in categories)
    yolo_yaml = yolo_root / "dataset.yaml"
    yolo_yaml.write_text(
        f"path: {yolo_root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names_yaml}\n",
        encoding="utf-8",
    )

    return {
        "train_coco": str(train_coco),
        "test_coco": str(test_coco),
        "yolo_yaml": str(yolo_yaml),
        "train_images": len(split_payloads["train"]["images"]),
        "test_images": len(split_payloads["test"]["images"]),
        "total_boxes": len(split_payloads["train"]["annotations"]) + len(split_payloads["test"]["annotations"]),
    }


def make_handler(subset_dir: Path):
    ann_path = subset_dir / "annotations.json"
    img_dir = subset_dir / "images"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, obj: dict, code: int = 200):
            payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            parsed = urlparse(self.path).path
            if parsed in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed == "/api/data":
                data = json.loads(ann_path.read_text(encoding="utf-8"))
                self._send_json(data)
                return
            if parsed.startswith("/images/"):
                fname = Path(parsed).name
                fp = img_dir / fname
                if not fp.is_file():
                    self.send_error(404)
                    return
                body = fp.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self):
            parsed = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if parsed == "/api/save_frame":
                req = json.loads(raw.decode("utf-8"))
                img_id = int(req["image_id"])
                data = json.loads(ann_path.read_text(encoding="utf-8"))
                for im in data["images"]:
                    if int(im["id"]) == img_id:
                        im["reviewed"] = bool(req.get("reviewed", True))
                # Replace annotations for this image_id
                kept = [a for a in data["annotations"] if int(a["image_id"]) != img_id]
                next_id = max((int(a["id"]) for a in kept), default=0) + 1
                for b in req.get("boxes", []):
                    bx, by, bw, bh = [round(float(v), 1) for v in b["bbox"]]
                    kept.append(
                        {
                            "id": next_id,
                            "image_id": img_id,
                            "category_id": int(b["category_id"]),
                            "bbox": [bx, by, bw, bh],
                            "area": round(bw * bh, 1),
                            "iscrowd": 0,
                            "source": "human_reviewed",
                        }
                    )
                    next_id += 1
                data["annotations"] = kept
                ann_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
                self._send_json({"ok": True, "count": len(req.get("boxes", []))})
                return
            if parsed == "/api/export":
                data = json.loads(ann_path.read_text(encoding="utf-8"))
                info = export_coco_and_yolo(subset_dir, data)
                self._send_json(info)
                return
            self.send_error(404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local web label reviewer.")
    parser.add_argument("--subset-dir", type=Path, default=Path("data/labeling_subset"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--labels-dir", type=Path, default=None, help="COCO export dir (default derived from subset).")
    parser.add_argument("--yolo-root", type=Path, default=None, help="YOLO export dir (default derived from subset).")
    args = parser.parse_args()
    d_labels, d_yolo = default_export_roots(args.subset_dir)
    EXPORT_ROOTS["labels"] = args.labels_dir or d_labels
    EXPORT_ROOTS["yolo"] = args.yolo_root or d_yolo
    print(f"Export targets: COCO -> {EXPORT_ROOTS['labels']}, YOLO -> {EXPORT_ROOTS['yolo']}")

    if not (args.subset_dir / "annotations.json").is_file():
        raise FileNotFoundError(
            f"{args.subset_dir / 'annotations.json'} not found. Run scripts/prepare_labeling_subset.py first."
        )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.subset_dir))
    print(f"Label reviewer running at http://127.0.0.1:{args.port}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
