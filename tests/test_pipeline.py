"""Unit tests verifying all Stage 1-2, 1-3, 2-1, 2-2, and Tracking contracts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fogdet.dataset import fill_depth_holes, valid_ratio
from fogdet.defog import AODNet, DcpDefog, LearnedDefog, ResidualDehazeNet, build_defog
from fogdet.evaluate import compute_psnr_ssim, evaluate_coco_map, evaluate_mot_metrics
from fogdet.tracker import build_tracker, save_mot_tracks


def _dummy_frame(h: int = 120, w: int = 160) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(80, 220, size=(h, w, 3), dtype=np.uint8)


def test_depth_helpers():
    d = np.array([[0.0, 1.5], [2.5, 3.5]], dtype=np.float32)
    assert pytest.approx(valid_ratio(d), rel=1e-5) == 0.75
    filled_med = fill_depth_holes(d, method="median")
    assert (filled_med > 0).all()
    assert pytest.approx(filled_med[0, 0], rel=1e-5) == 2.5

    filled_inp = fill_depth_holes(d, method="inpaint")
    assert (filled_inp > 0).all()


@pytest.mark.parametrize("name", ["identity", "clahe", "dcp", "dcp_clahe", "clahe_dcp"])
def test_defog_contract(name: str):
    frame = _dummy_frame()
    blk = build_defog(name)
    out = blk(frame)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


def test_dcp_clahe_order_non_commutative():
    frame = _dummy_frame()
    out_dc = build_defog("dcp_clahe")(frame)
    out_cd = build_defog("clahe_dcp")(frame)
    assert out_dc.shape == frame.shape == out_cd.shape
    assert not np.array_equal(out_dc, out_cd)


def test_dcp_guided_filter_toggle():
    frame = _dummy_frame()
    out_gf = DcpDefog(use_guided_filter=True)(frame)
    out_raw = DcpDefog(use_guided_filter=False)(frame)
    assert out_gf.shape == frame.shape == out_raw.shape
    assert not np.array_equal(out_gf, out_raw)


def test_learned_defog_checkpoint_roundtrip(tmp_path: Path):
    ckpt = tmp_path / "aod.pt"
    model = AODNet()
    torch.save({"arch": "aodnet", "model": model.state_dict()}, ckpt)
    blk = LearnedDefog(checkpoint=str(ckpt), device="cpu")
    frame = _dummy_frame(64, 64)
    out = blk(frame)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8

    # Also test ResidualDehazeNet
    ckpt2 = tmp_path / "res.pt"
    model2 = ResidualDehazeNet(channels=16)
    x = torch.rand(1, 3, 64, 64)
    assert model2(x).shape == x.shape


def test_psnr_ssim():
    img = _dummy_frame()
    m = compute_psnr_ssim(img, img)
    assert m["ssim"] > 0.999


def test_coco_and_mot_evaluators(tmp_path: Path):
    gt = {
        "images": [{"id": 1, "file_name": "000001.png", "width": 160, "height": 120}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 10, 40, 60], "area": 2400, "iscrowd": 0}
        ],
        "categories": [{"id": 0, "name": "person"}],
    }
    det = [{"image_id": 1, "category_id": 0, "bbox": [10, 10, 40, 60], "score": 0.95}]
    gt_p = tmp_path / "gt.json"
    det_p = tmp_path / "det.json"
    gt_p.write_text(json.dumps(gt), encoding="utf-8")
    det_p.write_text(json.dumps(det), encoding="utf-8")
    res = evaluate_coco_map(gt_p, det_p, cat_ids=[0])
    assert res["mAP@50"] > 0.99
    assert res["mAP@50-95"] > 0.99

    # Test ByteTrack recovers a low-confidence detection on frame 2
    bt = build_tracker("bytetrack", high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.5, min_hits=1)
    tracks = {
        1: bt.update([(10, 10, 40, 60, 0.9, 0)]),
        2: bt.update([(12, 10, 40, 60, 0.2, 0)]),  # Low conf in heavy fog!
        3: bt.update([(14, 10, 40, 60, 0.85, 0)]),
    }
    assert len(tracks[2]) == 1
    assert tracks[1][0].track_id == tracks[2][0].track_id == tracks[3][0].track_id

    mot_p = tmp_path / "pred.txt"
    save_mot_tracks(tracks, mot_p)
    mot_res = evaluate_mot_metrics(mot_p, mot_p)
    assert mot_res["MOTA"] == pytest.approx(1.0)
    assert mot_res["IDF1"] == pytest.approx(1.0)
    assert mot_res["HOTA"] == pytest.approx(1.0)
    assert mot_res["IDSW"] == 0
