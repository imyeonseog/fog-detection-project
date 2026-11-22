"""Training script for LearnedDefog (AOD-Net / ResidualDehazeNet).

Supports:
1) Scene-split paired training using synthetic fog scenes + clean original MP4s
   (strictly separated by scene to avoid frame leakage).
2) RESIDE-6K paired training (Kaggle public dataset `kmljts/reside-6k`).
3) Kaggle 12-hour session limit safety: saves checkpoint every epoch and stops
   cleanly before `time_limit_hours` (default 11.0h), with `--resume` support.

Usage:
    python -m fogdet.train_defog --config configs/train_learned_local.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .defog import build_learned_arch
from .utils import load_yaml, set_seed


class PairedImageFolderDataset(Dataset):
    """Paired (hazy, clear) dataset from two directories or an explicit list of image pairs."""

    def __init__(
        self,
        pairs: list[tuple[Path, Path]],
        crop_size: Optional[int] = 256,
        augment: bool = True,
    ):
        self.pairs = pairs
        self.crop_size = crop_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        hazy_p, clear_p = self.pairs[idx]
        hazy = cv2.imread(str(hazy_p), cv2.IMREAD_COLOR)
        clear = cv2.imread(str(clear_p), cv2.IMREAD_COLOR)
        if hazy is None or clear is None:
            raise IOError(f"Failed to load pair: {hazy_p}, {clear_p}")

        hazy = cv2.cvtColor(hazy, cv2.COLOR_BGR2RGB)
        clear = cv2.cvtColor(clear, cv2.COLOR_BGR2RGB)

        if hazy.shape[:2] != clear.shape[:2]:
            clear = cv2.resize(clear, (hazy.shape[1], hazy.shape[0]))

        if self.crop_size is not None:
            h, w = hazy.shape[:2]
            ch = min(self.crop_size, h)
            cw = min(self.crop_size, w)
            if self.augment:
                y0 = np.random.randint(0, h - ch + 1)
                x0 = np.random.randint(0, w - cw + 1)
            else:
                y0 = (h - ch) // 2
                x0 = (w - cw) // 2
            hazy = hazy[y0 : y0 + ch, x0 : x0 + cw]
            clear = clear[y0 : y0 + ch, x0 : x0 + cw]

        if self.augment and np.random.rand() < 0.5:
            hazy = np.ascontiguousarray(hazy[:, ::-1])
            clear = np.ascontiguousarray(clear[:, ::-1])

        hazy_t = torch.from_numpy(hazy).permute(2, 0, 1).float().div_(255.0)
        clear_t = torch.from_numpy(clear).permute(2, 0, 1).float().div_(255.0)
        return hazy_t, clear_t


def discover_reside_pairs(root_dir: Path) -> list[tuple[Path, Path]]:
    """Discover (hazy, GT) image pairs in RESIDE-6K layout."""
    hazy_dir = root_dir / "hazy"
    gt_dir = root_dir / "GT"
    if not hazy_dir.is_dir() or not gt_dir.is_dir():
        raise FileNotFoundError(f"Expected hazy/ and GT/ under {root_dir}")

    gt_map = {p.stem: p for p in gt_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    pairs: list[tuple[Path, Path]] = []
    for hp in sorted(hazy_dir.iterdir()):
        if hp.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        # Match exact stem or prefix before '_' (RESIDE ITS/OTS convention)
        cand = gt_map.get(hp.stem) or gt_map.get(hp.stem.split("_")[0])
        if cand is not None:
            pairs.append((hp, cand))
    return pairs


def prepare_scene_pairs_cache(
    dataset_root: Path,
    no_fog_root: Path,
    scene_mapping: dict[str, str],
    cache_dir: Path,
    stride: int = 5,
) -> list[tuple[Path, Path]]:
    """Extract clean frames from no_fog MP4s (cached as PNGs) and pair with hazy scene PNGs."""
    pairs: list[tuple[Path, Path]] = []
    for scene_name, no_fog_subdir in scene_mapping.items():
        hazy_dir = dataset_root / scene_name / "rgb"
        video_p = no_fog_root / no_fog_subdir / "original_rgb_no_fog.mp4"
        if not hazy_dir.is_dir() or not video_p.is_file():
            continue

        out_clean_dir = cache_dir / scene_name
        out_clean_dir.mkdir(parents=True, exist_ok=True)

        hazy_files = sorted(hazy_dir.glob("*.png"))[::stride]
        wanted_indices = [int(p.stem) - 1 for p in hazy_files]
        missing = [i for i in wanted_indices if not (out_clean_dir / f"{i + 1:06d}.png").is_file()]

        if missing:
            cap = cv2.VideoCapture(str(video_p))
            missing_set = set(missing)
            max_i = max(missing)
            cur = 0
            while cur <= max_i:
                ok, frame = cap.read()
                if not ok:
                    break
                if cur in missing_set:
                    cv2.imwrite(str(out_clean_dir / f"{cur + 1:06d}.png"), frame)
                cur += 1
            cap.release()

        for hp in hazy_files:
            cp = out_clean_dir / hp.name
            if cp.is_file():
                pairs.append((hp, cp))

    return pairs


def compute_batch_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred, target, reduction="mean").item()
    if mse <= 1e-10:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def train_defog_model(cfg: dict) -> dict:
    start_time = time.time()
    time_limit_s = float(cfg.get("time_limit_hours", 11.0)) * 3600.0

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    device_str = cfg.get("device", "cuda")
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_last = out_dir / "ckpt_last.pt"
    ckpt_best = out_dir / "ckpt_best.pt"

    mode = cfg.get("data_mode", "scene_pairs")
    if mode == "reside":
        train_pairs = discover_reside_pairs(Path(cfg["train_dir"]))
        val_pairs = discover_reside_pairs(Path(cfg["val_dir"]))
    elif mode == "scene_pairs":
        dataset_root = Path(cfg["dataset_root"])
        no_fog_root = Path(cfg["no_fog_root"])
        cache_dir = Path(cfg["clean_cache_dir"])
        stride = int(cfg.get("frame_stride", 5))
        train_pairs = prepare_scene_pairs_cache(
            dataset_root, no_fog_root, cfg["train_scenes"], cache_dir, stride=stride
        )
        val_pairs = prepare_scene_pairs_cache(
            dataset_root, no_fog_root, cfg["val_scenes"], cache_dir, stride=max(stride * 2, 10)
        )
    else:
        raise ValueError(f"Unknown data_mode: {mode}")

    if not train_pairs:
        raise RuntimeError("No training pairs found! Check your config paths.")

    crop_size = cfg.get("crop_size", 256)
    batch_size = int(cfg.get("batch_size", 16))
    num_workers = int(cfg.get("num_workers", 4))
    train_ds = PairedImageFolderDataset(train_pairs, crop_size=crop_size, augment=True)
    val_ds = PairedImageFolderDataset(val_pairs, crop_size=None, augment=False) if val_pairs else None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2) if val_ds else None

    arch = cfg.get("arch", "resdehaze")
    model = build_learned_arch(arch).to(device)
    lr = float(cfg.get("lr", 1e-3))
    epochs = int(cfg.get("epochs", 30))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.L1Loss()

    start_epoch = 0
    best_psnr = -1.0
    history: list[dict] = []

    resume_path = cfg.get("resume")
    if resume_path and Path(resume_path).is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optim" in ckpt:
            optimizer.load_state_dict(ckpt["optim"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_psnr = float(ckpt.get("best_psnr", -1.0))
        history = ckpt.get("history", [])
        print(f"[Resume] Loaded {resume_path} at epoch {start_epoch}, best_psnr={best_psnr:.2f}")

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for epoch in range(start_epoch, epochs):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for hazy, clear in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False):
            hazy = hazy.to(device, non_blocking=True)
            clear = clear.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(hazy)
                loss = criterion(pred, clear)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(n_batches, 1)

        val_psnr = 0.0
        if val_loader is not None:
            model.eval()
            psnrs = []
            with torch.no_grad():
                for hazy, clear in val_loader:
                    hazy = hazy.to(device)
                    clear = clear.to(device)
                    pred = model(hazy)
                    psnrs.append(compute_batch_psnr(pred, clear))
            val_psnr = float(np.mean(psnrs)) if psnrs else 0.0

        rec = {
            "epoch": epoch + 1,
            "train_l1": round(train_loss, 5),
            "val_psnr": round(val_psnr, 3),
            "lr": round(float(scheduler.get_last_lr()[0]), 6),
        }
        history.append(rec)
        print(
            f"Epoch {epoch + 1:02d}/{epochs} | train_L1={train_loss:.5f} | val_PSNR={val_psnr:.2f} dB"
        )

        payload = {
            "arch": arch,
            "model": model.state_dict(),
            "optim": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch + 1,
            "best_psnr": max(best_psnr, val_psnr),
            "history": history,
        }
        torch.save(payload, ckpt_last)
        if val_psnr >= best_psnr:
            best_psnr = val_psnr
            torch.save(payload, ckpt_best)

        # Kaggle 12-hour guard
        if time.time() - start_time > time_limit_s:
            print("시간 제한(11h)에 가까워 체크포인트를 저장하고 안전하게 중단합니다. 다음 세션에서 이어서 학습하세요.")
            break

    summary = {
        "arch": arch,
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "epochs_completed": len(history),
        "best_val_psnr": round(best_psnr, 3),
        "ckpt_best": str(ckpt_best),
        "ckpt_last": str(ckpt_last),
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LearnedDefog (AOD-Net / ResidualDehazeNet).")
    parser.add_argument("--config", required=True, help="Path to training YAML config.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume from.")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    if args.resume:
        cfg["resume"] = args.resume
    summary = train_defog_model(cfg)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
