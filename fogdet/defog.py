"""Dehazing 블록입니다. 모든 구현은 __call__(frame) -> frame 계약을 지킵니다.

네 가지 조건(identity, clahe, dcp, learned)이 모두 같은 입출력 계약:
    입력: (H, W, 3) uint8, BGR
    출력: (H, W, 3) uint8, BGR
을 지킵니다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class DefogBase:
    """입력도 출력도 (H, W, 3) uint8 BGR입니다. 이 시그니처를 바꾸지 마세요."""

    name = "base"

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class IdentityDefog(DefogBase):
    """아무것도 하지 않는 기준선입니다. 절대 빼지 마세요."""

    name = "identity"

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        return frame


class ClaheDefog(DefogBase):
    """W1에서 배운 CLAHE입니다. 밝기 채널의 대비만 국소적으로 늘립니다."""

    name = "clahe"

    def __init__(self, clip: float = 2.0, grid: int = 8):
        self.clip = clip
        self.grid = grid
        self.clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 60, eps: float = 1e-3) -> np.ndarray:
    """He et al. (2013) O(N) Guided Image Filter (single-channel float32 guide & src)."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    mean_Ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return mean_a * guide + mean_b


class DcpDefog(DefogBase):
    """Dark Channel Prior (He et al., 2009)입니다. 학습이 필요 없습니다.

    1) dark channel에서 가장 밝은 상위 0.1% 픽셀로 대기광 A를 추정합니다.
    2) 투과율을 추정합니다. t = 1 - omega * dark(I / A)
    3) guided filter로 t를 정제하고 J = (I - A) / max(t, t0) + A 로 복원합니다.
    """

    name = "dcp"

    def __init__(
        self,
        patch: int = 15,
        omega: float = 0.95,
        t0: float = 0.1,
        top_percent: float = 0.001,
        guided_radius: int = 60,
        guided_eps: float = 1e-3,
        use_guided_filter: bool = True,
        airlight_cap: float = 0.98,
    ):
        self.patch = patch
        self.omega = omega
        self.t0 = t0
        self.top_percent = top_percent
        self.guided_radius = guided_radius
        self.guided_eps = guided_eps
        self.use_guided_filter = use_guided_filter
        self.airlight_cap = airlight_cap
        self._kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.patch, self.patch))

    def dark_channel(self, img_float: np.ndarray) -> np.ndarray:
        min_ch = img_float.min(axis=2)
        return cv2.erode(min_ch, self._kernel)

    def estimate_airlight(self, img_float: np.ndarray, dark: np.ndarray) -> np.ndarray:
        h, w = dark.shape
        num_pixels = max(1, int(h * w * self.top_percent))
        dark_flat = dark.ravel()
        img_flat = img_float.reshape(-1, 3)

        # Select top 0.1% brightest pixels in the dark channel
        top_indices = np.argpartition(dark_flat, -num_pixels)[-num_pixels:]
        # Among those candidates, pick the mean of the brightest intensities (He et al. 2009)
        candidates = img_flat[top_indices]
        intensity = candidates.mean(axis=1)
        best_idx = int(np.argmax(intensity))
        airlight = np.clip(candidates[best_idx], 1e-3, self.airlight_cap)
        return airlight.astype(np.float32)

    def estimate_transmission(self, img_float: np.ndarray, airlight: np.ndarray) -> np.ndarray:
        normalized = img_float / airlight.reshape(1, 1, 3)
        t_raw = 1.0 - self.omega * self.dark_channel(normalized)
        return np.clip(t_raw, 0.0, 1.0).astype(np.float32)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        img = frame.astype(np.float32) / 255.0

        # 1) Dark channel & atmospheric light A
        dark = self.dark_channel(img)
        airlight = self.estimate_airlight(img, dark)

        # 2) Raw transmission map t(x)
        t = self.estimate_transmission(img, airlight)

        # 3) Guided filter refinement (toggleable for halo ablation)
        if self.use_guided_filter:
            guide = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            t = guided_filter(guide, t, radius=self.guided_radius, eps=self.guided_eps)

        t_clamped = np.maximum(t, self.t0)[:, :, np.newaxis]
        recovered = (img - airlight.reshape(1, 1, 3)) / t_clamped + airlight.reshape(1, 1, 3)
        recovered = np.clip(recovered * 255.0, 0, 255).astype(np.uint8)
        return recovered


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class AODNet(nn.Module):
        """All-in-One Dehazing Network (Li et al., ICCV 2017).

        Reformulates atmospheric scattering into a single K(x) map:
            J(x) = ReLU(K(x) * I(x) - K(x) + 1)
        Ultra-lightweight (~1.7K params), fast enough for real-time 720p inference on T4/RTX 4060.
        """

        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)
            self.conv2 = nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1)
            self.conv3 = nn.Conv2d(6, 3, kernel_size=5, stride=1, padding=2)
            self.conv4 = nn.Conv2d(6, 3, kernel_size=7, stride=1, padding=3)
            self.conv5 = nn.Conv2d(12, 3, kernel_size=3, stride=1, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x1 = F.relu(self.conv1(x))
            x2 = F.relu(self.conv2(x1))
            cat1 = torch.cat((x1, x2), dim=1)
            x3 = F.relu(self.conv3(cat1))
            cat2 = torch.cat((x2, x3), dim=1)
            x4 = F.relu(self.conv4(cat2))
            cat3 = torch.cat((x1, x2, x3, x4), dim=1)
            k = F.relu(self.conv5(cat3))
            out = F.relu(k * x - k + 1.0)
            return torch.clamp(out, 0.0, 1.0)

    class ResidualDehazeNet(nn.Module):
        """Lightweight multi-scale residual dehazing CNN (~85K params).

        Stronger representation than vanilla AOD-Net while still real-time on T4 / RTX 4060.
        Predicts residual delta_J added to input hazy image: J = clamp(I + f(I), 0, 1).
        """

        def __init__(self, channels: int = 32) -> None:
            super().__init__()
            self.head = nn.Sequential(
                nn.Conv2d(3, channels, 3, padding=1),
                nn.ReLU(inplace=True),
            )
            self.enc1 = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, 3, padding=1),
            )
            self.down = nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1)
            self.mid = nn.Sequential(
                nn.ReLU(inplace=True),
                nn.Conv2d(channels * 2, channels * 2, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels * 2, channels * 2, 3, padding=1),
                nn.ReLU(inplace=True),
            )
            self.up = nn.Conv2d(channels * 2, channels, 3, padding=1)
            self.dec = nn.Sequential(
                nn.Conv2d(channels * 2, channels, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, 3, 3, padding=1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h0 = self.head(x)
            h1 = F.relu(h0 + self.enc1(h0))
            d = self.down(h1)
            m = self.mid(d)
            u = F.interpolate(m, size=h1.shape[-2:], mode="bilinear", align_corners=False)
            u = F.relu(self.up(u))
            residual = self.dec(torch.cat([h1, u], dim=1))
            return torch.clamp(x + residual, 0.0, 1.0)

except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    AODNet = None  # type: ignore
    ResidualDehazeNet = None  # type: ignore


def build_learned_arch(arch: str = "aodnet"):
    if torch is None:
        raise ImportError("PyTorch is required for LearnedDefog.")
    key = arch.lower()
    if key == "aodnet":
        return AODNet()
    if key in ("resdehaze", "residual", "light_res"):
        return ResidualDehazeNet(channels=32)
    raise ValueError(f"Unknown learned dehazing architecture: {arch}")


class LearnedDefog(DefogBase):
    """AOD-Net / 경량 ResidualDehazeNet 모델을 붙이는 자리입니다.

    체크포인트를 로드하고 BGR uint8 입출력 계약을 그대로 유지하며 추론합니다.
    """

    name = "learned"

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        device: str = "cuda",
        arch: str = "aodnet",
        use_fp16: bool = False,
    ):
        if torch is None:
            raise ImportError("PyTorch is required for LearnedDefog.")
        self.checkpoint = checkpoint
        self.arch = arch
        self.use_fp16 = use_fp16
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.model = None

        if checkpoint is not None:
            self.load_checkpoint(checkpoint)

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        ckpt_p = Path(checkpoint_path)
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"LearnedDefog checkpoint not found: {ckpt_p}")
        ckpt = torch.load(ckpt_p, map_location=self.device, weights_only=False)
        arch = ckpt.get("arch", self.arch) if isinstance(ckpt, dict) else self.arch
        self.arch = arch
        model = build_learned_arch(arch).to(self.device)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state)
        model.eval()
        if self.use_fp16 and self.device.type == "cuda":
            model = model.half()
        self.model = model

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError(
                "LearnedDefog 체크포인트가 로드되지 않았습니다. "
                "먼저 `python -m fogdet.train_defog`로 학습 후 checkpoint 경로를 설정하세요."
            )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(self.device)
        if self.use_fp16 and self.device.type == "cuda":
            tensor = tensor.half()
        with torch.no_grad():
            out = self.model(tensor)
        out_np = (
            out.squeeze(0).float().clamp_(0.0, 1.0).mul_(255.0).byte().permute(1, 2, 0).cpu().numpy()
        )
        return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)


class DcpClaheDefog(DefogBase):
    """물리적 안개 제거(DCP + Guided Filter) 후 과암부화된 암부 대비를 CLAHE로 복원하는 직렬 조합(DCP -> CLAHE)."""

    name = "dcp_clahe"

    def __init__(
        self,
        patch: int = 15,
        omega: float = 0.95,
        t0: float = 0.1,
        guided_radius: int = 60,
        guided_eps: float = 1e-3,
        use_guided_filter: bool = True,
        clip: float = 1.8,
        grid: int = 8,
    ):
        self.dcp = DcpDefog(
            patch=patch,
            omega=omega,
            t0=t0,
            guided_radius=guided_radius,
            guided_eps=guided_eps,
            use_guided_filter=use_guided_filter,
        )
        self.clahe = ClaheDefog(clip=clip, grid=grid)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        dehazed = self.dcp(frame)
        return self.clahe(dehazed)


class ClaheDcpDefog(DefogBase):
    """역순 대조군(CLAHE -> DCP): 안개 낀 상태에서 히스토그램 대비를 먼저 늘린 뒤 DCP를 수행합니다."""

    name = "clahe_dcp"

    def __init__(
        self,
        clip: float = 1.8,
        grid: int = 8,
        patch: int = 15,
        omega: float = 0.95,
        t0: float = 0.1,
        guided_radius: int = 60,
        guided_eps: float = 1e-3,
        use_guided_filter: bool = True,
    ):
        self.clahe = ClaheDefog(clip=clip, grid=grid)
        self.dcp = DcpDefog(
            patch=patch,
            omega=omega,
            t0=t0,
            guided_radius=guided_radius,
            guided_eps=guided_eps,
            use_guided_filter=use_guided_filter,
        )

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        boosted = self.clahe(frame)
        return self.dcp(boosted)


REGISTRY = {
    c.name: c
    for c in (IdentityDefog, ClaheDefog, DcpDefog, DcpClaheDefog, ClaheDcpDefog, LearnedDefog)
}


def build_defog(name: str, **kwargs) -> DefogBase:
    """설정 파일의 문자열 하나로 블록을 갈아 끼웁니다."""
    if name not in REGISTRY:
        raise KeyError(f"모르는 defog 이름입니다: {name}. 가능한 값: {list(REGISTRY)}")
    return REGISTRY[name](**kwargs)
