"""Redraw the Track B labeling comparison chart with plain-language set names.

Reads results/labeling_twotrack_comparison.json and writes
docs/figures/fig_labeling_twotrack_comparison_named.png (original figure untouched).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "results" / "labeling_twotrack_comparison.json").read_text())
SETS = [("v1 (120 imgs)", "Baseline (120)", "#94A3B8"),
        ("v2_orig (302 imgs)", "+ Our frames (302)", "#1D4ED8"),
        ("v2_orig+web (341 imgs)", "+ Web images (341)", "#059669")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 17})
fig, axes = plt.subplots(1, 2, figsize=(18, 5.6))


def bars(ax, groups, getter, title, ymax):
    x = np.arange(len(groups))
    w = 0.26
    for k, (key, name, col) in enumerate(SETS):
        vals = [getter(data[key], g) for g, _ in groups]
        b = ax.bar(x + (k - 1) * w, vals, w, label=name, color=col)
        ax.bar_label(b, fmt="%.1f", fontsize=13.5, padding=2, fontweight="bold")
    ax.set_xticks(x, [lab for _, lab in groups], fontsize=16)
    ax.set_title(title, fontsize=19, fontweight="bold", pad=10)
    ax.set_ylim(0, ymax)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=15, frameon=False)


bars(axes[0], [("identity", "Raw fog"), ("clahe", "CLAHE"), ("dcp", "DCP"), ("learned", "Learned")],
     lambda d, g: d["heavy"][g]["map50"], "Heavy fog: meat + icebox mAP@50 (%)", 72)
bars(axes[1], [(("heavy", "dcp", "meat50"), "Heavy DCP\nmeat"), (("heavy", "dcp", "icebox50"), "Heavy DCP\nicebox"),
               (("heavy", "identity", "map50"), "Heavy raw fog\nall"), (("clear", "identity", "map50"), "Clear air\nall")],
     lambda d, g: d[g[0]][g[1]][g[2]], "Per-class & clear-air check (mAP@50, %)", 84)
fig.tight_layout()
out = ROOT / "docs" / "figures" / "fig_labeling_twotrack_comparison_named.png"
fig.savefig(out, dpi=200)
print("wrote", out)
