#!/usr/bin/env python3
import re
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, FixedLocator, FixedFormatter

from common import *

# ----------------------------------------------------------------- theme
VARIANTS = [
    dict(name="FP 32   fused",      dir="cuda/04_fp32_fused",     bytes_per_update=72,  color=MAGENTA, marker="D", fc='none', marker_size=40),
    dict(name="FP 64   fused",      dir="cuda/03_fp64_fused",     bytes_per_update=144, color=TEAL,    marker="D", fc='full', marker_size=30),
    dict(name="FP 32   two-kernel", dir="cuda/02_fp32_2_kernels", bytes_per_update=144, color=TEAL,    marker="o", fc='none', marker_size=40),
    dict(name="FP 64   two-kernel", dir="cuda/01_fp64_2_kernels", bytes_per_update=288, color=GREEN,   marker="o", fc='full', marker_size=30),
]

# ----------------------------------------------------------------- load
pat  = re.compile(r"nx=(\d+)\s+ny=(\d+)\s+steps=(\d+)\s+wall_s=(\S+)\s+MLUPS=(\S+)")

def load_variant(v):
    path    = latest(v["dir"], "size_sweep_*.out")
    runs    = defaultdict(list)
    with open(path) as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            nx, ny = int(m[1]), int(m[2])
            ml = np.nan if m[5] == "SKIP" else float(m[5])
            runs[(nx, ny)].append(ml)
    med   = {k: float(np.nanmedian(vs)) for k, vs in runs.items()}
    keys  = sorted(med, key=lambda k: k[0] * k[1])
    sites = np.array([nx * ny for (nx, ny) in keys], float)
    ymed  = np.array([med[k] for k in keys], float)
    labels = [f"{nx}\u00d7{ny}" for (nx, ny) in keys]
    nrep  = max(len(vs) for vs in runs.values())
    return path, sites, ymed, labels, nrep

# metadata from primary variant
PATH0, SITES0, _, LABELS0, NREP = load_variant(VARIANTS[0])
logs  = PATH0.read_text()
gpu   = (re.search(r"CUDA GPU:\s*(.+)", logs) or [None, "GPU"])[1].strip()  # type:ignore
bm    = re.search(r"block=(\d+)x(\d+)", logs)
block = f"{bm[1]}x{bm[2]}" if bm else "?"

# ----------------------------------------------------------------- figure
plt.rcParams.update({"font.family": FONT_FAMILY, "figure.facecolor": FIG_FACECOLOR})
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.set_xscale("log")

y_top = max(HBM_BW_GBS / int(v["bytes_per_update"]) * 1e3 for v in VARIANTS) * 1.08

# fade roofline segments that overlap the data curves (per colour)
ROOFLINE_FADE = {
    id(GREEN): (22000, 800000),
    id(TEAL):  (22000, 800000),
}
X_LO, X_HI = float(SITES0[0]), float(SITES0[-1])

def draw_roofline(roof, color):
    fade = ROOFLINE_FADE.get(id(color))
    if fade is None:
        ax.axhline(roof, color=color, lw=1.6, ls="--", zorder=2)
        return
    a, b = max(X_LO, fade[0]), min(X_HI, fade[1])
    ax.plot([0, a], [roof, roof], color=color, lw=1.6, ls="--", zorder=2)
    ax.plot([a, b],    [roof, roof], color=color, lw=1.6, ls="--", zorder=2, alpha=0.25)
    ax.plot([b, X_HI], [roof, roof], color=color, lw=1.6, ls="--", zorder=2)

drawn_rooflines = set()
for v in VARIANTS:
    roofline = HBM_BW_GBS / int(v["bytes_per_update"]) * 1e3
    _, sites, ymed, _, _ = load_variant(v)

    # one roofline per unique value, drawn in the variant's colour
    if roofline not in drawn_rooflines:
        draw_roofline(roofline, v["color"])
        ax.text(sites.min(), roofline + 80,
                f"{roofline:.0f} MLUPS",
                color=v["color"], fontsize=14, fontweight="bold",
                va="bottom", ha="left")
        drawn_rooflines.add(roofline)

    # curve (plot carries the marker for the legend)
    ax.plot(sites, ymed, color=v["color"], lw=1.8, zorder=4, fillstyle=v["fc"],
            marker=v["marker"], markersize=np.sqrt(v["marker_size"]) * 1.4,
            markeredgecolor=v["color"], markeredgewidth=1.5, label=v["name"])

    # last-value label, anchored just right of the last point
    last_val  = ymed[-1]
    last_site = sites[-1]
    pct       = 100.0 * last_val / roofline
    ax.annotate(f"{last_val:.0f} MLUPS ({pct:.0f}%)",
                xy=(last_site, last_val), xytext=(10, 5 if v["dir"] == "cuda/03_fp64_fused" else
                                                     -5 if v["dir"] == "cuda/02_fp32_2_kernels" else 0),
                textcoords="offset points",
                fontsize=14, color=v["color"], fontweight="bold",
                ha="left", va="center", zorder=6)

# axes
ax.set_xticks(SITES0)
ax.xaxis.set_major_locator(FixedLocator(SITES0))  # type:ignore
ax.xaxis.set_major_formatter(FixedFormatter(LABELS0))
ax.xaxis.set_minor_locator(NullLocator())
for lbl in ax.get_xticklabels():
    lbl.set_rotation(40)
    lbl.set_ha("right")  # type:ignore
ax.set_ylim(0, y_top)
ax.set_xlabel("Problem size $= n_x \\cdot n_y$",
              fontsize=AXIS_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT, labelpad=10)
ax.set_ylabel("MLUPS", fontsize=AXIS_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT, labelpad=YLABEL_PAD)
ax.grid(axis="x", color=GRID_COLOR, lw=GRID_LW)
ax.tick_params(length=0, labelsize=13)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

leg = ax.legend(loc="upper right", fontsize=LEGEND_FONTSIZE, frameon=True,
                facecolor="white", edgecolor="none", handlelength=3.5,
                bbox_to_anchor=(1.15, 1))
leg.get_frame().set_alpha(1.0)

ax.set_title(f"CUDA  Problem-size sweep\n"
             f"{gpu}, block={block}, median of {NREP}",
             fontsize=TITLE_FONTSIZE, pad=TITLE_PAD, loc=TITLE_LOC)

save(fig, "cuda_size_sweep")
