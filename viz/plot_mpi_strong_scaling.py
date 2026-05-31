#!/usr/bin/env python3
import re
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import NullLocator, FixedLocator, FixedFormatter

from common import *

# ----------------------------------------------------------------- load
PATH_1N = latest("mpi", "strong_scaling_1node_*.out")
PATH_MN = latest("mpi", "strong_scaling_multinode_*.out")

pat = re.compile(
    r"nx=(\d+)\s+ny=(\d+)\s+steps=\d+\s+p=(\d+)\s+"
    r"(?:nodes=(\d+)\s+)?wall_s=\S+\s+MLUPS=(\S+)"
)
runs = defaultdict(list)
for PATH in [PATH_1N, PATH_MN]:
    with open(PATH) as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            nx, ny, p = int(m[1]), int(m[2]), int(m[3])
            nodes = int(m[4]) if m[4] else 1
            ml = float(m[5])
            runs[(nx, ny, p, nodes)].append(ml)

med  = {k: float(np.median(v)) for k, v in runs.items()}
nrep = max(len(v) for v in runs.values())

SIZES = sorted({(nx, ny) for (nx, ny, p, n) in med}, key=lambda s: s[0] * s[1])
PROCS = sorted({p for (_, _, p, _) in med})
PMAX  = max(PROCS)

# ----------------------------------------------------------------- theme
def size_ramp(n):
    return [tuple(BLACK + (TEAL - BLACK) * (k / (n - 1)))
            for k in range(n)]

GREYED_OUT_SIZE = [200, 400, 800, 1000]

def greyed_alpha(size):
    if size[0] in GREYED_OUT_SIZE:
        return GREYED_OUT_ALPHA
    return 0.0

COLORS      = size_ramp(len(SIZES))
COLORS_RGBA = [(*BLACK, greyed_alpha(s)) if s[0] in GREYED_OUT_SIZE else (*c, 1.0)
               for c, s in zip(COLORS, SIZES)]
cmap        = ListedColormap(COLORS)
cmap_cbar   = ListedColormap(COLORS_RGBA)
norm        = BoundaryNorm(np.arange(len(SIZES) + 1) - 0.5, cmap.N)

# ----------------------------------------------------------------- figure
plt.rcParams.update({"font.family": FONT_FAMILY, "figure.facecolor": FIG_FACECOLOR})
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.set_xscale("log", base=2)
ax.set_yscale("log", base=2)

# ideal linear speedup
ax.plot(PROCS, PROCS, color=RED, lw=ROOFLINE_LW, ls="-", zorder=2, label="ideal (linear)")

# Amdahl's law
AMDAHL_P  = 0.9993
amdahl_xs = np.geomspace(1, PMAX * 1.25, 200)
amdahl_ys = 1.0 / ((1.0 - AMDAHL_P) + AMDAHL_P / amdahl_xs)
ax.plot(amdahl_xs, amdahl_ys, color=RED, lw=ROOFLINE_LW, ls=":", zorder=2,
        label=f"Amdahl  $\\alpha = {AMDAHL_P}$")

# single-node / multi-node divider
ax.axvspan(0.9, CORES_PER_NODE/2, color=TEAL, alpha=0.04, zorder=0)
ax.axvline(CORES_PER_NODE/2, color=DIVIDER_LINE_COLOR, lw=DIVIDER_LINE_LW, ls="-", zorder=2)
ax.text(CORES_PER_NODE/2 * 0.94, 1.15, "1 socket", color=DIVIDER_TEXT_COLOR, fontsize=DIVIDER_FONTSIZE, ha="right", va="bottom", rotation=90)
ax.text(CORES_PER_NODE/2 * 1.06, 1.15, "multi-socket", color=DIVIDER_TEXT_COLOR, fontsize=DIVIDER_FONTSIZE, ha="left", va="bottom", rotation=90)

peak_speedup = 0
for (size, col) in zip(SIZES, COLORS):
    base = med[(*size, 1, 1)]
    keys = sorted([k for k in med if k[:2] == size], key=lambda k: k[2])
    xs   = [k[2] for k in keys]
    ys   = [med[k] / base for k in keys]
    peak_speedup = max(peak_speedup, max(ys))
    if size[0] in GREYED_OUT_SIZE:
        ax.plot(xs, ys, color=BLACK, lw=1.5, zorder=2, alpha=greyed_alpha(size))
    else:
        ax.plot(xs, ys, color=col, lw=2.0, zorder=2)
        ax.scatter(xs, ys, color=col, s=15, zorder=5)

# axes
TICK_POSITIONS = sorted((set(PROCS) - {32, 64}))
ax.set_xticks(TICK_POSITIONS)
ax.xaxis.set_major_locator(FixedLocator(TICK_POSITIONS))
ax.xaxis.set_major_formatter(FixedFormatter([str(p) for p in TICK_POSITIONS]))
ax.set_xlim(0.9, PMAX * 1.25)
yticks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
ax.yaxis.set_major_locator(FixedLocator(yticks))
ax.yaxis.set_major_formatter(FixedFormatter([str(t) for t in yticks]))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_ylim(0.9, peak_speedup * 1.3)
for i, lbl in enumerate(ax.get_xticklabels()):
    if i >= 6:
        lbl.set_rotation(40)
        lbl.set_ha("right") #type:ignore
ax.set_xlabel("MPI processes", fontsize=AXIS_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT, labelpad=YLABEL_PAD)
ax.set_ylabel("Speedup", fontsize=AXIS_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT, labelpad=YLABEL_PAD)
ax.grid(color=GRID_COLOR, lw=GRID_LW)
ax.tick_params(length=0, labelsize=TICK_LABEL_FONTSIZE)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

leg = ax.legend(loc="upper left", fontsize=LEGEND_FONTSIZE, frameon=False,
                handlelength=2.4, borderaxespad=0.8)
for t in leg.get_texts():
    t.set_color("#cc0000")
    t.set_fontweight("bold")

# colorbar = problem size
sm = plt.cm.ScalarMappable(cmap=cmap_cbar, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, fraction=CBAR_FRACTION, pad=CBAR_PAD)
cbar.set_label("Problem size", fontsize=CBAR_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT)
cbar.set_ticks(range(len(SIZES)))
cbar.set_ticklabels([f"{nx}\u00d7{ny}" for (nx, ny) in SIZES])
cbar.ax.tick_params(labelsize=CBAR_TICK_FONTSIZE, length=0)
cbar.outline.set_visible(False) #type:ignore

ax.set_title(f"MPI  Strong scaling\n"
             f"{CPU_NAME}, lattice updates $\\geq 10^9$/proc, median of {nrep}",
             fontsize=TITLE_FONTSIZE, pad=TITLE_PAD, loc=TITLE_LOC)

save(fig, "mpi_strong_scaling")
