#!/usr/bin/env python3
import re
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import NullLocator, FixedLocator, FixedFormatter

from common import *

# ----------------------------------------------------------------- load
PATH_1N = latest("mpi", "weak_scaling_1node_*.out")
PATH_MN = latest("mpi", "weak_scaling_multinode_*.out")

pat = re.compile(
    r"local_nx=(\d+)\s+local_ny=(\d+)\s+steps=\d+\s+p=(\d+)\s+"
    r"dx=\d+\s+dy=\d+\s+global_nx=\d+\s+global_ny=\d+\s+"
    r"(?:nodes=(\d+)\s+)?wall_s=\S+\s+MLUPS_total=(\S+)"
)
runs = defaultdict(list)
for PATH in [PATH_1N, PATH_MN]:
    with open(PATH) as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            lnx, lny, p = int(m[1]), int(m[2]), int(m[3])
            nodes = int(m[4]) if m[4] else 1
            ml = float(m[5])
            runs[(lnx, lny, p, nodes)].append(ml)

med  = {k: float(np.median(v)) for k, v in runs.items()}
nrep = max(len(v) for v in runs.values())

# organise: one weak-scaling curve per local tile size
SIZES = sorted({(lnx, lny) for (lnx, lny, _, _) in med}, key=lambda s: s[0] * s[1])
PROCS = sorted({p for (_, _, p, _) in med})
PMAX  = max(PROCS)

# ----------------------------------------------------------------- theme
def size_ramp(n):
    return [tuple(DARK_GRAY + (TEAL - DARK_GRAY) * (k / (n - 1)))
            for k in range(n)]

GREYED_OUT_SIZE = []

def is_greyed(size):
    return size[0] in GREYED_OUT_SIZE

COLORS      = size_ramp(len(SIZES))
COLORS_RGBA = [(*DARK_GRAY, GREYED_OUT_ALPHA) if is_greyed(s) else (*c, 1.0)
               for c, s in zip(COLORS, SIZES)]
cmap        = ListedColormap(COLORS)
cmap_cbar   = ListedColormap(COLORS_RGBA)
norm        = BoundaryNorm(np.arange(len(SIZES) + 1) - 0.5, cmap.N)

# ----------------------------------------------------------------- figure
plt.rcParams.update({"font.family": FONT_FAMILY, "figure.facecolor": FIG_FACECOLOR})
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.set_xscale("log", base=2)

# ideal weak scaling = flat 100 %
ax.axhline(100, color=RED, lw=ROOFLINE_LW, ls="-", zorder=2)
ax.text(1.0, 101.5, "ideal weak scaling (100%)", color=ROOFLINE_TEXT_COLOR, fontsize=ROOFLINE_FONTSIZE,
        fontweight=AXIS_LABEL_FONTWEIGHT, va="bottom", ha="left")

# memory-bound efficiency ceiling for saturated sockets (P >= 36):
#   max per-rank rate = PER_SOCKET / CORES_PER_SOCKET
#   E_max = (PER_SOCKET / CORES_PER_SOCKET) / PER_CORE * 100
E_MAX = PER_SOCKET / CORES_PER_SOCKET / PER_CORE * 100.0
ax.hlines(E_MAX, CORES_PER_SOCKET, PMAX * 1.1, color=RED, lw=ROOFLINE_LW, ls="--", zorder=2)
ax.text(PMAX * 1.05, E_MAX + 1.5, f"memory-bandwidth ceiling = {E_MAX:.0f}%",
        color=ROOFLINE_TEXT_COLOR, fontsize=ROOFLINE_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT, va="bottom", ha="right")

# single-node / multi-node divider
ax.axvspan(0.9, CORES_PER_NODE/2, color=TEAL, alpha=0.04, zorder=0)
ax.axvline(CORES_PER_NODE/2, color=DIVIDER_LINE_COLOR, lw=DIVIDER_LINE_LW, ls="-", zorder=2)
ax.text(CORES_PER_NODE/2 * 0.94, 2, "1 socket", color=DIVIDER_TEXT_COLOR, fontsize=DIVIDER_FONTSIZE, ha="right", va="bottom", rotation=90)
ax.text(CORES_PER_NODE/2 * 1.06, 2, "multi-socket", color=DIVIDER_TEXT_COLOR, fontsize=DIVIDER_FONTSIZE, ha="left", va="bottom", rotation=90)

plateau_vals = []
for (size, col) in zip(SIZES, COLORS):
    base = med[(*size, 1, 1)]
    keys = sorted([k for k in med if k[:2] == size], key=lambda k: k[2])
    xs   = [k[2] for k in keys]
    ys   = [100.0 * med[k] / (k[2] * base) for k in keys]
    plateau_vals.append(ys[-1])
    if is_greyed(size):
        ax.plot(xs, ys, color=DARK_GRAY, lw=1.5, zorder=4, alpha=GREYED_OUT_ALPHA)
    else:
        ax.plot(xs, ys, color=col, lw=2.0, zorder=4)
        ax.scatter(xs, ys, color=col, s=15, zorder=5)

# ----- annotations -----
ax.text(28, 78, "socket bandwidth\nsaturation", color="#005a9a", fontsize=ANNOTATION_FONTSIZE_SMALL, ha="right", va="bottom", style="italic")

# axes
TICK_POSITIONS = sorted((set(PROCS) - {32, 64}))
ax.set_xticks(TICK_POSITIONS)
ax.xaxis.set_major_locator(FixedLocator(TICK_POSITIONS))
ax.xaxis.set_major_formatter(FixedFormatter([str(p) for p in TICK_POSITIONS]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlim(0.9, PMAX * 1.1)
ax.set_ylim(0, 108)
ax.yaxis.set_major_locator(FixedLocator([0, 25, 48, 75, 100]))
for i, lbl in enumerate(ax.get_xticklabels()):
    if i >= 6:
        lbl.set_rotation(40)
        lbl.set_ha("right") #type:ignore
ax.set_xlabel("MPI processes", fontsize=AXIS_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT, labelpad=10)
ax.set_ylabel("Efficiency  [%]", fontsize=AXIS_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT, labelpad=YLABEL_PAD)
ax.grid(axis="y", color=GRID_COLOR, lw=GRID_LW)
ax.tick_params(length=0, labelsize=TICK_LABEL_FONTSIZE)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

# colorbar = local tile size
sm = plt.cm.ScalarMappable(cmap=cmap_cbar, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, fraction=CBAR_FRACTION, pad=CBAR_PAD)
cbar.set_label("Problem size per process", fontsize=CBAR_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT)
cbar.set_ticks(range(len(SIZES)))
cbar.set_ticklabels([f"{nx}\u00d7{ny}" for (nx, ny) in SIZES])
cbar.ax.tick_params(labelsize=CBAR_TICK_FONTSIZE, length=0)
cbar.outline.set_visible(False) #type:ignore

ax.set_title(f"MPI  Weak scaling\n"
             f"{CPU_NAME}, fixed work/process, median of {nrep}",
             fontsize=TITLE_FONTSIZE, pad=TITLE_PAD, loc=TITLE_LOC)

save(fig, "mpi_weak_scaling")
