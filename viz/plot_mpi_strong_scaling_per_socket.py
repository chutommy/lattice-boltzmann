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
            if p in [64]:
                continue
            nodes = int(m[4]) if m[4] else 1
            ml = float(m[5])
            runs[(nx, ny, p, nodes)].append(ml)

med  = {k: float(np.median(v)) for k, v in runs.items()}
nrep = max(len(v) for v in runs.values())

SIZES = sorted({(nx, ny) for (nx, ny, _, _) in med}, key=lambda s: s[0] * s[1])
PROCS = sorted({p for (_, _, p, _) in med})
PMAX  = max(PROCS)

def n_sockets(p, nodes):
    return (p - 1) // CORES_PER_SOCKET + 1

# ----------------------------------------------------------------- theme
def size_ramp(n):
    return [tuple(BLACK + (TEAL - BLACK) * (k / (n - 1)))
            for k in range(n)]

def greyed_alpha(size):
    if size[0] in (200, 400, 800, 1000):
        return GREYED_OUT_ALPHA
    return 0.0

def is_greyed(size):
    return greyed_alpha(size) > 0.0

COLORS      = size_ramp(len(SIZES))
COLORS_RGBA = [(*BLACK, greyed_alpha(s)) if is_greyed(s) else (*c, 1.0)
               for c, s in zip(COLORS, SIZES)]
cmap        = ListedColormap(COLORS)
cmap_cbar   = ListedColormap(COLORS_RGBA)
norm        = BoundaryNorm(np.arange(len(SIZES) + 1) - 0.5, cmap.N)

# ----------------------------------------------------------------- figure
plt.rcParams.update({"font.family": FONT_FAMILY, "figure.facecolor": FIG_FACECOLOR})
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.set_xscale("log", base=2)
ax.set_yscale("log", base=2)

# per-socket DRAM roofline (flat asymptote) + per-core baseline
ax.axhline(PER_SOCKET, color=RED, lw=ROOFLINE_LW, zorder=2, ls="--")
ax.text(1.0, PER_SOCKET * 1.04, f"per-socket DRAM roofline = {PER_SOCKET} MLUPS",
        color=ROOFLINE_TEXT_COLOR, fontsize=ROOFLINE_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT, va="bottom", ha="left")

# ideal linear scaling per socket: p * PER_CORE / n_sockets(p), fully-packed sockets
ideal_xs = [1, CORES_PER_SOCKET, PMAX * 1.25]
ideal_ys = [PER_CORE, CORES_PER_SOCKET * PER_CORE, CORES_PER_SOCKET * PER_CORE]
ax.plot(ideal_xs, ideal_ys, color=RED, lw=ROOFLINE_LW, ls="-", zorder=2)
ax.text(5.5, 200, "baseline (linear)",
        color=ROOFLINE_TEXT_COLOR, fontsize=ROOFLINE_FONTSIZE,
        fontweight=AXIS_LABEL_FONTWEIGHT, va="bottom", ha="left", rotation=50,
        bbox=dict(facecolor="white", alpha=0.60, edgecolor="none", pad=1.5))

# single-node / multi-node divider
ax.axvspan(0.9, CORES_PER_NODE/2, color=TEAL, alpha=0.04, zorder=0)
ax.axvline(CORES_PER_NODE/2, color=DIVIDER_LINE_COLOR, lw=DIVIDER_LINE_LW, ls="-", zorder=2)
ax.text(CORES_PER_NODE/2 * 0.94, 30, "1 socket", color=DIVIDER_TEXT_COLOR, fontsize=DIVIDER_FONTSIZE, ha="right", va="bottom", rotation=90)
ax.text(CORES_PER_NODE/2 * 1.06, 30, "multi-socket", color=DIVIDER_TEXT_COLOR, fontsize=DIVIDER_FONTSIZE, ha="left", va="bottom", rotation=90)

ymax = 0
for (size, col) in zip(SIZES, COLORS):
    keys = sorted([k for k in med if k[:2] == size], key=lambda k: k[2])
    xs   = [k[2] for k in keys]
    ys   = [med[k] / n_sockets(k[2], k[3]) for k in keys]
    ymax = max(ymax, max(ys))
    if is_greyed(size):
        ax.plot(xs, ys, color=BLACK, lw=1.5, zorder=2, alpha=greyed_alpha(size))
    else:
        ax.plot(xs, ys, color=col, lw=2.0, zorder=2)
        ax.scatter(xs, ys, color=col, s=15, zorder=5)

# axes
TICK_POSITIONS = sorted((set(PROCS) - {32, 64}))
ax.set_xticks(TICK_POSITIONS)
ax.xaxis.set_major_locator(FixedLocator(TICK_POSITIONS))
ax.xaxis.set_major_formatter(FixedFormatter([str(p) for p in TICK_POSITIONS]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlim(0.9, PMAX * 1.25)
yticks = [32, 64, 128, 256, 512, 711, 1024]
ax.yaxis.set_major_locator(FixedLocator(yticks))
ax.yaxis.set_major_formatter(FixedFormatter([str(t) for t in yticks]))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_ylim(25, ymax * 1.25)
for i, lbl in enumerate(ax.get_xticklabels()):
    if i >= 6:
        lbl.set_rotation(40)
        lbl.set_ha("right") #type:ignore
ax.set_xlabel("MPI processes", fontsize=AXIS_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT, labelpad=YLABEL_PAD)
ax.set_ylabel("MLUPS per socket", fontsize=AXIS_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT, labelpad=YLABEL_PAD)
ax.grid(color=GRID_COLOR, lw=GRID_LW)
ax.tick_params(length=0, labelsize=TICK_LABEL_FONTSIZE)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

# colorbar = problem size
sm = plt.cm.ScalarMappable(cmap=cmap_cbar, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, fraction=CBAR_FRACTION, pad=CBAR_PAD)
cbar.set_label("Problem size", fontsize=CBAR_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT)
cbar.set_ticks(range(len(SIZES)))
cbar.set_ticklabels([f"{nx}\u00d7{ny}" for (nx, ny) in SIZES])
cbar.ax.tick_params(labelsize=CBAR_TICK_FONTSIZE, length=0)
cbar.outline.set_visible(False) #type:ignore

ax.set_title("MPI  Strong scaling :  per-socket throughput\n"
             f"{CPU_NAME}, lattice updates $\\geq 10^9$/proc, median of {nrep}",
             fontsize=TITLE_FONTSIZE, pad=TITLE_PAD, loc=TITLE_LOC)

save(fig, "mpi_strong_scaling_per_socket")
