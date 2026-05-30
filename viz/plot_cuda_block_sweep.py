#!/usr/bin/env python3
import re
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize

from common import *

# ----------------------------------------------------------------- load
PATH = latest("cuda/01_fp64_2_kernels", "block_sweep_*.out")
HBM_PEAK_MLUPS = HBM_BW_GBS / 288.0 * 1e3

# parse output
pat = re.compile(r"block_x=(\d+)\s+block_y=(\d+)\s+threads=(\d+)\s+wall_s=(\S+)\s+MLUPS=(\S+)")
runs = defaultdict(list)
with open(PATH) as f:
    for line in f:
        m = pat.search(line)
        if not m:
            continue
        if m[5] == "SKIP":   # > 1024 threads per block, left blank (NaN)
            continue
        bx, by = int(m[1]), int(m[2])
        runs[(bx, by)].append(float(m[5]))

# median over repeats
med = {k: np.nanmedian(v) for k, v in runs.items()}
nrep = max(len(v) for v in runs.values())
BX = sorted({k[0] for k in med})
BY = sorted({k[1] for k in med})

# metadata
logs = PATH.read_text()
grid_size_pat = re.compile(r"grid=(\d+)x(\d+)")
steps_pat = re.compile(r"steps=(\d+)")
gpu_pat = re.compile(r"CUDA GPU:\s*(.+)")
grid_size = 'x'.join(grid_size_pat.search(logs).groups()) # type:ignore
steps = steps_pat.search(logs).groups()[0] # type:ignore
gpu = gpu_pat.search(logs).group(1).strip() # type:ignore

# ----------------------------------------------------------------- matrix
M = np.full((len(BY), len(BX)), np.nan)
for i, by in enumerate(BY):
    for j, bx in enumerate(BX):
        M[i, j] = med.get((bx, by), np.nan)

vals = M[~np.isnan(M)]
VMIN = float(vals.min())
VPEAK = float(vals.max())
ROOFLINE = float(HBM_PEAK_MLUPS)
GAMMA = 3

# ----------------------------------------------------------------- colormap
def color_for_value(v):
    if v <= VMIN:
        return DARK_TEAL
    if v <= VPEAK:
        t = ((v - VMIN) / (VPEAK - VMIN)) ** GAMMA
        return DARK_TEAL + t * (TEAL - DARK_TEAL)
    t = (v - VPEAK) / (ROOFLINE - VPEAK)
    return TEAL + t * (RED - TEAL)

N = 4000
lut = np.array([color_for_value(p / (N - 1) * ROOFLINE) for p in range(N)])
cmap = ListedColormap(lut)
cmap.set_bad(color="#333")
norm = Normalize(vmin=0.0, vmax=ROOFLINE)

# ----------------------------------------------------------------- figure
plt.rcParams.update({"font.family": FONT_FAMILY, "figure.facecolor": FIG_FACECOLOR})
fig, ax = plt.subplots(figsize=FIGSIZE)
im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto", origin="lower")

# axes
ax.set_xticks(range(len(BX)))
ax.set_xticklabels(BX, fontsize=14)
ax.set_yticks(range(len(BY)))
ax.set_yticklabels(BY, fontsize=14)
ax.xaxis.set_ticks_position("bottom")
ax.xaxis.set_label_position("bottom")
ax.set_xlabel("blockDim.x", fontsize=AXIS_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT, labelpad=12)
ax.set_ylabel("blockDim.y", fontsize=AXIS_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT, labelpad=YLABEL_PAD)
ax.set_title(f"CUDA  Block-size sweep\n"
             f"{gpu}, grid {grid_size}, {steps} steps, median of {nrep}",
             fontsize=TITLE_FONTSIZE, pad=TITLE_PAD, loc=TITLE_LOC)

# white cell separators
ax.set_xticks(np.arange(-.5, len(BX), 1), minor=True)
ax.set_yticks(np.arange(-.5, len(BY), 1), minor=True)
ax.grid(which="minor", color="white", linewidth=1.2)
ax.tick_params(which="both", length=0)
for s in ("top", "right", "left", "bottom"):
    ax.spines[s].set_visible(False)

# annotate cells
peak_ij = np.unravel_index(np.nanargmax(M), M.shape)
for i in range(len(BY)):
    for j in range(len(BX)):
        v = M[i, j]
        if np.isnan(v):
            ax.text(j, i, "SKIP", ha="center", va="center",
                    color="#9a9a9a", fontsize=10, fontstyle="italic")
            ax.add_patch(plt.Rectangle((j-.5, i-.5), 1, 1, facecolor="none", # type:ignore
                         hatch="////", edgecolor="#555555", linewidth=0.4))
            continue
        rgb = color_for_value(v)
        lum = 0.299*rgb[0] + 0.587*rgb[1] + 0.114*rgb[2]
        is_peak = (i, j) == peak_ij
        ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                color="white",
                fontsize=12 if is_peak else 11)

i, j = peak_ij
ax.add_patch(plt.Rectangle((j-.5, i-.5), 1, 1, fill=False, # type:ignore
     edgecolor="white", linewidth=2.0))

# colorbar
cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04)
cbar.set_label("MLUPS", fontsize=CBAR_LABEL_FONTSIZE, fontweight=AXIS_LABEL_FONTWEIGHT)
cbar.set_ticks([0, VMIN, 1500, 2000, VPEAK, ROOFLINE])
cbar.set_ticklabels(["0", f"{VMIN:.0f}\n(min)\n", "1500", "2000",
                     f"{VPEAK:.0f}\n(peak)\n~{VPEAK/ROOFLINE:.0%}", f"{ROOFLINE:.0f}\n(roofline)"])
cbar.ax.tick_params(labelsize=12)
cbar.ax.axhline(VMIN,  color="white", linewidth=1.0, linestyle="--")
cbar.ax.axhline(VPEAK, color="white", linewidth=1.0, linestyle="--")

fig.tight_layout()
save(fig, "cuda_block_sweep")
