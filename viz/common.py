"""Shared constants and helpers for the plot_*.py scripts.

Categories:
- Paths                         (<variant>/out/ logs in, figures/ out)
- Palette                       (named colors)
- Hardware                      (cluster / GPU specs)
- General style                 (rcParams, figure, axis labels, titles, grid)
- MPI plot style                (annotations, dividers, colorbar, roofline)
"""
from pathlib import Path

import numpy as np
from matplotlib import font_manager

# ============================================================
# Paths
# ============================================================
ROOT    = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"


def latest(variant, pattern):
    """Most recent log in <variant>/out/ whose name matches `pattern`."""
    out = ROOT / variant / "out"
    paths = sorted(out.glob(pattern), key=lambda p: (p.stat().st_mtime, p.name))
    if not paths:
        raise SystemExit(f"no {pattern} in {out}")
    return paths[-1]


def save(fig, name):
    """Write figures/<name>.png."""
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    print("wrote", path.relative_to(ROOT))


# ============================================================
# Palette
# ============================================================
GREEN   = np.array([0x0B, 0xA1, 0x13]) / 255.0
TEAL    = np.array([0x00, 0x96, 0xd1]) / 255.0  # 0096d1
MAGENTA = np.array([0xBB, 0x00, 0xBB]) / 255.0
RED     = np.array([0xCC, 0x00, 0x00]) / 255.0

# dark-end ramp colors
DARK_TEAL = np.array([0x22, 0x22, 0x22]) / 255.0   # cuda block sweep
BLACK     = np.array([0x00, 0x00, 0x00]) / 255.0   # mpi strong scaling (both)
DARK_GRAY = np.array([0x33, 0x33, 0x33]) / 255.0   # mpi weak scaling

# ============================================================
# Hardware
# ============================================================
CPU_NAME         = "Intel Xeon Platinum 8360Y @ 2.40GHz"
CORES_PER_NODE   = 72
CORES_PER_SOCKET = 36
PER_CORE         = 29.8       # MLUPS, serial baseline
PER_SOCKET       = 711        # MLUPS, per-socket DRAM roofline
HBM_BW_GBS       = 900.0      # V100 HBM2 bandwidth

# ============================================================
# General style (shared by all plot scripts)
# ============================================================
# Lato if installed, else matplotlib's default sans-serif.
FONT_FAMILY   = ("Lato" if any(f.name == "Lato" for f in font_manager.fontManager.ttflist)
                 else "sans-serif")
FIG_FACECOLOR = "white"
FIGSIZE       = (10.0, 7.0)

AXIS_LABEL_FONTSIZE   = 14
AXIS_LABEL_FONTWEIGHT = "bold"
YLABEL_PAD            = 8

TITLE_FONTSIZE = 16
TITLE_PAD      = 14
TITLE_LOC      = "left"

# Grid (cuda size sweep + 3 mpi plots)
GRID_COLOR = "#eeeeee"
GRID_LW    = 0.8

# Legend (cuda size sweep, mpi strong scaling)
LEGEND_FONTSIZE = 14

# ============================================================
# MPI plot style (shared by the three plot_mpi_*.py scripts)
# ============================================================
TICK_LABEL_FONTSIZE = 12

# Colorbar
CBAR_FRACTION       = 0.04
CBAR_PAD            = 0.04
CBAR_LABEL_FONTSIZE = 12
CBAR_TICK_FONTSIZE  = 10

# Single-socket / multi-socket divider
DIVIDER_FONTSIZE   = 12
DIVIDER_TEXT_COLOR = "#666666"
DIVIDER_LINE_COLOR = "#aaaaaa"
DIVIDER_LINE_LW    = 1.0

# Annotations
ANNOTATION_FONTSIZE_SMALL = 12     # mpi weak scaling

# Roofline / ideal-line labels
ROOFLINE_TEXT_COLOR = "#c00"
ROOFLINE_FONTSIZE   = 12
ROOFLINE_LW         = 1.8

# Greyed-out curves (same alpha for SMALL and LARGE sizes)
GREYED_OUT_ALPHA = 0.15
