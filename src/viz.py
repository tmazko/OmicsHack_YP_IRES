"""Shared plotting style, so every notebook in the repo looks like one document.

Colour is assigned to the **cell type**, never to the series' position in a
chart, so `mtubes` is the same blue everywhere it appears. The three hues are
the first three slots of a validated categorical palette: they are the set that
stays separable under colour-vision deficiency when every pair can appear
together (scatter, small multiples), which is exactly our case.

Import and call `use_style()` at the top of a notebook.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt

#: Cell type -> hue. Fixed. Do not reassign per chart.
CELL_COLORS = {
    "mtubes": "#257de0",  # blue
    "tcell": "#f47230",   # orange
    "hepa": "#00b894",    # aqua
}

CELL_LABELS = {
    "mtubes": "Myotubes",
    "tcell": "CD8+ T cells",
    "hepa": "Hepatocytes",
}

# Chart chrome: everything that is not data recedes.
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"

# Diverging pair for correlation matrices: warm/cool poles, neutral grey midpoint.
DIVERGING = ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f4a3a3", "#ec4647", "#a81f20"]
# Single-hue ramp for magnitude.
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def use_style() -> None:
    """Apply the project's matplotlib defaults."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.dpi": 110,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 9,
        "axes.edgecolor": BASELINE,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2.0,
        "lines.markersize": 4,
    })


def diverging_cmap():
    """Blue <-> red through a neutral grey, for correlation matrices."""
    return mpl.colors.LinearSegmentedColormap.from_list("ires_div", DIVERGING)


def sequential_cmap():
    """One hue, light to dark, for magnitude heatmaps."""
    return mpl.colors.LinearSegmentedColormap.from_list("ires_seq", SEQUENTIAL)


def note(ax, text, loc="upper left"):
    """A small secondary-ink annotation inside the axes."""
    xy = {"upper left": (0.02, 0.97), "upper right": (0.98, 0.97),
          "lower left": (0.02, 0.03), "lower right": (0.98, 0.03)}[loc]
    ax.text(*xy, text, transform=ax.transAxes, fontsize=8, color=INK_SECONDARY,
            ha="right" if "right" in loc else "left",
            va="top" if "upper" in loc else "bottom")
