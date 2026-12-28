"""Shared drawing scale and data locations for the three main-text composites."""

import gzip
import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experience_mirage.config.base import OUTPUT, RESULTS

MKT = {"portbench": "PortBench", "sp500": "SP500", "ff49": "FF49"}
MODELS = {"hy3": "Hy3", "doubao_pro": "Doubao", "glm_5_3_flash": "GLM"}
METHODS = {"finmem": "FinMem", "reflexion": "Reflexion", "mem0": "Mem0", "agemem": "AgeMem"}
BLUE = "#2473D4"
INK = "#1C2025"
DARK = "#303A46"
GRAY = "#808080"
MID = "#8495A8"
LIGHT = "#D3DCE6"
GRID = "#D8DCE0"
ICE = "#E7F0FA"
M_COL = [BLUE, DARK, MID]
M_MARK = ["o", "s", "^"]
LS = ["-", (0, (3.1, 1.65)), (0, (1.4, 1.25))]
STYLE = {
    "font.family": "Arial",
    "font.size": 7.2,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "experience-mirage",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#51565D",
    "axes.linewidth": 0.55,
    "axes.axisbelow": True,
    "axes.unicode_minus": True,
    "axes.labelsize": 7.25,
    "axes.labelpad": 2.25,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "xtick.major.width": 0.52,
    "ytick.major.width": 0.52,
    "xtick.major.pad": 1.7,
    "ytick.major.pad": 1.75,
    "xtick.labelsize": 6.85,
    "ytick.labelsize": 6.85,
    "grid.color": GRID,
    "grid.linewidth": 0.4,
    "grid.linestyle": (0, (2, 2)),
    "lines.solid_capstyle": "round",
    "hatch.linewidth": 0.42,
}


def read_gz(path):
    with gzip.open(RESULTS / path, "rt", encoding="utf8") as file:
        return [json.loads(r) for r in file]


def signed(v, digits=1):
    return f"{v:+.{digits}f}".replace("-", "−")


def dot(label, c=INK, m="o", hollow=False):
    return Line2D(
        [],
        [],
        marker=m,
        ms=4.6,
        mfc="white" if hollow else c,
        ls="none",
        mec=c,
        mew=0.8 if hollow else 0.35,
        label=label,
    )


def stroke(label, c=BLUE, style="-"):
    return Line2D([], [], lw=1.45, color=c, ls=style, label=label)


def area(label, c, hatch=None):
    return Patch(fc=c, label=label, edgecolor="white" if hatch else "none", hatch=hatch, lw=0.24)


def data_key():
    return [stroke(label, col, style) for label, col, style in zip(MKT.values(), M_COL, LS)] + [
        dot(name, DARK, m) for name, m in zip(MODELS.values(), M_MARK)
    ]


class Plate:
    def __init__(self, h):
        self.w = 160 * 72 / 25.4
        self.h = h
        self.fig = plt.figure(figsize=(self.w / 72, self.h / 72), facecolor="white")

    def axis(self, x, y, w, h):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h])

    def label(self, x, y, t, size=7.4, bold=False, ha="center", **kwargs):
        self.fig.text(
            x / self.w,
            1 - y / self.h,
            t,
            fontsize=size,
            va="center",
            ha=ha,
            weight="bold" if bold else "normal",
            **kwargs,
        )

    def legend(self, items, x, y, size=7.1, gap=1.05, handle=1.25):
        self.fig.legend(
            handles=items,
            loc="center",
            bbox_to_anchor=(x / self.w, 1 - y / self.h),
            ncol=len(items),
            frameon=False,
            fontsize=size,
            handlelength=handle,
            borderaxespad=0,
            borderpad=0,
            handletextpad=0.38,
            columnspacing=gap,
        )

    def rule(self, y):
        self.fig.add_artist(
            Line2D(
                [0.006, 0.994],
                [1 - y / self.h] * 2,
                lw=0.48,
                color=LIGHT,
                transform=self.fig.transFigure,
            )
        )

    def titles(self, y, labels, coords=(76, 230, 382), size=7.55):
        for x, s in zip(coords, labels):
            self.label(x, y, s, size)

    def save(self, stem):
        folder = OUTPUT / "figures"
        (folder / "previews").mkdir(exist_ok=True, parents=True)
        self.fig.savefig(folder / f"{stem}.pdf")
        for ext in ("svg", "png"):
            self.fig.savefig(folder / "previews" / f"{stem}.{ext}", dpi=320)
        plt.close(self.fig)
