"""Render paired choice changes under sign reversal and display changes."""

import matplotlib

from experience_mirage.config.base import OUTPUT as OUTPUT_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .base import export_plot

MODELS = {"hy3": "Hy3", "doubao_pro": "Doubao", "glm_5_3_flash": "GLM"}
MARKETS = {"portbench": "PortBench", "sp500": "SP500", "ff49": "FF49"}

# Reference versus sign reversal: unchanged, candidate, direction, both, use/ignore.
# The last entry counts complete changes after rerendering the reference display.
# 48 pairs per setting.
CHOICE_COUNTS = {
    ("hy3", "portbench"): (30, 7, 1, 1, 9, 27),
    ("hy3", "sp500"): (29, 5, 0, 0, 14, 26),
    ("hy3", "ff49"): (31, 4, 1, 1, 11, 13),
    ("doubao_pro", "portbench"): (29, 7, 2, 7, 3, 10),
    ("doubao_pro", "sp500"): (17, 7, 5, 16, 3, 15),
    ("doubao_pro", "ff49"): (25, 5, 6, 8, 4, 13),
    ("glm_5_3_flash", "portbench"): (10, 8, 5, 1, 24, 15),
    ("glm_5_3_flash", "sp500"): (12, 13, 0, 3, 20, 16),
    ("glm_5_3_flash", "ff49"): (13, 13, 2, 4, 16, 17),
}

INK, BLUE, DARK = "#1C2025", "#2473D4", "#303A46"
GRID, MUTED = "#D8DCE0", "#515B66"
ROOT = OUTPUT_DIR / "figures"


def configure():
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.5,
            "axes.labelsize": 7.6,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.55,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "hatch.linewidth": 0.4,
        }
    )


def chart_axis(ax, direction="x"):
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(length=2.2, width=0.55, pad=2)
    ax.grid(axis=direction, color=GRID, ls=(0, (1, 3)), lw=0.5)
    ax.set_axisbelow(True)


def settings_rows(ax):
    # Group each model's three markets with a small separation shared by both axes.
    markets = ["PortBench", "SP500", "FF49"]
    y = [3.55 * group + row for group in range(3) for row in range(3)]
    ax.set(ylim=(9.68, -0.62), yticks=y, yticklabels=markets * 3)
    ax.tick_params(axis="y", length=0, pad=2)
    for level in (2.79, 6.34):
        ax.axhline(level, color=GRID, lw=0.55)
    return y


def model_labels(ax, horizontal_position):
    for group, label in enumerate(MODELS.values()):
        ax.text(
            horizontal_position,
            3.55 * group + 1,
            label,
            ha="center",
            va="center",
            transform=ax.get_yaxis_transform(),
            rotation=90,
            weight="bold",
            fontsize=7.2,
        )


def export(fig, stem):
    previews = ROOT / "previews"
    previews.mkdir(exist_ok=True, parents=True)
    export_plot(fig, ROOT, stem, dpi=240)
    plt.close(fig)


def choice_changes():
    fig = plt.figure(figsize=(3.03, 2.65))
    ax = fig.add_axes([0.225, 0.160, 0.755, 0.683])
    chart_axis(ax)
    positions = settings_rows(ax)
    model_labels(ax, -0.262)
    categories = [
        ("Candidate", BLUE),
        ("Direction", DARK),
        ("Both", "#ACD3FF"),
        ("Use / ignore", "#8C9EB4"),
        ("Same", "#EBEFF4"),
    ]

    # Place the rerendering comparison on the same 48-pair scale as sign reversal.
    for pos, setting in zip(positions, ((m, k) for m in MODELS for k in MARKETS)):
        unchanged, *changed, rerender = CHOICE_COUNTS[setting]
        counts = [*changed, unchanged]
        assert sum(counts) == 48
        start = 0
        for count, (label, shade) in zip(counts, categories):
            ax.barh(pos, count, left=start, height=0.65, color=shade, edgecolor="white", lw=0.45)
            if count >= 5 and label != "Same":
                ax.text(
                    start + count / 2,
                    pos,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=6.55,
                    color="white" if label in ("Candidate", "Direction") else INK,
                )
            start += count
        ax.plot(rerender, pos - 0.405, marker="v", ms=3.8, color=INK, clip_on=False)
    ax.set(xticks=[0, 12, 24, 36, 48], xlim=(0, 48), xlabel="Paired choices (of 48)")
    ax.spines["left"].set_visible(False)
    handles = [Patch(facecolor=c, edgecolor=MUTED, lw=0.4, label=label) for label, c in categories]
    handles.append(
        Line2D([], [], marker="v", ms=3.8, color=INK, ls="none", label="Changed on rerender")
    )
    fig.legend(
        handles=handles,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.51, 1.0),
        frameon=False,
        fontsize=6.9,
        handlelength=0.9,
        columnspacing=0.69,
        handletextpad=0.35,
        labelspacing=0.35,
    )
    return fig


def main():
    configure()
    export(choice_changes(), "cue-choice-changes")
