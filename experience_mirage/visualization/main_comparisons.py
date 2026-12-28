"""Render the feedback, applicability and thinking comparisons from frozen estimates."""

import json

import matplotlib

from experience_mirage.config.base import OUTPUT as OUTPUT_DIR
from experience_mirage.config.base import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker

from .base import export_plot

ROOT = OUTPUT_DIR / "figures"
MARKETS = {"portbench": "PortBench", "sp500": "SP500", "ff49": "FF49"}
MODELS = {"hy3": "Hy3", "doubao_pro": "Doubao", "glm_5_3_flash": "GLM"}
METHODS = {"reflexion": "Reflexion", "mem0": "Mem0", "finmem": "FinMem", "agemem": "AgeMem"}
INK, MUTED, GRID = "#172633", "#465767", "#BBC6CF"
BLUE, CORAL = "#447999", "#B66342"


def configure():
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.3,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": MUTED,
            "axes.labelsize": 7.5,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.1,
            "axes.linewidth": 0.55,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.1,
            "ytick.major.size": 2.1,
            "xtick.major.pad": 2.1,
            "ytick.major.pad": 2.1,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "legend.frameon": False,
        }
    )


def zero_grid(ax):
    ax.axvline(0, color=MUTED, lw=0.65, zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.42, ls=(0, (1, 3)))
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def feedback(data):
    fig = plt.figure(figsize=(6.38, 2.10))
    body_bottom, body_height = 0.196, 0.700
    matrix = fig.add_axes([0.151, body_bottom, 0.281, body_height])
    fixed_axis = fig.add_axes([0.466, body_bottom, 0.206, body_height])
    summary = fig.add_axes([0.715, body_bottom, 0.277, body_height])
    settings = [(model, market) for market in MARKETS for model in MODELS]
    methods = ["finmem", "reflexion", "mem0", "agemem"]
    rolling = {
        (row["method_id"], row["model_id"], row["dataset"]): 100
        * row["cumulative_net_return_effect"]
        for row in data["rolling"]
        if row["category"] == "primary_clean"
    }
    values = np.array(
        [[rolling[method, model, market] for method in methods] for model, market in settings]
    )
    palette = LinearSegmentedColormap.from_list(
        "return_difference", ["#B85F43", "#FFFDF8", "#477A97"]
    )
    matrix.imshow(values, cmap=palette, norm=Normalize(-40, 40), aspect="auto")
    for (y, x), value in np.ndenumerate(values):
        matrix.text(
            x,
            y,
            f"{value:+.1f}",
            va="center",
            ha="center",
            fontsize=7.3,
            color="white" if abs(value) >= 28 else INK,
        )
    matrix.set(
        xticks=range(4),
        xticklabels=[METHODS[m] for m in methods],
        yticks=range(9),
        yticklabels=[MODELS[m] for m, _ in settings],
    )
    matrix.set_xticks(np.arange(-0.5, 4), minor=True)
    matrix.set_yticks(np.arange(-0.5, 9), minor=True)
    matrix.grid(which="minor", color="white", lw=0.9)
    matrix.tick_params(
        axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, labelsize=7.0
    )
    matrix.tick_params(which="both", length=0)
    matrix.spines[:].set_visible(False)
    for i, market in enumerate(MARKETS.values()):
        matrix.text(
            -0.228,
            i * 3 + 1,
            market,
            transform=matrix.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.3,
            weight="bold",
        )

    # Align the separate matched-holdings experiment to the market and model on each matrix row.
    fixed = {(row["model"], row["market"]): row for row in data["fixed"]}
    for y, (model, market) in enumerate(settings):
        row = fixed[model, market]
        mean, lo, hi = [float(row[k]) for k in ("mean", "simultaneous_lower", "simultaneous_upper")]
        resolved = hi < 0 or lo > 0
        color = "#AC442B" if resolved else MUTED
        fixed_axis.errorbar(
            mean,
            y,
            xerr=[[mean - lo], [hi - mean]],
            fmt="o",
            ms=4 if resolved else 3.5,
            mfc=color if resolved else "white",
            mec=color,
            mew=0.75,
            color=color,
            capsize=1.8,
            elinewidth=0.8,
        )
        if resolved:
            fixed_axis.annotate(
                f"{mean:.2f}",
                (mean, y),
                xytext=(1, 3.6),
                textcoords="offset points",
                ha="center",
                color=color,
                fontsize=6.9,
            )
    for boundary in (2.5, 5.5):
        fixed_axis.axhline(boundary, color=GRID, lw=0.5)
        matrix.axhline(boundary, color="white", lw=2.0)
    zero_grid(fixed_axis)
    fixed_axis.set(ylim=(8.5, -0.5), xlim=(-372, 206), xticks=[-300, -150, 0, 150], yticks=[])
    fixed_axis.tick_params(
        axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0
    )

    # The nine tiles count positive rolling contrasts; the mean retains their economic magnitude.
    summary.set(
        xlim=(0, 1),
        ylim=(8.5, -0.5),
        yticks=[],
        xticks=[0.45, 1],
        xticklabels=["Gains", "Mean (pp)"],
    )
    summary.tick_params(
        axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0
    )
    summary.get_xticklabels()[-1].set_ha("right")
    summary.spines[:].set_visible(False)
    for i, method in enumerate(methods):
        sample = values[:, i]
        gains = int((sample > 0).sum())
        y = 2 * i
        summary.text(0, y, METHODS[method], va="center", fontsize=7.4)
        summary.text(0.54, y, f"{gains}/{len(sample)}", va="center", ha="right", fontsize=7.6)
        summary.text(1, y, f"{sample.mean():+.2f}", va="center", ha="right", fontsize=7.6)
        for j in range(len(sample)):
            summary.barh(
                y + 0.57,
                0.079,
                left=0.003 + j * 0.094,
                height=0.25,
                color=BLUE if j < gains else "#DBC0B3",
                linewidth=0,
            )
    summary.axhline(7.35, color=GRID, lw=0.65)
    summary.text(0, 8, "Overall", va="center", weight="bold", fontsize=7.3)
    summary.text(
        0.54,
        8,
        f"{(values > 0).sum()}/{values.size}",
        ha="right",
        va="center",
        weight="bold",
        fontsize=7.3,
    )
    summary.text(
        1, 8, f"{values.mean():+.2f}", ha="right", va="center", weight="bold", fontsize=7.3
    )
    # Give each panel the same visible top and bottom, header baseline and caption baseline.
    for ax, note, title in (
        (matrix, "Cumulative return difference (pp)", "(a)  Rolling portfolios"),
        (fixed_axis, "One-month difference (bp)", "(b)  Matched holdings"),
        (summary, "3 markets × 3 models per method", "(c)  Rolling gains by method"),
    ):
        for edge in ("top", "bottom"):
            ax.spines[edge].set_visible(True)
            ax.spines[edge].set_color(MUTED)
            ax.spines[edge].set_linewidth(0.45)
        bounds = ax.get_position()
        center = bounds.x0 + bounds.width / 2
        fig.text(center, 0.127, note, ha="center", va="center", fontsize=7.4)
        fig.text(center, 0.047, title, ha="center", va="center", fontsize=8.9)
    return fig


def applicability(data):
    fig = plt.figure(figsize=(3.03, 2.96))
    left = fig.add_axes([0.182, 0.235, 0.339, 0.603])
    right = fig.add_axes([0.636, 0.235, 0.331, 0.603])
    lookup = {(r["provider_id"], r["dataset"]): r for r in data["selection"]}
    categories = [
        ("full_minus_no_memory", "inference", BLUE, "o"),
        ("full_minus_credit_only", "context", CORAL, "D"),
    ]

    # Pair the two controls per setting and separate study populations by market.
    labels, ticks = [], []
    for group, (market, name) in enumerate(MARKETS.items()):
        start = group * 4.1
        left.text(
            -0.025,
            start - 0.2,
            name,
            transform=left.get_yaxis_transform(),
            ha="right",
            va="center",
            weight="bold",
            fontsize=7.0,
        )
        for model_index, (model, short) in enumerate(MODELS.items()):
            row = lookup[model, market]
            y = start + model_index + 0.84
            labels.append(short)
            ticks.append(y)
            for arm, (path_key, local_key, color, marker) in enumerate(categories):
                pos = y + (arm - 0.5) * 0.44
                terminal = row["terminal"][path_key]
                ends = np.asarray(terminal["draw_values"]) * 100
                # Span the two actual draws; the point denotes the two-draw mean.
                left.plot(ends, [pos, pos], color=color, marker="|", ms=3.0, lw=0.8)
                left.plot(
                    100 * terminal["draw_mean"],
                    pos,
                    marker,
                    color=color,
                    mfc=color if arm == 0 else "white",
                    mew=0.72,
                    ms=3.1,
                )
                estimate = row["local_primary"][local_key]
                mean = estimate["mean"] * 10000
                lo, hi = np.asarray(estimate["stationary_block_bootstrap_95"]) * 10000
                right.errorbar(
                    mean,
                    pos,
                    xerr=[[mean - lo], [hi - mean]],
                    fmt=marker,
                    color=color,
                    mfc=color if arm == 0 else "white",
                    ms=3.1,
                    mew=0.7,
                    elinewidth=0.85,
                    capsize=1.65,
                )
        if group:
            for ax in (left, right):
                ax.axhline(start - 0.8, color=GRID, lw=0.4)
    for ax, names in ((left, ("No memory", "Credit only")), (right, ("Shuffled", "Masked"))):
        zero_grid(ax)
        ax.set_ylim(11.75, -0.7)
        # A legend belongs to its own experiment; the blue/orange arms differ across panels.
        handles = [
            Line2D(
                [], [], marker=m, color=c, mfc=c if i == 0 else "white", ls="none", ms=3.7, label=n
            )
            for i, (m, c, n) in enumerate(zip(("o", "D"), (BLUE, CORAL), names))
        ]
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(-0.08, 1.01),
            ncol=1,
            fontsize=7.0,
            labelspacing=0.18,
            handletextpad=0.2,
            handlelength=1,
            borderaxespad=0,
        )
    left.set(
        yticks=ticks,
        yticklabels=labels,
        xlim=(-52, 52),
        xticks=[-40, 0, 40],
        xlabel="Return gain (pp)",
    )
    right.set(yticks=[], xlim=(-63, 205), xticks=[0, 100, 200], xlabel="Utility (bp/month)")
    fig.text(0.34, 0.044, "(a)  Portfolio paths", ha="center", fontsize=8.4)
    fig.text(0.8, 0.044, "(b)  Local value", ha="center", fontsize=8.4)
    return fig


def thinking(data):
    fig = plt.figure(figsize=(3.03, 3.25))
    panel_height = 0.362
    counts = fig.add_axes([0.195, 0.616, 0.770, panel_height])
    regret = fig.add_axes([0.150, 0.159, 0.814, panel_height])
    counts.set(
        xlim=(-0.35, 51.5),
        ylim=(2.25, -1.04),
        yticks=range(3),
        yticklabels=MARKETS.values(),
        xticks=[],
    )
    counts.spines[:].set_visible(False)
    counts.tick_params(axis="y", length=0, pad=3)
    counts.text(0.3, -0.70, "Loss avoided", color="#245F83", va="bottom", fontsize=7.1)
    counts.text(19.4, -0.70, "Gain forgone", color="#AC442B", va="bottom", fontsize=7.1)
    counts.text(51.4, -0.70, "ΔU (bp)", ha="right", va="bottom", fontsize=7.1)

    # Each tile is one switch to ignore; its color encodes the sign of the discarded action.
    for i, market in enumerate(MARKETS):
        row = data["thinking"][market]["categories"]["to_ignore"]
        gained, lost = row["avoided_negative"], row["lost_positive"]
        for j in range(gained + lost):
            counts.barh(
                i + 0.08,
                0.78,
                left=j + 0.03,
                height=0.30,
                color=BLUE if j < gained else "#CB8A6A",
                linewidth=0,
            )
        counts.text(
            gained / 2,
            i - 0.13,
            f"{gained}/{row['n']}",
            ha="center",
            va="bottom",
            color="#245F83",
            fontsize=6.9,
        )
        counts.text(
            gained + lost / 2,
            i - 0.13,
            f"{lost}/{row['n']}",
            ha="center",
            va="bottom",
            color="#AC442B",
            fontsize=6.9,
        )
        counts.text(
            51.4, i + 0.03, f"{row['contribution_bp']:+.1f}", ha="right", va="center", fontsize=7.6
        )
    counts.set_xlabel("(a)  Value of switches to ignore", fontsize=8.5)

    # Equal-regret guides connect pairs with the same total loss relative to the best available choice.
    xmin, xmax = 20, 127
    ymin, ymax = 25, 214
    for total in (100, 150, 200, 250, 300):
        xs = np.array([xmin, xmax])
        regret.plot(xs, total - xs, color=GRID, lw=0.55, ls=(0, (3, 3)), zorder=0)
    regret.set(
        xlim=(xmin, xmax),
        ylim=(ymin, ymax),
        xticks=[25, 50, 75, 100, 125],
        yticks=[50, 100, 150, 200],
        xlabel="Loss below ignore (bp/month)",
        ylabel="Forgone gains (bp/month)",
    )
    regret.annotate(
        "",
        xy=(35, 199),
        xytext=(26, 199),
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1, shrinkA=0, shrinkB=0, mutation_scale=7),
    )
    regret.plot(26, 199, "o", ms=3.3, mfc="white", mec=INK, mew=0.8)
    regret.text(
        37,
        199,
        "Thinking off to on",
        va="center",
        fontsize=7.0,
        bbox=dict(fc="white", ec="none", pad=0.8),
    )
    labels = {"portbench": (86, 210), "sp500": (80, 69), "ff49": (27, 151)}
    for market, name in MARKETS.items():
        row = data["thinking"][market]
        costs = row["regret"]
        start = (
            costs["disabled"]["harmful_adoption_loss_bp"],
            costs["disabled"]["forgone_gain_bp"],
        )
        end = (costs["enabled"]["harmful_adoption_loss_bp"], costs["enabled"]["forgone_gain_bp"])
        lo, hi = row["interval"]
        color = "#245F83" if lo > 0 else "#AC442B" if hi < 0 else MUTED
        regret.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(
                arrowstyle="-|>", color=color, lw=1.5, shrinkA=0, shrinkB=0, mutation_scale=8
            ),
        )
        regret.plot(*start, "o", ms=3.8, mfc="white", mec=color, mew=1.0)
        estimate = TextArea(
            f"{name} {row['mean']:+.1f}", textprops=dict(color=color, fontsize=7.4, weight="bold")
        )
        interval = TextArea(f"[{lo:.1f}, {hi:.1f}]", textprops=dict(color=color, fontsize=6.9))
        label = VPacker(children=[estimate, interval], align="left", pad=0, sep=0.55)
        regret.add_artist(
            AnnotationBbox(
                label,
                labels[market],
                box_alignment=(0, 1),
                pad=0.10,
                bboxprops=dict(facecolor="white", edgecolor="none", alpha=1.0),
            )
        )
    # Panel captions use ordinary axis-label padding. Reserve the default
    # subplot spacing between the upper caption and the decorated lower axes.
    gap = plt.rcParams["axes.labelpad"] / (72 * fig.get_figheight())
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    lower = regret.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
    caption = counts.xaxis.label
    caption_height = caption.get_window_extent(renderer).height / fig.bbox.height
    caption_top = lower.y1 + plt.rcParams["figure.subplot.hspace"] * panel_height + caption_height
    counts.xaxis.set_label_coords(0.52, caption_top, transform=fig.transFigure)
    counts.set_position([0.195, caption_top + gap, 0.770, panel_height])
    fig.text(
        0.52, lower.y0 - gap, "(b)  Regret across all choices", ha="center", va="top", fontsize=8.5
    )
    return fig


def main():
    configure()
    snapshot = json.loads(
        (RESULTS / "figures" / "main_comparisons.json").read_text(encoding="utf-8")
    )
    previews = ROOT / "previews"
    previews.mkdir(exist_ok=True, parents=True)
    for stem, draw in [
        ("feedback-return-effects", feedback),
        ("applicability-returns", applicability),
        ("thinking-and-reuse", thinking),
    ]:
        fig = draw(snapshot)
        export_plot(fig, ROOT, stem, dpi=250)
        plt.close(fig)
