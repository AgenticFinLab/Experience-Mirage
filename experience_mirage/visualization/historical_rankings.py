"""Draw the historical trade and ranking comparisons from the frozen eligibility audit."""

import csv

import matplotlib

from experience_mirage.config.base import OUTPUT as OUTPUT_DIR
from experience_mirage.config.base import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Polygon

from .base import export_plot

HERE = OUTPUT_DIR / "figures"
PREVIEWS = HERE / "previews"
TABLE = RESULTS / "attribution" / "market_reference.csv"
INK, MUTED = "#172633", "#465767"
BLUE, ORANGE = "#245F83", "#AC442B"
LIGHT_BLUE, PALE_ORANGE = "#C8D9E2", "#F8E4D7"
MARKETS = ["PortBench", "SP500", "FF49"]
REFERENCES = [
    ("Unchanged holdings", "Hold", "#447999"),
    ("Constrained equal weight", "Equal weight", "#A2BAC8"),
    ("Neutral mean--variance", "Neutral MV", "#D2DCE1"),
    ("Inverse volatility", "Inverse vol.", "#D28C66"),
]


def read_rates():
    # Retain market-specific eligibility and the published 95% intervals.
    market_names = {"portbench": "PortBench", "ff49": "FF49", "sp500": "SP500"}
    names = {
        "hold": "Unchanged holdings",
        "equal": "Constrained equal weight",
        "neutral_mvo": "Neutral mean--variance",
        "invvol": "Inverse volatility",
    }
    estimates = {}
    with TABLE.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = market_names[row["dataset"]], names[row["reference"]]
            estimates[key] = tuple(
                round(100 * float(row[column]), 1)
                for column in ("disagreement", "d_ci_low", "d_ci_high")
            )
    return estimates


def figure():
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.2,
            "axes.labelsize": 7.7,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.55,
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.1,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    with (RESULTS / "figures" / "eligible-trades.tsv").open(encoding="utf-8", newline="") as stream:
        trades = list(csv.DictReader(stream, delimiter="\t"))
    fig = plt.figure(figsize=(6.38, 2.27), facecolor="white")
    ax = fig.add_axes([0.061, 0.245, 0.248, 0.705])
    ax.set_aspect("equal", adjustable="box")

    # Actual return minus contribution recovers the return to retaining the initial holdings.
    net = np.array([float(r["actual_net_return"]) for r in trades]) * 100
    credit = np.array([float(r["decision_contribution"]) for r in trades]) * 100
    hold = net - credit
    false_success = (net > 0) & (credit < 0)
    assert (len(trades), (net > 0).sum(), false_success.sum()) == (125, 93, 58)
    ax.add_patch(Polygon([(0, 0), (24, 0), (24, 24)], color=PALE_ORANGE, ec="none"))
    for mask, fill, stroke in [
        (~false_success, LIGHT_BLUE, BLUE),
        (false_success, "#D7825C", ORANGE),
    ]:
        ax.scatter(
            hold[mask],
            net[mask],
            s=8.8,
            color=fill,
            edgecolors=stroke,
            linewidth=0.36,
            alpha=0.89,
            zorder=4,
        )
    ax.plot([-12, 24], [-12, 24], color=INK, ls=(0, (4, 2)), lw=0.78, zorder=3)
    ax.axhline(0, color="#84909A", lw=0.55)
    ax.set(
        xlim=(-12, 24),
        ylim=(-12, 24),
        xticks=[-10, 0, 10, 20],
        yticks=[-10, 0, 10, 20],
        xlabel="Return from holding (%)",
        ylabel="Return after trading (%)",
    )
    # Attach a concrete recorded trade to the highlighted region.
    example = next(
        i
        for i, trade in enumerate(trades)
        if trade["source_policy"] == "historical_mvo" and trade["decision_date"] == "2019-03-01"
    )
    ax.plot(hold[example], net[example], "o", mfc="none", mec=ORANGE, ms=5.1, mew=0.9, zorder=5)
    ax.annotate(
        f"Trade {net[example]:+.2f}%\nHold {hold[example]:+.2f}%",
        xy=(hold[example], net[example]),
        xytext=(21.8, -4.0),
        ha="right",
        va="top",
        color=ORANGE,
        fontsize=6.8,
        linespacing=1.04,
        arrowprops={
            "arrowstyle": "-",
            "linewidth": 0.7,
            "color": ORANGE,
            "connectionstyle": "angle,angleA=0,angleB=-50,rad=0",
            "shrinkA": 1.6,
            "shrinkB": 2.6,
        },
    )
    ax.set_axisbelow(True)
    ax.grid(ls=(0, (1, 3)), lw=0.35, color="#BDCAD0")
    # Group all four references within each market, with one shared probability axis.
    rates = read_rates()
    bx = fig.add_axes([0.379, 0.251, 0.258, 0.568])
    offsets = [-0.294, -0.098, 0.098, 0.294]
    for (reference, label, color), offset in zip(REFERENCES, offsets):
        values = np.array([rates[market, reference] for market in MARKETS])
        mean, low, high = values.T
        pos = np.arange(3) + offset
        bx.bar(pos, mean, 0.178, color=color, edgecolor=INK, linewidth=0.45, zorder=2)
        bx.errorbar(
            pos,
            mean,
            yerr=[mean - low, high - mean],
            fmt="none",
            ecolor=INK,
            elinewidth=0.65,
            capsize=1.2,
            capthick=0.65,
            zorder=3,
        )
        if label in ("Hold", "Inverse vol."):
            bx.annotate(
                f"{mean[0]:.1f}",
                (pos[0], high[0]),
                xytext=(0, 1.6),
                textcoords="offset points",
                ha="center",
                fontsize=6.8,
                weight="bold",
                color=INK,
            )
    bx.set(
        ylim=(0, 84),
        xlim=(-0.55, 2.53),
        xticks=range(3),
        xticklabels=MARKETS,
        yticks=[0, 20, 40, 60, 80],
        ylabel="Opposite signs (%)",
    )
    bx.set_axisbelow(True)
    bx.grid(axis="y", ls=(0, (1, 3)), lw=0.4, color="#ADBBC3")
    for edge in ("top", "right"):
        bx.spines[edge].set_visible(False)
    bx.tick_params(axis="x", length=0, pad=4)
    handles = [
        Patch(facecolor=col, edgecolor=INK, lw=0.5, label=label) for _, label, col in REFERENCES
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.505, 0.975),
        ncol=2,
        frameon=False,
        fontsize=6.95,
        columnspacing=0.85,
        handlelength=1.0,
        handletextpad=0.35,
        labelspacing=0.16,
        borderaxespad=0,
    )

    # Compare membership in the two rankings at the same selection budget.
    cx = fig.add_axes([0.719, 0.251, 0.264, 0.693])
    cutoffs = np.arange(5, 51, 5)
    size = np.ceil(len(trades) * cutoffs / 100).astype(int)
    expected = size / len(trades) * 100
    cx.plot(cutoffs, expected, ls=(0, (3, 2)), lw=0.85, color="#707C82", zorder=2)

    for highest, color, marker in [(True, BLUE, "o"), (False, ORANGE, "s")]:
        ranked = [
            sorted(trades, key=lambda r: float(r[column]), reverse=highest)
            for column in ["actual_net_return", "decision_contribution"]
        ]
        common_counts = []
        for k in size:
            by_return, by_contribution = [
                {trade["decision_id"] for trade in ranking[:k]} for ranking in ranked
            ]
            common_counts.append(len(by_return & by_contribution))
        # The original audit reports these top/bottom decile and quintile overlaps.
        assert (common_counts[1], common_counts[3]) == ((3, 8) if highest else (0, 2))
        overlap = np.asarray(common_counts) / size * 100
        cx.plot(
            cutoffs,
            overlap,
            color=color,
            marker=marker,
            markersize=3.5 if highest else 4.0,
            mfc=color if highest else "none",
            mec=color,
            mew=0.8,
            lw=1.15,
            zorder=3,
        )

    cx.annotate(
        "3/13",
        (10, 100 * 3 / 13),
        xytext=(-2, -9.0),
        textcoords="offset points",
        color=BLUE,
        ha="center",
        fontsize=7.2,
    )
    cx.annotate(
        "0/13",
        (10, 0),
        xytext=(-1, 4.6),
        textcoords="offset points",
        color=ORANGE,
        ha="center",
        fontsize=7.2,
    )
    cx.annotate(
        "Top-ranked",
        (23, 32),
        xytext=(-2, 5.0),
        textcoords="offset points",
        color=BLUE,
        ha="center",
        fontsize=7.5,
    )
    cx.annotate(
        "Bottom-ranked",
        (38, 12.5),
        xytext=(0, -2.0),
        textcoords="offset points",
        color=ORANGE,
        ha="center",
        fontsize=7.5,
    )
    cx.set(
        xlim=(3, 52),
        ylim=(-2, 54),
        xticks=[10, 20, 30, 40, 50],
        yticks=[0, 10, 20, 30, 40, 50],
        xlabel="Fraction retained per ranking (%)",
        ylabel="Shared trades (%)",
    )
    cx.set_axisbelow(True)
    cx.grid(axis="y", ls=(0, (1, 3)), lw=0.4, color="#ADBBC3")
    cx.spines[["right", "top"]].set_visible(False)

    # Reference-style panel captions keep the three comparisons readable in order.
    for x, title in [
        (0.183, "(a)  Trade vs. hold returns"),
        (0.506, "(b)  Reference sensitivity"),
        (0.854, "(c)  Ranking overlap"),
    ]:
        fig.text(x, 0.044, title, ha="center", va="bottom", fontsize=9.3)
    return fig


def main():
    plot = figure()
    stem = "historical-trade-rankings"
    PREVIEWS.mkdir(exist_ok=True, parents=True)
    export_plot(plot, HERE, stem, dpi=280)
    plt.close(plot)
