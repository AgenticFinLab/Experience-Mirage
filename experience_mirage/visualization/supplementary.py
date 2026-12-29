"""Render manuscript Figures 7–13 from the frozen supplementary result snapshot."""

import json
from collections import Counter

import matplotlib

from experience_mirage.config.base import OUTPUT as OUTPUT_DIR
from experience_mirage.config.base import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from .base import export_plot
from .main_comparisons import read_gz

OUTPUT = OUTPUT_DIR / "figures"
MODELS = {"hy3": "Hy3", "doubao_pro": "Doubao", "glm_5_3_flash": "GLM"}
MARKETS = {"portbench": "PortBench", "sp500": "SP500", "ff49": "FF49"}
ARMS = {
    "debiased_reference": "Reference",
    "independent_rerender": "Rerender",
    "distance_swap": "Swap distance",
    "credit_masked": "Mask credit",
    "portfolio_cost_masked": "Mask holdings/cost",
    "transport_sign_flip": "Reverse sign",
}
INK, MUTED, GRID = "#1C2025", "#515B66", "#D8DCE0"
BLUE, DARK, GRAY = "#2473D4", "#303A46", "#8495A8"
MARKET_COLORS = {"PortBench": BLUE, "SP500": DARK, "FF49": GRAY}
MARKS = ["o", "s", "^"]


def style():
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.4,
            "text.color": INK,
            "axes.edgecolor": MUTED,
            "axes.labelsize": 7.6,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.55,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.1,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def axis(ax, direction):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=direction, color=GRID, lw=0.42, ls=(0, (1, 3)))
    ax.set_axisbelow(True)


def below(fig, ax, text, y, size=8.4):
    box = ax.get_position()
    fig.text((box.x0 + box.x1) / 2, y, text, ha="center", va="bottom", fontsize=size)


def legend(fig, handles, x, y, columns):
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(x, y),
        ncol=columns,
        fontsize=7.1,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.12,
        handletextpad=0.3,
        borderaxespad=0,
    )


def symbol(label, color, mark):
    return Line2D(
        [],
        [],
        marker=mark,
        color=color,
        markerfacecolor="white",
        linestyle="none",
        markersize=4,
        markeredgewidth=0.8,
        label=label,
    )


def historical(data):
    fig = plt.figure(figsize=(6.38, 2.20))
    a = fig.add_axes([0.072, 0.29, 0.415, 0.60])
    b = fig.add_axes([0.578, 0.29, 0.405, 0.60])
    rows = data["thresholds"]
    n = np.array([r["n"] for r in rows])
    totals = np.array([r["rate"] * 100 for r in rows])
    bounds = np.array([np.multiply(r["interval"], 100) for r in rows]).T

    # Stack each misclassification as a fraction of all qualifying trades.
    bottom = np.zeros(len(rows))
    for key, fill in [("false_success", "#8A9EB3"), ("false_failure", "#BBDCFF")]:
        counts = np.array([r[key] for r in rows])
        height = 100 * counts / n
        a.bar(range(4), height, bottom=bottom, width=0.58, facecolor=fill, edgecolor=INK, lw=0.55)
        for x, (base, h, count) in enumerate(zip(bottom, height, counts)):
            a.text(x, base + h / 2, str(count), va="center", ha="center", fontsize=7)
        bottom += height
    np.testing.assert_allclose(bottom, totals)
    a.errorbar(
        np.arange(4) + 0.20,
        totals,
        yerr=[totals - bounds[0], bounds[1] - totals],
        fmt="none",
        color=INK,
        lw=0.8,
        capsize=2.4,
        capthick=0.8,
    )
    a.set(
        xlim=(-0.65, 3.65),
        ylim=(0, 86),
        yticks=[0, 20, 40, 60, 80],
        xticks=range(4),
        xticklabels=[f"{r['threshold_bp']} bp\n({r['n']})" for r in rows],
        ylabel="Opposite signs (%)",
    )
    axis(a, "y")
    legend(
        fig,
        [
            Patch(fc="#8A9EB3", ec=INK, lw=0.5, label="False success"),
            Patch(fc="#BBDCFF", ec=INK, lw=0.5, label="False failure"),
        ],
        0.27,
        0.955,
        2,
    )

    # Keep the rolling nonzero-sign denominator explicit for each point.
    lookup = {(r["dataset"], r["model_id"]): r for r in data["reversals"]}
    for index, (model, mark, color) in enumerate(zip(MODELS, MARKS, [BLUE, DARK, GRAY])):
        for j, market in enumerate(MARKETS):
            r = lookup[market, model]
            y = j + (index - 1) * 0.24
            value = 100 * r["reversals"] / r["compared_decisions"]
            b.hlines(y, 0, value, color=color, linewidth=0.7, alpha=0.5)
            b.plot(value, y, mark, ms=4, mfc="white", mec=color, mew=0.8)
            b.annotate(
                f"{r['reversals']}/{r['compared_decisions']}",
                (value, y),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=6.8,
            )
    b.set(
        xlim=(0, 69),
        xticks=[0, 20, 40, 60],
        yticks=range(3),
        yticklabels=list(MARKETS.values()),
        ylim=(2.49, -0.49),
        xlabel="Disagreement (%)",
    )
    b.tick_params(axis="y", length=0)
    axis(b, "x")
    legend(
        fig,
        [
            symbol(name, color, mark)
            for name, color, mark in zip(MODELS.values(), [BLUE, DARK, GRAY], MARKS)
        ],
        0.78,
        0.955,
        3,
    )
    below(fig, a, "(a)  PortBench threshold sensitivity", 0.026)
    below(fig, b, "(b)  Rolling portfolio decisions", 0.026)
    return fig


def formation(data):
    fig = plt.figure(figsize=(3.0, 2.76))
    a = fig.add_axes([0.195, 0.605, 0.77, 0.308])
    b = fig.add_axes([0.195, 0.186, 0.77, 0.232])
    names = list(data["formation"])
    for model, name in enumerate(names):
        cases = data["formation"][name]
        # The four quadrants reproduce the two-by-two intervention for every case.
        for i, case in enumerate(cases):
            for channel, status in enumerate(case):
                y, x = divmod(channel, 2)
                pos = (i + (x - 1) * 0.35, model + (y - 1) * 0.35)
                fill = {"adopt": BLUE, "reject": "#EFF2F6", "FAILED": "#9BAABE"}[status]
                a.add_patch(Rectangle(pos, 0.34, 0.34, facecolor=fill, edgecolor=MUTED, lw=0.35))
                if status == "FAILED":
                    a.plot(pos[0] + 0.17, pos[1] + 0.17, "x", ms=2.7, mew=0.55, color=INK)
        valid = np.array([c for c in cases if "FAILED" not in c])
        total = 2 * len(valid)
        counts = [
            np.count_nonzero(valid[:, [0, 1]] != valid[:, [2, 3]]),
            np.count_nonzero(valid[:, [0, 2]] != valid[:, [1, 3]]),
        ]
        # Juxtapose switches at each stage over the same complete paired cases.
        values = 100 * np.array(counts) / total
        b.plot(values, [model] * 2, color=GRID, lw=1.25)
        for i, (value, count, mark, color) in enumerate(
            zip(values, counts, ["o", "D"], [BLUE, DARK])
        ):
            b.plot(value, model, mark, ms=3.8, mfc="white", mec=color, mew=0.85)
            b.annotate(
                f"{count}/{total}",
                (value, model),
                xytext=(4 if i == 0 else -4, 3.4),
                textcoords="offset points",
                va="center",
                ha="left" if i == 0 else "right",
                color=color,
                fontsize=6.9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.06},
            )
    a.set(xlim=(-0.55, 7.55), ylim=(2.5, -0.5), xticks=range(8), yticks=range(3), yticklabels=names)
    a.tick_params(length=0)
    a.spines[:].set_visible(False)
    legend(
        fig,
        [
            Patch(fc=BLUE, label="Adopt"),
            Patch(fc="#EFF2F6", ec=MUTED, lw=0.45, label="Reject"),
            Patch(fc="#9BAABE", hatch="xx", ec=MUTED, lw=0.4, label="Invalid"),
        ],
        0.56,
        0.964,
        3,
    )
    b.set(
        xlim=(-5, 105),
        ylim=(2.4, -0.4),
        xticks=[0, 25, 50, 75, 100],
        yticks=range(3),
        yticklabels=names,
    )
    b.tick_params(axis="y", length=0)
    axis(b, "x")
    below(fig, a, "(a)  Decisions in eight source cases", 0.493)
    below(fig, b, "(b)  Paired switch rate (%)", 0.013)
    legend(fig, [symbol("Formation", BLUE, "o"), symbol("Reuse", DARK, "D")], 0.60, 0.445, 2)
    return fig


def temporal(data):
    fig = plt.figure(figsize=(3.0, 2.05))
    model_marks = dict(zip(MODELS.values(), MARKS))
    positions = [(0.152, 0.275, 0.350, 0.53), (0.628, 0.275, 0.35, 0.53)]
    for j, (x, y, w, h) in enumerate(positions):
        ax = fig.add_axes([x, y, w, h])
        ticks, limits = ([-250, 0, 250], (-280, 430)) if j == 0 else ([-50, 0, 50], (-65, 70))
        for r in data["temporal"]:
            # Use a finer linear scale for the six stock-market settings.
            if (r["market"] == "PortBench") != (j == 0):
                continue
            c = MARKET_COLORS[r["market"]]
            ax.scatter(
                r["outcome"],
                r["contribution"],
                s=18,
                marker=model_marks[r["model"]],
                facecolor=c if r["market"] != "FF49" else "white",
                edgecolor=c,
                lw=0.85,
                zorder=4,
            )
        ax.plot(limits, limits, ls=(0, (3, 2)), color=GRAY, lw=0.6)
        ax.axhline(0, color=GRAY, lw=0.55)
        ax.axvline(0, color=GRAY, lw=0.55)
        ax.set(xlim=limits, ylim=limits, xticks=ticks, yticks=ticks, aspect="equal")
        ax.tick_params(labelsize=6.65)
        if j == 0:
            ax.set_ylabel("Contribution (pp)", labelpad=1)
        below(fig, ax, ["(a)  PortBench", "(b)  SP500 / FF49"][j], 0.021, 8.2)
    fig.text(0.566, 0.163, "Outcome feedback (pp)", ha="center", fontsize=7.4)
    legend(fig, [symbol(n, INK, m) for n, m in model_marks.items()], 0.55, 0.946, 3)
    legend(
        fig,
        [
            Patch(fc=BLUE, label="PortBench"),
            Patch(fc=DARK, label="SP500"),
            Patch(fc="white", ec=GRAY, lw=0.6, label="FF49"),
        ],
        0.53,
        0.853,
        3,
    )
    return fig


def _selection_counts(unit):
    # Pool the same two draws used for the archived invalid counts.
    model, market = unit["model"], unit["market"]
    actions = {arm: Counter() for arm in unit["invalid"]}
    for draw in (1, 2):
        for month in read_gz(f"reuse/paths/{model}/{market}-{draw}.jsonl.gz"):
            if month["status"] == "settled":
                for arm, counts in actions.items():
                    counts[month["local_controls"][arm]["choice"]["action"]] += 1

    # Invalid outputs were executed as ignore. Separate them from valid ignore choices.
    for arm, counts in actions.items():
        invalid, calls = unit["invalid"][arm]
        assert sum(counts.values()) == calls and counts["ignore"] >= invalid
        counts["ignore"] -= invalid
        counts["invalid"] = invalid
    return actions


def draws_and_failures(data):
    # Keep the same model and market on each row across both panels.
    fig = plt.figure(figsize=(6.38, 2.05))
    a = fig.add_axes([0.166, 0.207, 0.242, 0.66])
    arms = {"full": "Full", "shuffled_transport": "Shuffled", "state_masked": "Masked"}
    axes = [fig.add_axes([0.45 + 0.19 * i, 0.207, 0.13, 0.66]) for i in range(len(arms))]
    by_unit = {(r["market"], r["model"]): r for r in data["draws"]}
    colors = {"apply": DARK, "invert": "#8FA5BD", "ignore": "#E0E7EF", "invalid": BLUE}

    # The small vertical offsets keep nearly coincident draws visible.
    for i, (model, label) in enumerate(MODELS.items()):
        a.text(-87, i * 3 + 1, label, fontsize=7.25, ha="right", va="center", weight="bold")
        for j, (market, name) in enumerate(MARKETS.items()):
            row = i * 3 + j
            unit = by_unit[market, model]
            a.text(-52, row, name, ha="right", va="center", fontsize=7.05)
            x, y = np.array(unit["draw_values"]) * 100
            a.plot([x, y], [row - 0.19, row + 0.19], color=GRAY, lw=1.15)
            a.plot(x, row - 0.19, "o", ms=3.8, mfc="white", mec=DARK, mew=0.85)
            a.plot(y, row + 0.19, "o", ms=4.25, mfc=BLUE, mec="white", mew=0.35)

            # The rightmost segment and its label use all attempted calls as the denominator.
            counts = _selection_counts(unit)
            for ax, arm in zip(axes, arms):
                invalid, calls = unit["invalid"][arm]
                left = 0
                for action, color in colors.items():
                    width = 100 * counts[arm][action] / calls
                    ax.barh(row, width, left=left, height=0.67, color=color, lw=0)
                    left += width
                ax.text(
                    118,
                    row,
                    str(invalid),
                    ha="right",
                    va="center",
                    color=BLUE if invalid else MUTED,
                    fontsize=6.9,
                )
                ax.text(118, row, f"/{calls}", va="center", color=MUTED, fontsize=6.9)

    # Draw group boundaries through the shared labels and both panels.
    for ax in [a, *axes]:
        ax.set(ylim=(8.5, -0.5), yticks=[])
        ax.spines[["left", "right", "top"]].set_visible(False)
    for y in (2.5, 5.5):
        a.axhline(y, xmin=-0.68, xmax=3.46, color=GRID, lw=0.55, clip_on=False)
    a.set(xlim=(-48, 48), xticks=[-40, -20, 0, 20, 40])
    a.set_title("Full vs. no memory", fontsize=7.5, pad=2.5)
    a.grid(axis="x", color=GRID, lw=0.42, ls=(0, (2, 2)))
    a.set_axisbelow(True)
    a.axvline(0, color=GRAY, lw=0.75, zorder=1)
    for ax, title in zip(axes, arms.values()):
        ax.set(xlim=(0, 100), xticks=[0, 50, 100], xticklabels=["0", "50", "100%"])
        ax.set_title(title, fontsize=7.5, pad=2.5)
    legend(
        fig,
        [
            symbol("Draw 1", DARK, "o"),
            Line2D([], [], marker="o", color=BLUE, ls="none", ms=4, label="Draw 2"),
        ],
        0.287,
        0.968,
        2,
    )
    labels = ["Apply", "Invert", "Ignore", "Invalid (n/N)"]
    handles = [Patch(fc=color, label=name) for color, name in zip(colors.values(), labels)]
    legend(fig, handles, 0.72, 0.968, 4)
    below(fig, a, "(a)  Cumulative return difference (pp)", 0.01)
    fig.text(
        0.72, 0.01, "(b)  Choices and invalid outputs", ha="center", va="bottom", fontsize=8.4
    )
    return fig


def cues(data, model):
    fig = plt.figure(figsize=(3.00, 3.39))
    left = fig.add_axes([0.295, 0.162, 0.268, 0.80])
    right = fig.add_axes([0.650, 0.162, 0.331, 0.80])
    records = {(r["market"], r["condition"]): r for r in data["cues"] if r["model"] == model}
    ticks, labels = [], []
    for g, market in enumerate(MARKETS):
        offset = g * 7.8
        start = offset + 0.7
        ref = records[market, "debiased_reference"]["utility"] * 10000
        # The vertical reference segment uses the same original evidence condition within a market.
        right.vlines(ref, start - 0.42, start + 5.42, color=GRAY, lw=0.65, ls=(0, (2, 2)))
        left.text(
            -40,
            offset - 0.12,
            MARKETS[market],
            ha="right",
            va="center",
            weight="bold",
            fontsize=7.2,
        )
        for i, arm in enumerate(ARMS):
            row = records[market, arm]
            apply, invert, ignore = row["counts"]
            assert apply + invert + ignore == 48
            y = start + i
            ticks.append(y)
            labels.append(ARMS[arm])
            # Two opposing counts expose departures from apply, which is the remaining action.
            for count, sign, fill in [(invert, -1, "#546579"), (ignore, 1, "#A0C6F1")]:
                left.barh(y, sign * count, height=0.60, color=fill, ec="none")
                left.annotate(
                    str(count),
                    (sign * count, y),
                    xytext=(sign * 1.3, 0),
                    textcoords="offset points",
                    ha="left" if sign == 1 else "right",
                    va="center",
                    fontsize=6.5,
                    color=INK,
                )
            v = row["utility"] * 10000
            right.hlines(y, min(ref, v), max(ref, v), color="#A5B0BD", lw=0.85, zorder=1)
            right.plot(
                v,
                y,
                "D" if i == 0 else "o",
                mfc=BLUE if i == 0 else "white",
                mec=BLUE,
                ms=3.2,
                mew=0.75,
                zorder=2,
            )
            on_right = v >= ref and v < 80
            right.annotate(
                f"{v:+.1f}",
                (v, y),
                xytext=(2.8 if on_right else -2.8, 0),
                ha="left" if on_right else "right",
                va="center",
                textcoords="offset points",
                fontsize=6.65,
                color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.08},
            )
    left.axvline(0, color=MUTED, lw=0.55)
    right.axvline(0, color=MUTED, lw=0.55, zorder=0)
    left.set(
        xlim=(-41, 50),
        xticks=[-24, 0, 24],
        xticklabels=["24", "0", "24"],
        yticks=ticks,
        yticklabels=labels,
    )
    right.set(xlim=(-145, 150), xticks=[-100, 0, 100], yticks=[])
    for ax in [left, right]:
        ax.set_ylim(22.25, -0.56)
        ax.tick_params(axis="y", length=0, labelsize=6.7)
        axis(ax, "x")
        ax.spines["left"].set_visible(False)
    left.set_xlabel("Invert  ←   →  Ignore", fontsize=7.0)
    right.set_xlabel("bp / month", fontsize=7.0)
    below(fig, left, "(a)  Choices", 0.013, 8.2)
    below(fig, right, "(b)  Local utility", 0.013, 8.2)
    return fig


def main():
    style()
    data = json.loads((RESULTS / "figures" / "supplementary.json").read_text(encoding="utf-8"))
    with plt.rc_context({"axes.edgecolor": GRAY}):
        figures = {
            "historical-audits": historical(data),
            "temporal-retrieval-feedback": temporal(data),
            "draws-and-failures": draws_and_failures(data),
        }
    figures["formation-reuse-feedback"] = formation(data)
    figures.update({f"cue-{m}": cues(data, m) for m in MODELS})
    previews = OUTPUT / "previews"
    previews.mkdir(exist_ok=True, parents=True)
    for name, fig in figures.items():
        export_plot(fig, OUTPUT, name, dpi=220)
        plt.close(fig)
