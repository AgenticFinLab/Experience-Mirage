"""Render the thinking-enabled evidence study and the paired cue-study diagnostics."""

import matplotlib

from experience_mirage.config.base import OUTPUT as OUTPUT_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .base import export_plot

MODELS = {"hy3": "Hy3", "doubao_pro": "Doubao", "glm_5_3_flash": "GLM"}
MARKETS = {"portbench": "PortBench", "sp500": "SP500", "ff49": "FF49"}

# Each thinking-enabled record stores (mean, lower, upper) for evidence response,
# presentation response and original-minus-reversed utility (bp/month), respectively.
# enabled cells with 24 target months.
ENABLED = {
    ("hy3", "portbench"): (
        (0.3489583333333333, 0.16647685185185185, 0.560590277777778),
        (-0.078125, -0.13125, -0.021739130434782608),
        (36.71344210464529, -73.99628821881383, 190.30742885093298),
    ),
    ("hy3", "sp500"): (
        (0.4791666666666667, 0.3527417911609088, 0.6193721064814816),
        (0.11979166666666667, 0.01, 0.25),
        (55.44905911233497, 16.053849470175372, 92.52615327034468),
    ),
    ("hy3", "ff49"): (
        (0.3489583333333333, 0.2122752192982456, 0.4883559727309731),
        (0.020833333333333332, -0.0625, 0.10119977678571415),
        (-17.257534826820415, -54.55054066645487, 18.710582569592123),
    ),
    ("doubao_pro", "portbench"): (
        (0.109375, 0.0, 0.26065393518518554),
        (0.026041666666666668, -0.018518518518518517, 0.09868421052631579),
        (12.81569326242513, -1.5821427885468093, 30.21130260054467),
    ),
    ("doubao_pro", "sp500"): (
        (0.140625, 0.017721560846560847, 0.28419444444444464),
        (0.005208333333333333, -0.013392857142857142, 0.027777777777777776),
        (5.4284743145746175, -46.16205755309896, 56.74031630613004),
    ),
    ("doubao_pro", "ff49"): (
        (0.19270833333333334, 0.04898981227106227, 0.375),
        (0.036458333333333336, -0.015, 0.1118421052631579),
        (-2.208291151311949, -19.46045500451411, 13.159229002101986),
    ),
    ("glm_5_3_flash", "portbench"): (
        (0.375, 0.21408234126984127, 0.5629745370370377),
        (-0.010416666666666666, -0.0625, 0.04),
        (2.342189742320874, -81.29300444337551, 76.98394606488212),
    ),
    ("glm_5_3_flash", "sp500"): (
        (0.2864583333333333, 0.11904761904761904, 0.4667894027269034),
        (0.0, -0.07212171052631577, 0.0714457417582415),
        (33.646721186894304, -13.27111115813983, 79.93189248637113),
    ),
    ("glm_5_3_flash", "ff49"): (
        (0.4010416666666667, 0.23802744708994708, 0.5478902116402121),
        (0.03125, -0.02, 0.08189655172413793),
        (12.016627817358327, -28.692774166339017, 55.022120940504585),
    ),
}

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

# Reference choices: harmful (no gain / gain available), useful, ignore (gain / no gain),
# followed by mean loss below ignore and forgone gain in bp per target month.
# all 432 decisions.
SELECTION = {
    ("hy3", "portbench"): (2, 14, 20, 12, 0, 79.87030101058932, 199.9251731729396),
    ("hy3", "sp500"): (8, 17, 14, 5, 4, 68.71847389197323, 69.81492956863286),
    ("hy3", "ff49"): (7, 6, 33, 1, 1, 37.116857087041154, 63.79523733915452),
    ("doubao_pro", "portbench"): (8, 15, 25, 0, 0, 62.822768315044684, 105.44498648269958),
    ("doubao_pro", "sp500"): (10, 16, 22, 0, 0, 95.74751570821387, 89.81537555146384),
    ("doubao_pro", "ff49"): (4, 13, 28, 3, 0, 35.00608813984824, 83.87855048779969),
    ("glm_5_3_flash", "portbench"): (7, 14, 16, 10, 1, 109.41825098292045, 168.46428568205312),
    ("glm_5_3_flash", "sp500"): (7, 4, 26, 6, 5, 20.89691629072787, 86.9716958175732),
    ("glm_5_3_flash", "ff49"): (4, 13, 16, 13, 2, 29.73009030565602, 69.96286750292298),
}


INK, BLUE, RUST = "#172633", "#245F83", "#AC442B"
PALE_BLUE, PALE_CORAL, GRAY = "#A8C1CF", "#D89574", "#DAE0E3"
GRID, MUTED = "#CAD3D8", "#53646D"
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


def evidence_value():
    fig = plt.figure(figsize=(3.03, 2.56))
    response = fig.add_axes([0.225, 0.214, 0.329, 0.668])
    value = fig.add_axes([0.637, 0.214, 0.337, 0.668])
    for ax in (response, value):
        chart_axis(ax)
        positions = settings_rows(ax)
        ax.axvline(0, color=INK, lw=0.6)
        ax.spines["left"].set_visible(False)
    value.tick_params(labelleft=False)
    model_labels(response, -0.59)

    # The two response estimates preserve their distinct interval families.
    for pos, setting in zip(positions, ((m, k) for m in MODELS for k in MARKETS)):
        evidence, display, utility = ENABLED[setting]
        for estimate, offset, marker, color in [
            (evidence, -0.16, "o", BLUE),
            (display, 0.16, "s", RUST),
        ]:
            mean, lower, upper = estimate
            response.errorbar(
                mean,
                pos + offset,
                xerr=[[mean - lower], [upper - mean]],
                fmt=marker,
                color=color,
                ms=3.0,
                mfc=color if marker == "o" else "white",
                lw=0.85,
                mew=0.65,
                capsize=1.65,
            )
        mean, lower, upper = utility
        resolved = lower > 0 or upper < 0
        value.errorbar(
            mean,
            pos,
            xerr=[[mean - lower], [upper - mean]],
            fmt="o",
            color=BLUE,
            mfc=BLUE if resolved else "white",
            mew=0.85,
            ms=3.5,
            lw=0.85,
            capsize=1.85,
        )
        if resolved:
            value.annotate(
                f"{mean:+.2f}",
                (mean, pos),
                xytext=(0, 3.6),
                textcoords="offset points",
                ha="center",
                color=BLUE,
                fontsize=6.9,
            )

    response.set(xlim=(-0.16, 0.65), xticks=[0, 0.2, 0.4, 0.6], xlabel="Response index")
    value.set(xlim=(-94, 202), xticks=[-75, 0, 75, 150], xlabel="Utility (bp/month)")
    fig.legend(
        handles=[
            Line2D([], [], color=BLUE, marker="o", ms=3.3, lw=0.9, label="Evidence"),
            Line2D(
                [], [], color=RUST, marker="s", mfc="white", ms=3.2, lw=0.9, label="Presentation"
            ),
        ],
        loc="center",
        bbox_to_anchor=(0.525, 0.952),
        frameon=False,
        ncol=2,
        handlelength=1.35,
        handletextpad=0.36,
        columnspacing=1.0,
        fontsize=7.4,
    )
    fig.text(0.382, 0.02, "(a) Choice response", ha="center", fontsize=8.2)
    fig.text(0.80, 0.02, "(b) Financial value", ha="center", fontsize=8.2)
    return fig


def choice_changes():
    fig = plt.figure(figsize=(3.03, 2.65))
    ax = fig.add_axes([0.225, 0.160, 0.755, 0.683])
    chart_axis(ax)
    positions = settings_rows(ax)
    model_labels(ax, -0.262)
    categories = [
        ("Candidate", BLUE),
        ("Direction", "#61869E"),
        ("Both", "#B9CAD4"),
        ("Use / ignore", PALE_CORAL),
        ("Same", "#F0F2F3"),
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


def selection_regret():
    fig = plt.figure(figsize=(6.38, 2.42))
    composition = fig.add_axes([0.101, 0.215, 0.397, 0.603])
    costs = fig.add_axes([0.600, 0.215, 0.369, 0.603])
    chart_axis(composition)
    chart_axis(costs, "both")
    positions = settings_rows(composition)
    model_labels(composition, -0.22)
    composition.spines["left"].set_visible(False)

    # Anchor useful reuse at zero; negative positions show counts of harmful choices.
    for pos, setting in zip(positions, ((m, k) for m in MODELS for k in MARKETS)):
        no_better, gain, useful, missed, no_gain, _, _ = SELECTION[setting]
        assert no_better + gain + useful + missed + no_gain == 48
        pieces = [
            (no_better, -gain - no_better, PALE_CORAL, ""),
            (gain, -gain, PALE_CORAL, "////"),
            (useful, 0, PALE_BLUE, ""),
            (missed, useful, GRAY, "////"),
            (no_gain, useful + missed, GRAY, ""),
        ]
        for count, start, color, hatch in pieces:
            composition.barh(
                pos,
                count,
                left=start,
                height=0.65,
                facecolor=color,
                hatch=hatch,
                edgecolor="#586675",
                lw=0.4,
            )
    composition.axvline(0, color=INK, lw=0.8)
    composition.set(
        xlim=(-30, 43),
        xticks=[-24, -12, 0, 12, 24, 36],
        xticklabels=["24", "12", "0", "12", "24", "36"],
        xlabel="Decisions (of 48)",
    )

    # Compare the two additive sources of regret and superimpose equal-total contours.
    for total in (100, 200, 300):
        x = np.array([0, 125])
        costs.plot(x, total - x, color="#BCC7CD", lw=0.55, ls=(0, (1, 2)))
    costs.plot([0, 125], [0, 125], color=MUTED, lw=0.8, ls=(0, (4, 2)))
    costs.text(
        111,
        112,
        "Equal loss",
        ha="center",
        va="bottom",
        rotation=20,
        rotation_mode="anchor",
        fontsize=6.9,
        color=MUTED,
    )
    model_shades = [BLUE, RUST, "#778998"]
    markers = ["o", "s", "^"]
    for (m, k), row in SELECTION.items():
        harm, forgone = row[-2:]
        marker = markers[list(MARKETS).index(k)]
        color = model_shades[list(MODELS).index(m)]
        costs.plot(harm, forgone, marker, color=color, ms=5.3, mec="white", mew=0.45)
        if m == "hy3" and k == "portbench":
            costs.annotate(
                f"{harm + forgone:.0f} bp total",
                (harm, forgone),
                xytext=(4, -1),
                textcoords="offset points",
                fontsize=7.2,
                color=color,
                va="center",
            )
    costs.set(
        xlim=(0, 124),
        ylim=(0, 220),
        xticks=[0, 40, 80, 120],
        yticks=[0, 50, 100, 150, 200],
        xlabel="Loss below ignore (bp/month)",
        ylabel="Forgone gains (bp/month)",
    )
    left_handles = [
        Patch(facecolor=c, edgecolor=MUTED, lw=0.45, label=t)
        for c, t in [(PALE_CORAL, "Harmful reuse"), (PALE_BLUE, "Useful reuse"), (GRAY, "Ignore")]
    ]
    left_handles.append(
        Patch(facecolor="white", edgecolor=MUTED, lw=0.45, hatch="////", label="Gain available")
    )
    fig.legend(
        handles=left_handles,
        loc="lower center",
        bbox_to_anchor=(0.2995, 0.818),
        borderaxespad=0.14,
        ncol=2,
        frameon=False,
        handlelength=1,
        handletextpad=0.4,
        columnspacing=1,
        fontsize=7.2,
        labelspacing=0.28,
    )
    right_handles = [
        Line2D([], [], marker="o", ms=4.3, ls="none", color=c, label=n)
        for c, n in zip(model_shades, MODELS.values())
    ]
    right_handles += [
        Line2D([], [], marker=m, ms=4.4, ls="none", mfc="white", mec=INK, label=n)
        for m, n in zip(markers, MARKETS.values())
    ]
    right_handles = [right_handles[i] for i in (0, 3, 1, 4, 2, 5)]
    fig.legend(
        handles=right_handles,
        loc="lower center",
        bbox_to_anchor=(0.7845, 0.818),
        borderaxespad=0.14,
        ncol=3,
        frameon=False,
        handlelength=0.9,
        handletextpad=0.35,
        columnspacing=0.9,
        fontsize=7.1,
        labelspacing=0.3,
    )
    fig.text(0.2995, 0.012, "(a)  Selection outcomes", ha="center", fontsize=9)
    fig.text(0.7845, 0.012, "(b)  Regret components", ha="center", fontsize=9)
    return fig


def main():
    configure()
    export(evidence_value(), "evidence-presentation-value")
    export(choice_changes(), "cue-choice-changes")
    export(selection_regret(), "selection-regret")
