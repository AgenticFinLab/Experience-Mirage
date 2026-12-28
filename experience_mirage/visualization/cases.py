"""Render four retrospective cases at manuscript width."""

from datetime import date
from decimal import ROUND_HALF_UP, Decimal

import matplotlib

from experience_mirage.config.base import OUTPUT as OUTPUT_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .base import export_plot

HERE = OUTPUT_DIR / "figures"
INK, MUTED, LINE = "#192B36", "#495B64", "#CBD4D7"
BLUE, CORAL = "#27668A", "#AC503A"

# Audit tuples preserve the decision date, maturity date, net return, hold return
# and contribution in the fractional units of appendix/data/gap-cases.json.
AUDITS = [
    ("2019-03-01", "2019-03-31", 0.029909029948979038, 0.04241856583284022, -0.012509535883861181),
    ("2020-02-03", "2020-03-01", -0.02421604282990031, -0.04058523693092042, 0.016369194101020113),
]

# Reuse cases retain source credit in bp and next-month utility as a fraction.
REUSE = [
    (
        "PortBench",
        "2022-05-02",
        2,
        "AgeMem",
        "2022-02-01",
        "323.734",
        -0.007511917179716887,
        "Highest credit (324bp), lowest state distance",
    ),
    (
        "SP500",
        "2022-07-01",
        1,
        "FinMem",
        "2022-05-02",
        "339.705",
        0.013496658190349065,
        "Highest credit (+339.7bp), recent (2mo), closest state match",
    ),
]


def gap_cases():
    # Each contrast retains its natural return unit and its own baseline.
    with plt.rc_context(
        {
            "font.family": "Arial",
            "font.size": 7.2,
            "axes.labelsize": 7.3,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.55,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        fig = plt.figure(figsize=(3.03, 2.05))
        trade = fig.add_axes([0.128, 0.245, 0.323, 0.572])
        reuse = fig.add_axes([0.663, 0.245, 0.324, 0.572])
        for ax in (trade, reuse):
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=2, pad=2, width=0.55)
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.grid(axis="y", color=LINE, lw=0.45, ls=(0, (1, 3)))
            ax.set_axisbelow(True)

        # Connect the two net portfolios only within the same historical decision.
        for case, color, marker in zip(AUDITS, [BLUE, CORAL], ["o", "s"]):
            decision, maturity, net, hold, contribution = case
            observed = [hold * 100, net * 100]
            trade.plot([0, 1], observed, color=color, marker=marker, ms=3.8, mew=0.6, lw=1.1)
            for x, value in enumerate(observed):
                trade.annotate(
                    f"{value:+.2f}",
                    (x, value),
                    xytext=(0, 4 if value > 0 else -4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if value > 0 else "top",
                    fontsize=6.7,
                    color=color,
                )
            trade.plot(
                [],
                [],
                color=color,
                marker=marker,
                ms=3.3,
                lw=0.9,
                label=date.fromisoformat(decision).strftime("%b %Y"),
            )
        trade.set(
            xlim=(-0.29, 1.28),
            ylim=(-6.9, 6.3),
            xticks=[0, 1],
            xticklabels=["Hold", "Trade"],
            yticks=[-5, 0, 5],
            ylabel="Net return (%)",
        )
        trade.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.006),
            frameon=False,
            ncol=1,
            handlelength=1.2,
            handletextpad=0.38,
            labelspacing=0.08,
            borderaxespad=0,
            fontsize=6.9,
        )

        # Keep source credit and incremental utility relative to ignore visibly distinct.
        for i, case in enumerate(REUSE):
            market, target, draw, method, source, credit, utility, quote = case
            credit = Decimal(credit).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
            for x, value, color, lab in [
                (i - 0.17, float(credit), "#A2BAC8", "Source credit"),
                (i + 0.17, utility * 10000, "#D28C66", "Reuse utility"),
            ]:
                reuse.bar(
                    x,
                    value,
                    width=0.30,
                    color=color,
                    edgecolor=INK,
                    lw=0.5,
                    label=lab if i == 0 else None,
                )
                reuse.annotate(
                    f"{value:+.0f}",
                    (x, value),
                    xytext=(0, 1.5 if value > 0 else -1.5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if value > 0 else "top",
                    fontsize=6.55,
                )
        reuse.set(
            xlim=(-0.44, 1.44),
            ylim=(-170, 419),
            xticks=[0, 1],
            xticklabels=["AgeMem", "FinMem"],
            yticks=[-100, 0, 100, 200, 300, 400],
            ylabel="Value (bp)",
        )
        reuse.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.006),
            frameon=False,
            handlelength=1.0,
            handletextpad=0.4,
            labelspacing=0.08,
            borderaxespad=0,
            fontsize=6.9,
        )
        fig.text(0.291, 0.034, "(a) Evaluating a trade", ha="center", fontsize=8.1)
        fig.text(0.803, 0.034, "(b) Reusing a memory", ha="center", fontsize=8.1)
    return fig


def main():
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none"})
    previews = HERE / "previews"
    previews.mkdir(exist_ok=True, parents=True)
    figure = gap_cases()
    export_plot(figure, HERE, "gap-cases", dpi=220)
    plt.close(figure)
