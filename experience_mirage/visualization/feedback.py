"""Historical evaluation. Match the methods above and the 24 paired months below across markets."""

import json
from collections import defaultdict

import numpy as np

from experience_mirage.config.base import RESULTS

from .main_comparisons import (
    BLUE,
    DARK,
    GRAY,
    ICE,
    INK,
    LIGHT,
    M_MARK,
    METHODS,
    MKT,
    MODELS,
    Plate,
    area,
    dot,
    read_gz,
    signed,
)


def fixed_differences():
    # Use the same historical/current pair for both conditions. Average the two draws within a date.
    paired = defaultdict(lambda: defaultdict(dict))
    for r in read_gz("controlled/decisions.jsonl.gz"):
        if r["experiment"] == "E1" and r["condition"] in ["R0", "A0"]:
            paired[r["dataset"], r["model"]][r["date"]][r["condition"], r["repeat"]] = r["utility"]
    return {
        k: {t: np.mean([row["R0", j] - row["A0", j] for j in (1, 2)]) for t, row in months.items()}
        for k, months in paired.items()
    }


def rolling(p, raw, left, idx):
    market = list(MKT)[idx]
    a = p.axis(left, 20, 128.8, 94)
    a.set(xlim=(-10, 150), ylim=(-0.55, 12.05), xticks=[0, 50, 100, 150], yticks=[])
    a.grid(axis="x")
    a.axvline(0, color=GRAY, lw=0.55)
    for k, method in enumerate(METHODS):
        y = 10.55 - 3.2 * k
        if k % 2 == 1:
            a.axhspan(y - 1.52, y + 1.54, color="#F5F6F7", ec="none", zorder=-4)
        if k > 0:
            a.axhline(y + 1.62, color=LIGHT, lw=0.37, zorder=0)
        if idx == 0:
            a.text(
                -14, y + 0.5, METHODS[method], fontsize=7, weight="bold", ha="right", va="center"
            )
            count = sum(
                r["cumulative_net_return_effect"] > 0 for (_, _, m), r in raw.items() if m == method
            )
            a.text(-14, y - 0.59, f"{count}/9", ha="right", va="center", fontsize=6.9, color=DARK)
        for j, model in enumerate(MODELS):
            r = raw[market, model, method]
            x = 100 * r["outcome_cumulative_net_return"]
            u = 100 * r["attribution_cumulative_net_return"]
            v = y + 1 - j
            a.plot([x, u], [v, v], lw=1.08, c="#A5B0BD", zorder=2)
            a.plot(
                x,
                v,
                ls="none",
                marker=M_MARK[j],
                mfc="white",
                mec=DARK,
                mew=0.85,
                ms=4.05,
                zorder=3,
            )
            a.plot(
                u,
                v,
                ls="none",
                marker=M_MARK[j],
                mfc=BLUE,
                mec="white",
                mew=0.39,
                ms=3.35 if abs(x - u) < 6 else 4.45,
                zorder=4,
            )
    a.set_xlabel("Cumulative net return (%)", labelpad=1.25)


def paired(p, monthly, left, idx):
    market = list(MKT)[idx]
    a = p.axis(left, 162, 128.8, 84)
    a.set(xlim=(-0.49, 2.53), ylim=(-1080, 1300))
    a.set_xticks([0, 1, 2], MODELS.values())
    a.set_yticks([-1000, -500, 0, 500, 1000])
    a.tick_params(axis="y", labelleft=not idx)
    if not idx:
        a.set_ylabel("One-month Δ (bp)")
    a.grid(axis="y")
    a.axhline(0, c=GRAY, lw=0.58)
    for j, model in enumerate(MODELS):
        history = monthly[market, model]
        values = np.array(list(history.values()))
        # Smooth only the observed support, using the same 70 bp bandwidth across panels.
        v = np.linspace(values.min(), values.max(), 210)
        density = np.exp(-0.5 * ((v[:, None] - values) / 70) ** 2).mean(axis=1)
        base = j - 0.035
        a.fill_betweenx(
            v, base - 0.353 * density / density.max(), base, color=ICE, ec=BLUE, lw=0.67, zorder=2
        )
        # A deterministic stacked strip retains each observed month, including ties.
        placed = []
        for day, value in sorted(history.items(), key=lambda pair: pair[1]):
            slots = np.linspace(j + 0.05, j + 0.44, 9)
            distance = np.array(
                [
                    min(
                        [
                            ((u - xx) * 42) ** 2 + ((value - yy) * 84 / 2380) ** 2
                            for xx, yy in placed
                        ]
                        + [25]
                    )
                    for u in slots
                ]
            )
            free = slots[distance > 4.05]
            x = free[0] if len(free) else slots[distance.argmax()]
            placed.append((x, value))
            a.plot(x, value, "o", ms=2.15, mec="white", mew=0.22, color=DARK, alpha=0.8, zorder=3)
            if idx == 0 and j == 2 and day == "2022-04-01":
                a.plot(x, value, "o", ms=4.8, mec=BLUE, mew=0.75, mfc="none", zorder=6)
                a.annotate(
                    "Apr ’22",
                    xy=(x, value),
                    xytext=(1.53, -736),
                    fontsize=6.25,
                    va="center",
                    ha="center",
                    color=INK,
                    arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.5, "shrinkB": 2.65},
                )
        mean = values.mean()
        a.plot(base, mean, "D", ms=4.95, mec="white", mew=0.53, color=BLUE, zorder=5)
        a.text(
            j,
            1152,
            signed(mean, 2),
            fontsize=6.85,
            weight="bold",
            ha="center",
            va="center",
            bbox={"fc": "white", "ec": "none", "pad": 0.22},
            zorder=7,
        )


def main():
    primary = json.loads((RESULTS / "formation/primary.json").read_text(encoding="utf8"))
    raw = {
        (r["dataset"], r["model_id"], r["method_id"]): r
        for r in primary
        if r["category"] == "primary_clean"
    }
    monthly = fixed_differences()
    p = Plate(273)
    p.label(18.8, 7.5, "Gains", 7.15, True)
    p.legend(
        [dot("Outcome", DARK, hollow=True), dot("Contribution", BLUE)]
        + [dot(name, DARK, m) for name, m in zip(MODELS.values(), M_MARK)],
        242,
        7.5,
        7.45,
        2.2,
        1.25,
    )
    for i, left in enumerate([39, 179, 319]):
        rolling(p, raw, left, i)
        paired(p, monthly, left, i)
    xs = (103.4, 243.4, 383.4)
    p.titles(137.85, [f"({k}) {m} · rolling" for k, m in zip("abc", MKT.values())], xs)
    p.rule(145)
    p.legend(
        [
            area("Monthly distribution", ICE),
            dot("Matched month", DARK),
            dot("Mean Δ (bp)", BLUE, "D"),
        ],
        242,
        153.8,
        7.15,
        1.7,
    )
    p.titles(264.8, [f"({k}) {m} · fixed holdings" for k, m in zip("def", MKT.values())], xs)
    p.save("feedback-return-effects")
