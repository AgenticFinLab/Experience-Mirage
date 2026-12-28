"""Two separate comparisons: changing reasoning mode, then reversing evidence."""

import json
from collections import defaultdict

import numpy as np

from experience_mirage.config.base import RESULTS

from .main_comparisons import (
    BLUE,
    DARK,
    GRAY,
    INK,
    LIGHT,
    LS,
    M_COL,
    M_MARK,
    MID,
    MKT,
    MODELS,
    Plate,
    area,
    dot,
    read_gz,
    signed,
    stroke,
)


def thinking(model):
    # GLM has a single reasoning mode in the controlled study.
    paths = {
        "hy3": "reasoning/hy3.jsonl.gz",
        "doubao_pro": "reasoning/doubao.jsonl.gz",
        "glm_5_3_flash": "controlled/decisions.jsonl.gz",
    }
    return [r for r in read_gz(paths[model]) if r["experiment"] == "E3" and r["model"] == model]


def modes():
    pairs = defaultdict(dict)
    for r in thinking("hy3"):
        if r["condition"] in ["E0L0", "E0L1"]:
            pairs[r["dataset"], r["date"], r["condition"], r["repeat"]][r["thinking"]] = r
    results = {}
    for m in MKT:
        rows = []
        for (market, date, *_), pair in pairs.items():
            if market == m:
                off, on = pair["disabled"], pair["enabled"]
                rows.append(
                    (
                        date,
                        on["utility"] - off["utility"],
                        off["action"] != "ignore" and on["action"] == "ignore",
                    )
                )
        days = sorted({d for d, _, _ in rows})
        switches = np.array([diff for d, diff, ignore in rows if ignore])
        monthly = np.array([np.mean([diff for d, diff, _ in rows if date == d]) for date in days])
        results[m] = (switches, monthly, len(rows))
    return results


def effects():
    evidence = json.loads((RESULTS / "reasoning/estimates.json").read_text(encoding="utf8"))[
        "cells"
    ]
    indexes = {(r["model"], r["market"]): r["measures"] for r in evidence if r["mode"] == "enabled"}
    result = {}
    for model in MODELS:
        pairs = defaultdict(dict)
        for r in thinking(model):
            if r.get("thinking", "enabled") == "enabled":
                pairs[r["dataset"], r["date"], r["repeat"], r["condition"][-1]][
                    r["condition"][1]
                ] = r["utility"]
        for m in MKT:
            measures = indexes[model, m]
            # Aggregate both displays and both repeats within each target month.
            days = defaultdict(list)
            for (market, day, *_), pair in pairs.items():
                if market == m:
                    days[day].append(pair["0"] - pair["1"])
            monthly = np.array([np.mean(days[day]) for day in sorted(days)])
            result[model, m] = (
                measures["layout_response"]["mean"],
                measures["evidence_response"]["mean"],
                monthly,
            )
    return result


def payoff(p, groups):
    # Attribute switches to the 96 thinking-on/off pairs, not just the rejected subset.
    p.legend(
        [area("Forgone gain", DARK), area("Avoided loss", BLUE), dot("Net", INK, "s", True)],
        72.2,
        7,
        6.92,
        1.03,
        1.03,
    )
    a = p.axis(40.8, 19, 95, 83)
    a.set(xlim=(-42, 34), ylim=(-0.51, 2.51), xticks=[-40, -20, 0, 20], yticks=[])
    a.set_xlabel("Contribution (bp/month)", labelpad=1)
    a.grid(axis="x")
    a.axvline(0, c=GRAY, lw=0.47)
    for i, m in enumerate(MKT):
        vals, _, n = groups[m]
        y = 2 - i
        up = vals[vals > 0].sum() / n
        down = vals[vals < 0].sum() / n
        net = up + down
        for amount, col in [(up, BLUE), (down, DARK)]:
            a.barh(y, amount, height=0.31, color=col, zorder=3)
        a.text(-44.5, y + 0.12, MKT[m], ha="right", va="center", weight="bold", size=7.1)
        a.text(-44.5, y - 0.21, f"{len(vals)}/{n}", ha="right", va="center", size=6.6)
        a.plot(net, y, marker="s", ms=4.55, mfc="white", mec=INK, mew=0.85, zorder=5)
        a.text(
            net,
            y + 0.309,
            signed(net, 2),
            size=6.8,
            ha="center",
            va="center",
            weight="bold",
            bbox={"fc": "white", "ec": "none", "pad": 0.1},
            zorder=6,
        )


def switch_values(p, groups):
    p.legend([dot("Mean per switch", INK, "D", True)], 225, 7, 6.95, 1.12, 1)
    a = p.axis(172.5, 19, 118, 83)
    a.set(xlim=(-0.55, 2.55), ylim=(-1100, 550), yticks=[-1000, -500, 0, 500])
    a.set_xticks([0, 1, 2], MKT.values(), fontsize=6.63)
    a.set_ylabel("Δ utility per switch (bp)", labelpad=1.1)
    a.grid(axis="y")
    a.axhline(0, c=GRAY, lw=0.5)
    for j, (vals, _, count) in enumerate(groups.values()):
        # Individual switches have conditional magnitudes; the mean is taken over these points only.
        for sign, col in [(-1, DARK), (1, BLUE)]:
            group = np.sort(vals[vals * sign > 0])
            used = []
            for v in group:
                x = 0
                for offset in [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5]:
                    x = offset * 0.087
                    if all(abs(x - u) > 0.081 or abs(v - y) > 64 for u, y in used):
                        break
                used.append((x, v))
                a.plot(j + x, v, marker="o", mfc=col, mec="white", mew=0.34, ms=3.6, alpha=0.86)
        a.plot(j, vals.mean(), marker="D", mfc="white", mec=INK, mew=0.9, ms=5.35, zorder=6)
        a.text(
            j,
            -775,
            f"{sum(vals > 0)}/{len(vals)}",
            ha="center",
            va="center",
            size=6.94,
            weight="bold",
            bbox={"fc": "white", "ec": "none", "pad": 0.1},
        )


def net_effect(p, groups):
    p.legend([stroke(m, c, l) for m, c, l in zip(MKT.values(), M_COL, LS)], 383, 7, 6.9, 0.82, 1.3)
    a = p.axis(322.5, 19, 127.5, 83)
    a.set(
        xlim=(0.5, 32),
        ylim=(-295, 270),
        yticks=[-200, -100, 0, 100, 200],
        xticks=[1, 6, 12, 18, 24],
    )
    a.set_xlabel("Months included", labelpad=1)
    a.set_ylabel("Running mean Δ (bp)", labelpad=1)
    a.grid()
    a.axhline(0, color=GRAY, lw=0.64)
    for i, (_, monthly, _) in enumerate(groups.values()):
        xx = np.arange(1, len(monthly) + 1)
        running = monthly.cumsum() / xx
        color = M_COL[i]
        a.plot(xx, running, lw=1.25, ls=LS[i], c=color, zorder=5 - i)
        a.plot(24, running[-1], "o", mfc=color, mec="white", mew=0.48, ms=4.2, zorder=6)
        y = running[-1] + [0, 10, -23][i]
        a.text(
            25.1,
            y,
            signed(running[-1]),
            va="center",
            ha="left",
            weight="bold",
            size=6.65,
            bbox={"fc": "white", "ec": "none", "pad": 0.12},
            zorder=8,
        )


def responses(p, vals):
    p.legend([dot("Display", DARK, hollow=True), dot("Evidence", BLUE)], 80, 141, 7.05, 1.48, 1)
    p.legend([dot(n, DARK, m) for n, m in zip(MODELS.values(), M_MARK)], 384, 141, 7.05, 1.15, 0.9)
    a = p.axis(42.2, 151, 102, 80)
    c = p.axis(324.5, 151, 122.7, 80)
    a.set_xlim(-0.135, 0.535)
    a.set_xticks([0, 0.2, 0.4])
    a.set_xlabel("Response index", labelpad=1.35)
    a.grid(axis="x")
    a.axvline(0, c=GRAY, lw=0.55)
    a.set_yticks([8, 4.5, 1], MKT.values())
    a.tick_params(axis="y", length=0, pad=8.3)
    a.set_ylim(-0.6, 9.6)
    for row in (2.75, 6.25):
        a.axhline(row, color=LIGHT, lw=0.43)
    c.set(
        xlim=(0.055, 0.54),
        ylim=(-26, 69),
        xticks=[0.1, 0.2, 0.3, 0.4, 0.5],
        yticks=[-20, 0, 20, 40, 60],
    )
    c.set_xlabel("Evidence response", labelpad=1.35)
    c.set_ylabel("Mean Δ (bp/month)", labelpad=1)
    c.grid()
    c.axhline(0, color=GRAY, lw=0.65)
    for i, m in enumerate(MKT):
        for j, model in enumerate(MODELS):
            display, evidence, monthly = vals[model, m]
            y = 9 - 3.5 * i - j
            a.plot(
                -0.165,
                y,
                marker=M_MARK[j],
                ms=3.95,
                mec=M_COL[i],
                mew=0.24,
                mfc=M_COL[i],
                clip_on=False,
            )
            a.plot([display, evidence], [y, y], color=MID, lw=1.1, zorder=2)
            a.plot(display, y, "o", mec=DARK, mew=0.8, ms=4.15, mfc="white")
            a.plot(evidence, y, "o", mec="white", mew=0.38, ms=4.83, mfc=BLUE)
            mean = monthly.mean()
            c.plot(evidence, mean, marker=M_MARK[j], ms=5.7, mfc=M_COL[i], mec="white", mew=0.58)
            if mean > 50:
                c.annotate(
                    signed(mean, 2),
                    xy=(evidence, mean),
                    xytext=(-5, 0.2),
                    ha="right",
                    va="center",
                    textcoords="offset points",
                    weight="bold",
                    fontsize=7.3,
                    bbox={"fc": "white", "ec": "none", "pad": 0.1},
                )


def rowlabels(b, settings):
    b.set_ylim(-0.6, 9.6)
    b.set_yticks([])
    for y in (2.75, 6.25):
        b.axhline(y, color=LIGHT, lw=0.45, zorder=1)
    for i, m in enumerate(MKT):
        for j, model in enumerate(MODELS):
            y = 9 - 3.5 * i - j
            b.plot(
                -0.047,
                y,
                transform=b.get_yaxis_transform(),
                clip_on=False,
                marker=M_MARK[j],
                ms=3.95,
                mec=M_COL[i],
                mew=0.24,
                mfc=M_COL[i],
            )
            yield y, settings[model, m][2]


def monthly_distribution(p, settings):
    # A middle-half range describes actual observed months, not the uncertainty of a mean.
    from matplotlib.lines import Line2D

    p.legend(
        [
            area("Middle 50%", LIGHT),
            Line2D([], [], marker="|", mec=INK, mew=1.4, ms=6, ls="none", label="Median"),
            dot("Mean", BLUE, "D"),
        ],
        227,
        141,
        6.9,
        0.8,
        1,
    )
    b = p.axis(166.5, 151, 125, 80)
    b.set(xlim=(-112, 112), xticks=[-100, -50, 0, 50, 100])
    b.grid(axis="x")
    b.axvline(0, c=GRAY, lw=0.56)
    b.set_xlabel("Monthly Δ utility (bp)", labelpad=1.35)
    for y, vals in rowlabels(b, settings):
        left, med, right = np.percentile(vals, [25, 50, 75])
        mean = vals.mean()
        b.barh(
            y,
            right - left,
            left=left,
            height=0.57,
            fc=LIGHT,
            edgecolor=GRAY,
            linewidth=0.3,
            zorder=2,
        )
        b.plot([med, med], [y - 0.385, y + 0.385], solid_capstyle="butt", lw=1.22, c=INK, zorder=4)
        b.plot(mean, y, marker="D", mfc=BLUE, mec="white", mew=0.44, ms=3.94, zorder=5)


def main():
    p = Plate(265)
    groups = modes()
    payoff(p, groups)
    switch_values(p, groups)
    net_effect(p, groups)
    p.titles(
        124.8,
        ["(a) Switches to ignore", "(b) Avoided losses / switches", "(c) Thinking on − off"],
        (73, 222, 382),
    )
    p.rule(132.7)
    settings = effects()
    responses(p, settings)
    monthly_distribution(p, settings)
    p.titles(
        255.4,
        ["(d) Choice response", "(e) Original − reversed evidence", "(f) Net utility difference"],
        (76, 226, 382),
    )
    p.save("reasoning-and-evidence")
