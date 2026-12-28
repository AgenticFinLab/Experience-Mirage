"""Pathwise and local applicability contrasts, followed by the independent choice audit."""

import json

import numpy as np

from experience_mirage.config.base import RESULTS

from .main_comparisons import (
    BLUE,
    DARK,
    GRAY,
    GRID,
    LIGHT,
    LS,
    M_COL,
    M_MARK,
    MKT,
    MODELS,
    Plate,
    area,
    data_key,
    read_gz,
)


def timelines(model, market):
    diffs = []
    for n in (1, 2):
        rows = read_gz(f"reuse/paths/{model}/{market}-{n}.jsonl.gz")
        wealth = np.asarray(
            [
                [r["paths"][k]["wealth"] for k in ["full", "no_memory", "credit_only"]]
                for r in rows
                if r["status"] != "censored"
            ]
        )
        diffs.append((wealth[:, [0]] - wealth[:, 1:]) * 100)
    return np.array(diffs)


def returns(p):
    a, b, c = [p.axis(left, 20, 122, 78) for left in [26.4, 174, 327]]
    for ax in (a, b):
        ax.set_xticks([5.5, 17.5, 29.5, 41.5], ["2022", "2023", "2024", "2025"])
        for boundary in (11.5, 23.5, 35.5):
            ax.axvline(boundary, color=GRID, ls=(0, (2, 2)), lw=0.4)
        ax.set_yticks([-40, -20, 0, 20, 40])
        ax.set(xlim=(-1, 47.6), ylim=(-46, 46))
        ax.grid(axis="y")
        ax.axhline(0, c=GRAY, lw=0.6)
    a.set_ylabel("Cumulative Δ (pp)")
    c.set(xlim=(-22, 20), ylim=(-17, 53), xticks=[-20, -10, 0, 10, 20], yticks=[-10, 0, 20, 40])
    c.set_xlabel("vs. shuffled (bp/month)", labelpad=1)
    c.set_ylabel("vs. masked (bp/month)", labelpad=1.3)
    c.grid()
    c.axvline(0, c=GRAY, lw=0.62)
    c.axhline(0, c=GRAY, lw=0.62)
    study = json.loads((RESULTS / "figures/main_comparisons.json").read_text(encoding="utf8"))
    lookup = {(r["provider_id"], r["dataset"]): r for r in study["selection"]}
    for i, market in reversed(list(enumerate(MKT))):
        for j, model in enumerate(MODELS):
            row = lookup[model, market]
            change = timelines(model, market).mean(axis=0)
            color = M_COL[i]
            shape = M_MARK[j]
            for index, ax in enumerate((a, b)):
                ax.plot(
                    range(len(change)),
                    change[:, index],
                    color=color,
                    ls=LS[i],
                    lw=1 if i == 0 else 0.85,
                    marker=shape,
                    ms=3.3,
                    markevery=[12 + j * 2, 24 + j * 2, 36 + j * 2, 46],
                    mfc=color,
                    mec="white",
                    mew=0.32,
                    zorder=5 - i,
                )
            local = row["local_primary"]
            x, y = [local[k]["mean"] * 10000 for k in ("inference", "context")]
            c.plot(x, y, ms=5.25, marker=shape, mec="white", mew=0.53, mfc=color, zorder=5 - i)
    for ax in (a, b):
        ax.set_xlabel("Decision year", labelpad=1)
    p.titles(
        121,
        ["(a) Full − no memory", "(b) Full − credit only", "(c) Local utility differences"],
        [82.5, 232, 389],
    )


def reference(p):
    decisions = json.loads((RESULTS / "reuse/selection-outcomes.json").read_text(encoding="utf8"))[
        "settings"
    ]
    settings = {(r["model"], r["market"]): r for r in decisions}
    p.legend(
        [
            area("Useful", BLUE),
            area("Harmful", DARK),
            area("Ignore", LIGHT),
            area("Gain available", GRAY, "////"),
        ],
        80.8,
        139,
        6.62,
        0.62,
        1.06,
    )
    p.legend(
        [area("Loss below ignore", DARK), area("Forgone gains", BLUE)], 233, 139, 6.8, 1.2, 1.15
    )
    p.legend(data_key()[:3], 387, 139, 6.85, 0.85, 1.25)
    a = p.axis(43.4, 149, 102.6, 84)
    b = p.axis(175, 149, 120.5, 84)
    a.set(xlim=(0, 48), xticks=[0, 12, 24, 36, 48])
    a.set_xlabel("Decisions", labelpad=1.4)
    b.set(xlim=(0, 330), xticks=[0, 100, 200, 300])
    b.set_xlabel("Regret (bp/month)", labelpad=1.4)
    for ax in (a, b):
        ax.set_ylim(-0.6, 9.6)
        ax.set_yticks([8, 4.5, 1], labels=list(MKT.values()) if ax == a else [])
        ax.tick_params(axis="y", length=0, pad=3)
        ax.grid(axis="x")
        for v in (2.75, 6.25):
            ax.axhline(v, c=LIGHT, lw=0.43)
    for j, market in enumerate(MKT):
        for i, model in enumerate(MODELS):
            y = 9 - 3.5 * j - i
            row = settings[model, market]
            a.plot(-2.05, y, marker=M_MARK[i], ms=3.1, mec=DARK, mew=0.45, mfc=DARK, clip_on=False)
            b.plot(-11, y, marker=M_MARK[i], ms=3.1, mec=DARK, mew=0.4, mfc=DARK, clip_on=False)
            offset = 0
            for k, c, hatch in [
                ("useful_reuse", BLUE, False),
                ("harm_no_gain", DARK, False),
                ("harm_available_gain", DARK, True),
                ("ignore_available_gain", LIGHT, True),
                ("ignore_no_gain", LIGHT, False),
            ]:
                n = row["counts"][k]
                a.barh(
                    y,
                    n,
                    left=offset,
                    color=c,
                    height=0.74,
                    edgecolor="white",
                    linewidth=0,
                    hatch="//////" if hatch else None,
                )
                offset += n
            harm, miss = row["mean_harm_bp"], row["mean_forgone_bp"]
            b.barh(y, harm, color=DARK, height=0.74)
            b.barh(y, miss, left=harm, color=BLUE, height=0.74)
            b.text(harm + miss + 5, y, f"{harm + miss:.0f}", va="center", ha="left", fontsize=6.65)
    a.tick_params(axis="y", pad=8.2)
    # Empirical survival curve of the 144 reference selections in each market, including zeros.
    calls = read_gz("reuse/cue.jsonl.gz")
    c = p.axis(327, 149, 122, 84)
    for i, market in enumerate(MKT):
        v = np.array(
            [
                r["accounting"]["debiased_reference"]["oracle_regret"] * 10000
                for r in calls
                if r["dataset"] == market
            ]
        )
        t = np.r_[1, np.unique(v[v > 1]), 3400]
        c.step(
            t,
            [100 * np.mean(v > z) for z in t],
            lw=1.3 - i * 0.11,
            c=M_COL[i],
            ls=LS[i],
            where="post",
        )
        mid = np.median(v)
        c.plot(mid, 50.0, "o", mfc=M_COL[i], mec="white", mew=0.4, ms=4)
    c.set_xscale("log")
    c.set(xlim=(1, 3400), ylim=(0, 102), yticks=[0, 25, 50, 75, 100])
    c.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    c.minorticks_off()
    c.grid()
    c.set_xlabel("Regret threshold (bp, log)", labelpad=1.4)
    c.set_ylabel("Above threshold (%)", labelpad=1)
    p.titles(
        257,
        ["(d) Selection outcomes", "(e) Regret components", "(f) Regret distribution"],
        [78, 233, 386],
    )


def main():
    p = Plate(265)
    p.legend(data_key(), 228, 7.5, 7.5, 1.85, 1.6)
    returns(p)
    p.rule(130)
    reference(p)
    p.save("selection-and-regret")
