"""Compute date-paired sign, margin and top-decile comparisons."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np


def eligible(row: dict, threshold: float) -> bool:
    return row["status"] == "ok" and min(abs(row["outcome"]), abs(row["credit"])) >= threshold


def top_ids(records: list[dict], field: str, fraction: float) -> set[str]:
    """Match the original ceiling and deterministic decision-ID tie break."""
    size = math.ceil(len(records) * fraction)
    ordered = sorted(records, key=lambda row: (-row[field], row["decision_id"]))
    return {row["decision_id"] for row in ordered[:size]}


def rank_overlap(left, right, left_field, right_field, fraction, market, left_name, right_name):
    first = top_ids(left, left_field, fraction)
    second = top_ids(right, right_field, fraction)
    return dict(
        dataset=market,
        left=left_name,
        right=right_name,
        n_eligible=len(left),
        k=len(first),
        overlap=len(first & second),
        left_ids="|".join(sorted(first)),
        right_ids="|".join(sorted(second)),
    )


def rank_stats(counts: np.ndarray) -> tuple:
    """Return disagreement and the independence reference, retaining empirical sign margins."""
    total = counts.sum(axis=-1)
    denominator = np.where(total > 0, total, np.nan)
    pp, pn, np_, nn = np.moveaxis(counts, -1, 0)
    outcome_pos = (pp + pn) / denominator
    credit_pos = (pp + np_) / denominator
    d = (pn + np_) / denominator
    d0 = outcome_pos * (1 - credit_pos) + (1 - outcome_pos) * credit_pos
    return d, d0


def interval(values) -> tuple:
    finite = values[np.isfinite(values)]
    return tuple(np.quantile(finite, [0.025, 0.975]).tolist()) if len(finite) else (None, None)


def summarize_market(records: list[dict], settings: dict, analysis: dict) -> tuple:
    market = records[0]["dataset"]
    days = sorted({row["decision_date"] for row in records})
    day_ids = {day: i for i, day in enumerate(days)}
    seed = analysis["cluster_bootstrap_seed"]
    repeats = analysis["cluster_bootstrap_repetitions"]
    draws = np.random.default_rng(seed).integers(0, len(days), (repeats, len(days)))
    fraction = settings["top_fraction"]
    eligible_by_ref = {}
    summaries, paired, ranks = [], [], []

    # The same resampled calendar applies to all references, including dates with zero eligible records.
    for ref in settings["references"]:
        group = [row for row in records if row["reference"] == ref]
        included = [row for row in group if eligible(row, settings["threshold"])]
        eligible_by_ref[ref] = {r["decision_id"]: r for r in included}
        by_day = np.zeros((len(days), 4), dtype=int)
        for row in included:
            sign_bin = 2 * int(row["outcome"] < 0) + int(row["credit"] < 0)
            by_day[day_ids[row["decision_date"]], sign_bin] += 1
        counts = by_day.sum(axis=0)
        d, d0 = rank_stats(counts)
        d_draw, d0_draw = rank_stats(by_day[draws].sum(axis=1))
        lo, hi = interval(d_draw)
        diff_lo, diff_hi = interval(d_draw - d0_draw)
        pp, pn, np_, nn = counts.tolist()
        available = sum(row["status"] == "ok" for row in group)
        near_zero = sum(row["status"] == "ok" and abs(row["credit"]) <= 1e-8 for row in group)
        summaries.append(
            dict(
                dataset=market,
                reference=ref,
                n_total=len(group),
                n_valid=available,
                n_missing=len(group) - available,
                n_zero_credit=near_zero,
                n_below_threshold=available - len(included),
                n_eligible=len(included),
                positive_positive=pp,
                positive_negative=pn,
                negative_positive=np_,
                negative_negative=nn,
                n_opposite=pn + np_,
                n_winning=pp + pn,
                disagreement=float(d),
                d_ci_low=lo,
                d_ci_high=hi,
                independence=float(d0),
                excess=float(d - d0),
                excess_ci_low=diff_lo,
                excess_ci_high=diff_hi,
            )
        )
        ranks.append(
            rank_overlap(included, included, "outcome", "credit", fraction, market, "outcome", ref)
        )

    # Compare only common eligible trades, and report entry and exit separately.
    for left_name, right_name in combinations(settings["references"], 2):
        left, right = eligible_by_ref[left_name], eligible_by_ref[right_name]
        shared = sorted(left.keys() & right.keys())
        down = sum(left[key]["credit"] > 0 > right[key]["credit"] for key in shared)
        up = sum(left[key]["credit"] < 0 < right[key]["credit"] for key in shared)
        paired.append(
            dict(
                dataset=market,
                left=left_name,
                right=right_name,
                common=len(shared),
                positive_to_negative=down,
                negative_to_positive=up,
                flips=down + up,
                left_only=len(left) - len(shared),
                right_only=len(right) - len(shared),
            )
        )
        ranks.append(
            rank_overlap(
                [left[k] for k in shared],
                [right[k] for k in shared],
                "credit",
                "credit",
                fraction,
                market,
                left_name,
                right_name,
            )
        )
    return summaries, paired, ranks
