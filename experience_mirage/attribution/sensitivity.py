"""Reprice frozen trades across cost and materiality conditions."""

import pandas as pd


def sensitivity(frame, settings):
    """Vary assumed costs on frozen actions and retain the denominator under every threshold."""
    grouped, detail = [], []
    for multiplier in settings["cost_multipliers"]:
        actual = (1 - multiplier * frame.rate * frame.turnover) * (1 + frame.gross) - 1
        reference = (1 - multiplier * frame.rate * frame.ref_turnover) * (1 + frame.ref_gross) - 1
        credit = actual - reference
        for bp in settings["thresholds_bp"]:
            eligible = (actual.abs() >= bp / 10000) & (credit.abs() >= bp / 10000)
            marked = frame.assign(
                eligible=eligible,
                opposite=eligible & (actual * credit < 0),
                valid_eligible=eligible & frame.valid,
                valid_opposite=eligible & frame.valid & (actual * credit < 0),
            )

            grouped.append(_aggregate(marked, ["dataset", "reference"], multiplier, bp))
            if (
                bp == settings["main_threshold_bp"]
                and multiplier == settings["main_cost_multiplier"]
            ):
                detail.append(
                    _aggregate(
                        marked,
                        ["dataset", "model", "method", "feedback", "reference"],
                        multiplier,
                        bp,
                    )
                )
    return pd.concat(grouped), pd.concat(detail)


def _aggregate(marked, keys, multiplier, bp):
    counts = (
        marked.groupby(keys)
        .agg(
            n=("source_id", "size"),
            valid=("valid", "sum"),
            failure_holds=("failure_hold", "sum"),
            eligible=("eligible", "sum"),
            opposite=("opposite", "sum"),
            valid_eligible=("valid_eligible", "sum"),
            valid_opposite=("valid_opposite", "sum"),
        )
        .reset_index()
    )
    return counts.assign(cost_multiplier=multiplier, threshold_bp=bp)
