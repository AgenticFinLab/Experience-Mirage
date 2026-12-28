"""Kernel ridge forecasts and common-calendar contrasts for the offline diagnostic."""

from collections import Counter

import numpy as np
from scipy.linalg import solve

COMPARATORS = (
    "current_only",
    "shuffled_history",
    "direct_current",
    "random_expectation",
    "credit_only",
    "nearest_state",
)
SCORED = ("full", "current_only", "shuffled_history", "direct_current")


def forecast(train_x, train_y, train_dates, target_x):
    """Solve one frozen month-weighted kernel regression without tuning."""
    x = np.asarray(train_x, dtype=float)
    z = np.asarray(target_x, dtype=float)
    y = np.asarray(train_y, dtype=float)
    counts = Counter(train_dates)
    weights = np.asarray([1 / counts[d] for d in train_dates])
    center = np.average(x, axis=0, weights=weights)
    variance = np.average((x - center) ** 2, axis=0, weights=weights)
    keep = variance > 1e-24
    ymean = float(np.average(y, weights=weights))
    if not keep.any():
        return np.full(len(z), ymean)
    x = (x[:, keep] - center[keep]) / np.sqrt(variance[keep])
    z = (z[:, keep] - center[keep]) / np.sqrt(variance[keep])

    def kernel(left, right):
        distance = (
            np.square(left).sum(axis=1)[:, None]
            + np.square(right).sum(axis=1)[None, :]
            - 2 * left @ right.T
        )
        return np.exp(-np.maximum(distance, 0) / left.shape[1])

    root = np.sqrt(weights)
    matrix = kernel(x, x) * root[:, None] * root[None, :]
    matrix.flat[:: len(matrix) + 1] += 1
    coefficient = solve(matrix, root * (y - ymean), assume_a="pos", overwrite_a=True)
    return kernel(z, x) @ (root * coefficient) + ymean


def analyze(units, protocol):
    result = {
        "status": "complete",
        "provider_calls": 0,
        "units": units,
        "signal_pass": False,
        "economic_pass": False,
    }
    if len(units) != 9 or any(u["status"] != "sufficient" for u in units):
        return {**result, "conclusion": "insufficient_data"}
    dates = sorted(set.intersection(*[set(m["target_date"] for m in u["months"]) for u in units]))
    if len(dates) < 18:
        return {**result, "conclusion": "insufficient_common_calendar"}
    lookup = [{m["target_date"]: m["values"] for m in u["months"]} for u in units]
    panel = np.asarray(
        [[[rows[d]["full"] - rows[d][c] for c in COMPARATORS] for d in dates] for rows in lookup]
    )
    rng = np.random.default_rng(protocol["inference"]["seed"])
    draws = []
    for _ in range(protocol["inference"]["bootstrap_repetitions"]):
        indices = [int(rng.integers(len(dates)))]
        for _ in range(1, len(dates)):
            indices.append(
                int(rng.integers(len(dates)))
                if rng.random() < 1 / 3
                else (indices[-1] + 1) % len(dates)
            )
        draws.append(panel[:, indices].mean(axis=(0, 1)))
    tail = 0.05 / (2 * len(COMPARATORS))
    intervals = np.quantile(draws, [tail, 1 - tail], axis=0)
    result["common_dates"] = dates
    result["comparisons"] = {
        c: {"mean": float(panel[:, :, i].mean()), "bonferroni_interval": intervals[:, i].tolist()}
        for i, c in enumerate(COMPARATORS)
    }
    result["dataset_gains"] = {
        d: {
            c: float(panel[[j for j, u in enumerate(units) if u["dataset"] == d], :, i].mean())
            for i, c in enumerate(COMPARATORS)
        }
        for d in protocol["datasets"]
    }
    result["signal_pass"] = bool(
        (intervals[0] > 0).all()
        and all(
            result["dataset_gains"][d][c] > 0
            for d in protocol["datasets"]
            for c in ("current_only", "shuffled_history")
        )
    )
    result["gate_mean"] = float(np.mean([rows[d]["gate"] for rows in lookup for d in dates]))
    result["economic_pass"] = result["signal_pass"] and result["gate_mean"] > 0
    result["conclusion"] = (
        "retrospective_signal" if result["signal_pass"] else "no_frozen_cross_panel_signal"
    )
    return result
