"""Auditable certainty-equivalent and daily shadow-path accounting."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd


def certainty_equivalent(values: list[float], risk_aversion: float) -> float:
    """Compute the pre-registered daily certainty-equivalent score."""
    if not values:
        raise ValueError("CE requires at least one realized daily return.")
    array = np.asarray(values, dtype=float)
    return float(array.sum() - 0.5 * risk_aversion * np.square(array - array.mean()).sum())


def daily_path(
    provider: Any,
    weights: dict[str, float],
    start: date,
    end: date,
) -> list[float]:
    """Construct an aligned daily shadow return path from realized returns."""
    series = []
    for asset, weight in weights.items():
        if abs(weight) < 1e-12:
            continue
        returns = provider.get_return_series(asset, start, end)
        if returns.empty:
            continue
        returns = returns[returns.index.date > start]
        series.append(returns.rename(asset))
    if not series:
        raise ValueError("No realized daily returns for the shadow portfolio.")
    frame = pd.concat(series, axis=1).fillna(0.0)
    ordered_weights = pd.Series(weights, dtype=float).reindex(frame.columns).fillna(0.0)
    return [float(value) for value in frame.dot(ordered_weights)]
