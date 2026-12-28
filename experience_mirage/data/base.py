"""PortBench data provider helpers and point-in-time regime labels."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from portbench.agent_eval.base import MarketSnapshot
from portbench.qa_builder.base import DataProvider
from portbench.qa_builder.mock_data import MockDataProvider
from portbench.qa_builder.processed_data import ProcessedDataProvider


class PriceDerivedSimpleReturnProvider:
    """Expose one simple-return definition derived from cutoff-bounded prices."""

    def __init__(self, provider: DataProvider, lookback_calendar_days: int = 10) -> None:
        if lookback_calendar_days < 1:
            raise ValueError("Return lookback must be positive")
        self.provider = provider
        self.lookback_calendar_days = int(lookback_calendar_days)

    def get_return_series(
        self,
        asset: str,
        start: date,
        end: date,
    ) -> pd.Series:
        """Compute daily simple returns from the same provider's price series."""
        if start > end:
            raise ValueError("Return-series start must not exceed end")

        # Include a prior calendar window so the first requested date can have
        # a return relative to the last available earlier close.
        price_start = start - timedelta(days=self.lookback_calendar_days)
        prices = self.provider.get_price_series(asset, price_start, end)
        prices = prices.astype(float).sort_index()
        if prices.index.duplicated().any():
            raise ValueError(f"Duplicate price dates for {asset}")
        returns = prices.pct_change(fill_method=None).dropna()
        mask = (returns.index.date >= start) & (returns.index.date <= end)
        return returns.loc[mask].rename(asset)

    def __getattr__(self, name: str) -> Any:
        """Delegate every non-return provider method without altering it."""
        return getattr(self.provider, name)


def asset_class_map(provider: DataProvider) -> dict[str, str]:
    """Build the standard PortBench asset-class mapping."""
    asset_classes = ["equities", "bonds", "commodities", "real_estate", "cryptocurrency", "cash"]
    mapping: dict[str, str] = {}
    for asset_class in asset_classes:
        for asset in provider.list_assets(asset_class):
            mapping[asset] = asset_class
    return mapping


def build_provider(
    cfg: Any,
    provider_name: str,
    seed: int,
) -> PriceDerivedSimpleReturnProvider:
    """
    Construct a PortBench data provider.

    Processed mode requires the PortBench processed directory. Mock mode is
    used for tests and dry runs.
    """
    if provider_name == "mock":
        return PriceDerivedSimpleReturnProvider(MockDataProvider(seed=seed))
    if provider_name != "processed":
        raise ValueError(f"Unknown data.provider: {provider_name}")
    data_dir = Path(cfg.portbench_data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"PortBench processed data not found at {data_dir}. "
            "See docs/datasets.md for the required panel."
        )
    return PriceDerivedSimpleReturnProvider(ProcessedDataProvider(data_dir=str(data_dir)))


def rebalance_dates(start: date, end: date, freq: str) -> list[date]:
    """Return decision dates in [start, end), leaving a forward holding window."""
    freq_map = {"weekly": "W-FRI", "monthly": "BMS", "quarterly": "QS-JAN"}
    if freq not in freq_map:
        raise KeyError(f"Unsupported rebalance_freq: {freq}")
    stamps = pd.bdate_range(start, end, freq=freq_map[freq])
    return [stamp.date() for stamp in stamps if stamp.date() < end]


def as_of_date(decision_date: date, lag_days: int) -> date:
    """Move the observation cutoff before the decision date."""
    return decision_date - timedelta(days=lag_days)


def label_regime(snapshot: MarketSnapshot, cfg: Any) -> str:
    """
    Map the PortBench regime onto the protocol buckets.

    Overlay correlation_stress when mean |off-diagonal corr| is high.
    """
    raw = str(snapshot.market_regime or "sideways")
    label = cfg.regime_map.get(raw, raw)
    corr = snapshot.get_correlation()
    if corr is not None and not corr.empty and corr.shape[0] >= 2:
        values = corr.to_numpy(dtype=float)
        mask = ~np.eye(values.shape[0], dtype=bool)
        off_diag = values[mask]
        if off_diag.size and float(abs(off_diag).mean()) >= cfg.corr_stress_threshold:
            return "correlation_stress"
    return label


def subsequent_returns(
    provider: DataProvider,
    assets: list[str],
    start: date,
    end: date,
) -> dict[str, float]:
    """Compound returns on (start, end], used only after the decision."""
    realized: dict[str, float] = {}
    for asset in assets:
        series = provider.get_return_series(asset, start, end)
        if series.empty:
            realized[asset] = 0.0
            continue
        # Drop the start-date observation if the provider includes it.
        if series.index[0].date() <= start:
            series = series.iloc[1:]
        if series.empty:
            realized[asset] = 0.0
            continue
        realized[asset] = float((1.0 + series.dropna()).prod() - 1.0)
    return realized


def maturity_price_window(
    provider: DataProvider,
    assets: list[str],
    start: date,
    end: date,
) -> dict[str, dict[str, float]]:
    """Capture realized start/end close prices for a settled-outcome artifact.

    This is an audit field. It is collected by the backtest runner but never
    placed in decision prompts or made retrievable before the contract matures.
    """
    windows: dict[str, dict[str, float]] = {}
    for asset in assets:
        prices = provider.get_price_series(asset, start, end).dropna()
        if prices.empty:
            continue
        windows[asset] = {
            "start": float(prices.iloc[0]),
            "end": float(prices.iloc[-1]),
        }
    return windows
