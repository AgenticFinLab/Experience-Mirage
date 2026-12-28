"""Stage the fixed universe from a local wide panel of closes or daily industry returns."""

import json
from pathlib import Path

import pandas as pd

from ..config.base import CONFIGS, ROOT


def stage(market: str, path: Path, return_percent: bool = False):
    """Preserve vendor column order and listing gaps. Input dates are ISO calendar days."""
    groups = json.loads((CONFIGS / "markets" / f"{market}.json").read_text(encoding="utf8"))
    data = pd.read_csv(path, index_col="date", parse_dates=True)
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError("Supply one row per date in chronological order.")
    if return_percent:
        if market != "ff49":
            raise ValueError("Percentage-return conversion is specific to FF49.")
        # Accumulate the original pre-window return history before trimming the panel.
        data = 100 * (1 + data.replace([-99.99, -999], float("nan")) / 100).cumprod()
    data = data.loc["2015-01-01":"2025-12-31"]
    destination = ROOT / "data" / market
    destination.mkdir(exist_ok=False, parents=True)
    for group, symbols in groups.items():
        columns = {}
        for symbol in symbols:
            close = data[symbol.removeprefix("yahoo_")]
            columns[symbol + "_close"] = close
            if market == "portbench":
                columns[symbol + "_return"] = close.pct_change(fill_method=None)
        pd.DataFrame(columns).to_csv(destination / f"{group}.csv", index_label="date")
    return destination
