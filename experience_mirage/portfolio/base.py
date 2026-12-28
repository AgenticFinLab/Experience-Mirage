"""Strict constrained portfolio construction for the main protocol."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from portbench.agent_eval.base import MarketSnapshot
from scipy.optimize import linprog, minimize

from ..config.base import MainConfig


class PortfolioConstructionError(RuntimeError):
    """Raised when a portfolio cannot meet the frozen hard constraints."""


@dataclass(frozen=True)
class PortfolioSolution:
    """One feasible optimizer output and its active asset universe."""

    weights: dict[str, float]
    eligible_assets: list[str]


def eligible_assets(snapshot: MarketSnapshot, cfg: MainConfig) -> list[str]:
    """Return a deterministic set with enough joint point-in-time covariance history."""
    assets = []
    for asset, series in snapshot.return_data.items():
        if len(series.dropna()) >= cfg.min_history_observations:
            assets.append(asset)
    assets = sorted(assets)
    while len(assets) >= 2:
        frame = pd.DataFrame({asset: snapshot.return_data[asset].dropna() for asset in assets})
        if len(frame.dropna(how="any")) >= cfg.min_history_observations:
            return assets
        # Drop the shortest point-in-time series to obtain a reproducible covariance universe.
        asset = min(
            assets,
            key=lambda item: (len(snapshot.return_data[item].dropna()), item),
        )
        assets.remove(asset)
    return assets


def strict_mvo(
    snapshot: MarketSnapshot,
    scores: dict[str, float],
    asset_class_map: dict[str, str],
    cfg: MainConfig,
) -> PortfolioSolution:
    """Solve the frozen MVO or raise without a fallback allocation."""
    assets = eligible_assets(snapshot, cfg)
    if len(assets) < 2:
        raise PortfolioConstructionError("Fewer than two assets meet the history requirement.")
    returns = pd.DataFrame(
        {asset: snapshot.return_data[asset].dropna() for asset in assets}
    ).dropna(how="any")
    if len(returns) < cfg.min_history_observations:
        raise PortfolioConstructionError("Eligible assets lack a common history window.")
    mu = returns.mean().to_numpy(dtype=float)
    volatility = returns.std(ddof=1).to_numpy(dtype=float)
    # Fixed-state replays reuse these same moments without redistributing price histories.
    return solve_moments(
        assets, mu, volatility, returns.cov().to_numpy(dtype=float), scores, asset_class_map, cfg
    )


def solve_moments(assets, mu, volatility, covariance, scores, asset_class_map, cfg):
    """Solve under the original ordered universe, bounds and transaction-independent objective."""
    score_vector = np.asarray([float(scores.get(asset, 0.0)) for asset in assets])
    shifted_mu = mu + score_vector * volatility * cfg.mu_scale
    scale = float(np.mean(np.diag(covariance)))
    covariance = covariance + np.eye(len(assets)) * cfg.ridge * max(scale, 1e-12)
    start = _feasible_start(assets, asset_class_map, cfg)

    def objective(weights: np.ndarray) -> float:
        return float(
            -weights @ shifted_mu + 0.5 * cfg.risk_aversion * weights @ covariance @ weights
        )

    constraints = _constraints(assets, asset_class_map, cfg)
    result = minimize(
        objective,
        start,
        method="SLSQP",
        bounds=[(0.0, cfg.max_weight)] * len(assets),
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 1000},
    )
    if not result.success:
        raise PortfolioConstructionError(f"MVO failed: {result.message}")
    weights = {asset: float(result.x[index]) for index, asset in enumerate(assets)}
    if not constraints_ok(weights, asset_class_map, cfg):
        raise PortfolioConstructionError("MVO returned an infeasible portfolio.")
    return PortfolioSolution(weights=weights, eligible_assets=assets)


def project_target(
    target: dict[str, float],
    assets: list[str],
    asset_class_map: dict[str, str],
    cfg: MainConfig,
) -> dict[str, float]:
    """Project a deterministic baseline target onto frozen hard constraints."""
    if len(assets) < 2:
        raise PortfolioConstructionError("Cannot construct a baseline with fewer than two assets.")
    target_vector = np.asarray([float(target.get(asset, 0.0)) for asset in assets])
    start = _feasible_start(assets, asset_class_map, cfg)
    result = minimize(
        lambda weights: float(np.square(weights - target_vector).sum()),
        start,
        method="SLSQP",
        bounds=[(0.0, cfg.max_weight)] * len(assets),
        constraints=_constraints(assets, asset_class_map, cfg),
        options={"ftol": 1e-10, "maxiter": 1000},
    )
    if not result.success:
        raise PortfolioConstructionError(f"Baseline projection failed: {result.message}")
    weights = {asset: float(result.x[index]) for index, asset in enumerate(assets)}
    if not constraints_ok(weights, asset_class_map, cfg):
        raise PortfolioConstructionError("Baseline projection returned an infeasible portfolio.")
    return weights


def constraints_ok(
    weights: dict[str, float],
    asset_class_map: dict[str, str],
    cfg: MainConfig,
) -> bool:
    """Check the complete fixed long-only and profile-constraint set."""
    values = np.asarray(list(weights.values()), dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)):
        return False
    if abs(float(values.sum()) - 1.0) > 1e-6:
        return False
    if np.any(values < -1e-8) or np.any(values > cfg.max_weight + 1e-8):
        return False
    growth = {"equities", "cryptocurrency", "real_estate"}
    defensive = {"bonds", "cash"}
    growth_weight = sum(
        weight for asset, weight in weights.items() if asset_class_map.get(asset) in growth
    )
    defensive_weight = sum(
        weight for asset, weight in weights.items() if asset_class_map.get(asset) in defensive
    )
    return (
        growth_weight <= cfg.max_equity_crypto_real_estate + 1e-8
        and defensive_weight >= cfg.min_bonds_cash - 1e-8
    )


def baseline_target(
    name: str,
    snapshot: MarketSnapshot,
    assets: list[str],
    asset_class_map: dict[str, str],
    cfg: MainConfig,
) -> dict[str, float]:
    """Return a transparent target for one deterministic reference portfolio."""
    if name == "equal_weight":
        return {asset: 1.0 / len(assets) for asset in assets}
    if name == "sixty_forty":
        growth = [
            asset
            for asset in assets
            if asset_class_map.get(asset) in {"equities", "cryptocurrency", "real_estate"}
        ]
        defensive = [asset for asset in assets if asset_class_map.get(asset) in {"bonds", "cash"}]
        if not growth or not defensive:
            raise PortfolioConstructionError("60/40 baseline lacks a required asset group.")
        target = {asset: 0.0 for asset in assets}
        for asset in growth:
            target[asset] = 0.60 / len(growth)
        for asset in defensive:
            target[asset] = 0.40 / len(defensive)
        return target
    returns = pd.DataFrame(
        {asset: snapshot.return_data[asset].dropna() for asset in assets}
    ).dropna(how="any")
    if len(returns) < cfg.min_history_observations:
        raise PortfolioConstructionError("Baseline lacks a common history window.")
    volatility = returns.std(ddof=1).replace(0.0, np.nan)
    inverse_volatility = (1.0 / volatility).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if name == "naive_risk_parity":
        return _normalize(inverse_volatility.to_dict(), assets)
    if name == "covariance_risk_parity":
        covariance = returns.cov().to_numpy(dtype=float)
        weights = _covariance_risk_parity(covariance)
        return {asset: float(weights[index]) for index, asset in enumerate(assets)}
    if name == "minimum_variance":
        return strict_mvo(snapshot, {}, asset_class_map, cfg).weights
    if name == "historical_mvo":
        historical_scores = {
            asset: float(returns[asset].mean() / max(returns[asset].std(ddof=1), 1e-12))
            for asset in assets
        }
        return strict_mvo(snapshot, historical_scores, asset_class_map, cfg).weights
    if name == "black_litterman":
        equilibrium = 1.0 / len(assets)
        views = returns.mean() / returns.std(ddof=1).replace(0.0, np.nan)
        views = views.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return {
            asset: float(0.5 * equilibrium + 0.5 * views[asset] / max(abs(views).sum(), 1e-12))
            for asset in assets
        }
    raise KeyError(f"Unknown deterministic baseline: {name}")


def _constraints(assets: list[str], asset_class_map: dict[str, str], cfg: MainConfig) -> list[dict]:
    """Build SciPy equality and profile inequalities for one active universe."""
    growth = np.asarray(
        [
            asset_class_map.get(asset) in {"equities", "cryptocurrency", "real_estate"}
            for asset in assets
        ],
        dtype=float,
    )
    defensive = np.asarray(
        [asset_class_map.get(asset) in {"bonds", "cash"} for asset in assets], dtype=float
    )
    return [
        {"type": "eq", "fun": lambda weights: float(weights.sum() - 1.0)},
        {
            "type": "ineq",
            "fun": lambda weights: float(cfg.max_equity_crypto_real_estate - growth @ weights),
        },
        {"type": "ineq", "fun": lambda weights: float(defensive @ weights - cfg.min_bonds_cash)},
    ]


def _feasible_start(
    assets: list[str], asset_class_map: dict[str, str], cfg: MainConfig
) -> np.ndarray:
    """Find a feasible point before optimization without inventing a fallback result."""
    growth = np.asarray(
        [
            asset_class_map.get(asset) in {"equities", "cryptocurrency", "real_estate"}
            for asset in assets
        ],
        dtype=float,
    )
    defensive = np.asarray(
        [asset_class_map.get(asset) in {"bonds", "cash"} for asset in assets], dtype=float
    )
    result = linprog(
        c=np.zeros(len(assets)),
        A_ub=np.vstack([growth, -defensive]),
        b_ub=np.asarray([cfg.max_equity_crypto_real_estate, -cfg.min_bonds_cash]),
        A_eq=np.ones((1, len(assets))),
        b_eq=np.asarray([1.0]),
        bounds=[(0.0, cfg.max_weight)] * len(assets),
        method="highs",
    )
    if not result.success:
        raise PortfolioConstructionError(f"Frozen constraints are infeasible: {result.message}")
    return np.asarray(result.x, dtype=float)


def _normalize(values: dict[str, float], assets: list[str]) -> dict[str, float]:
    """Normalize a non-negative target without adding missing assets."""
    total = sum(max(0.0, float(values.get(asset, 0.0))) for asset in assets)
    if total <= 0:
        raise PortfolioConstructionError("Baseline target has no positive mass.")
    return {asset: max(0.0, float(values.get(asset, 0.0))) / total for asset in assets}


def _covariance_risk_parity(covariance: np.ndarray) -> np.ndarray:
    """Compute a small fixed-point covariance-aware risk-parity target."""
    n_assets = covariance.shape[0]
    weights = np.full(n_assets, 1.0 / n_assets)
    for _ in range(500):
        marginal = covariance @ weights
        contribution = weights * marginal
        target = float(contribution.mean())
        adjustment = np.sqrt(np.maximum(target, 1e-12) / np.maximum(contribution, 1e-12))
        updated = weights * adjustment
        updated /= updated.sum()
        if np.max(np.abs(updated - weights)) < 1e-10:
            return updated
        weights = updated
    return weights
