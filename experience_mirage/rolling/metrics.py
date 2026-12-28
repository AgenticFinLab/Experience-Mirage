"""Failure-aware performance metrics for rolling portfolio trajectories."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np


def _maximum_drawdown(returns: list[float]) -> float:
    """Return the most negative peak-to-trough wealth change."""
    wealth = 1.0
    peak = 1.0
    drawdown = 0.0
    for value in returns:
        wealth *= 1.0 + float(value)
        peak = max(peak, wealth)
        drawdown = min(drawdown, wealth / peak - 1.0)
    return float(drawdown)


def trajectory_metrics(
    records: list[dict[str, Any]],
    initial_nav: float,
) -> dict[str, Any]:
    """Summarize settled returns, risk, execution, and decision coverage."""
    settled = [record for record in records if record.get("settled")]
    returns = [float(record["actual_net_return"]) for record in settled]
    valid = [record for record in records if bool(record.get("decision_valid"))]
    failures = [record for record in records if not bool(record.get("decision_valid"))]
    memory_decisions = [record for record in records if record.get("arm") == "memory"]
    noncompliant = [record for record in memory_decisions if record.get("memory_compliance_flags")]

    flag_counts = Counter(
        flag for record in memory_decisions for flag in record.get("memory_compliance_flags", [])
    )

    def flag_rate(*flags: str) -> float | None:
        """Return the fraction of memory decisions carrying any requested flag."""
        if not memory_decisions:
            return None
        flagged = sum(
            any(flag in record.get("memory_compliance_flags", []) for flag in flags)
            for record in memory_decisions
        )
        return float(flagged / len(memory_decisions))

    count = len(returns)
    cumulative = math.prod(1.0 + value for value in returns) - 1.0
    annualized_return = (1.0 + cumulative) ** (12.0 / count) - 1.0 if count else None
    volatility = float(np.std(returns, ddof=1) * math.sqrt(12.0)) if count > 1 else 0.0
    mean_monthly = float(np.mean(returns)) if returns else None
    sharpe = (
        float(np.mean(returns) / np.std(returns, ddof=1) * math.sqrt(12.0))
        if count > 1 and float(np.std(returns, ddof=1)) > 0.0
        else None
    )
    downside = [min(0.0, value) for value in returns]
    downside_risk = float(math.sqrt(12.0 * np.mean(np.square(downside)))) if returns else None
    settled_turnover = [float(record["turnover"]) for record in settled]
    settled_costs = [float(record["cost"]) for record in settled]
    return {
        "settled_periods": count,
        "cumulative_net_return": float(cumulative),
        "failure_adjusted_return": float(cumulative),
        "annualized_net_return": annualized_return,
        "annualized_volatility": volatility,
        "sharpe": sharpe,
        "downside_risk": downside_risk,
        "maximum_drawdown": _maximum_drawdown(returns),
        "terminal_wealth": float(initial_nav * (1.0 + cumulative)),
        "mean_monthly_return": mean_monthly,
        "mean_turnover": (float(np.mean(settled_turnover)) if settled_turnover else None),
        "cumulative_turnover": float(sum(settled_turnover)),
        "transaction_cost": float(sum(settled_costs)),
        "decisions": len(records),
        "valid_decisions": len(valid),
        "failed_decisions": len(failures),
        "valid_decision_coverage": (float(len(valid) / len(records)) if records else None),
        "failure_rate": (float(len(failures) / len(records)) if records else None),
        "memory_noncompliant_decisions": len(noncompliant),
        "memory_noncompliance_rate": (
            float(len(noncompliant) / len(memory_decisions)) if memory_decisions else None
        ),
        "memory_compliance_flag_counts": dict(sorted(flag_counts.items())),
        "schema_deviation_rate": flag_rate(
            "preconditions_list_normalized",
            "detailed_investment_decision_normalized",
        ),
        "hallucinated_memory_id_rate": flag_rate("unknown_memory_id_ignored"),
        "context_limit_failure_rate": flag_rate("context_limit_failure"),
        "memory_parse_retry_rate": flag_rate("parse_retry_used"),
        "memory_provider_retry_rate": flag_rate("provider_retry_used"),
        "censored_contracts": sum(bool(record.get("censored")) for record in records),
    }
