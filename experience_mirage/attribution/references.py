"""Reference actions available at the historical decision cutoff."""

from ..portfolio.base import (
    PortfolioConstructionError,
    baseline_target,
    eligible_assets,
    project_target,
    strict_mvo,
)


def reference_targets(snapshot, classes: dict, cfg) -> dict:
    """Compute the market-only reference weights once per decision cutoff."""
    assets = eligible_assets(snapshot, cfg)
    targets = {}
    for name, policy in (("equal", "equal_weight"), ("invvol", "naive_risk_parity")):
        try:
            target = baseline_target(policy, snapshot, assets, classes, cfg)
            targets[name] = project_target(target, assets, classes, cfg)
        except PortfolioConstructionError as error:
            targets[name] = str(error)
    try:
        targets["neutral_mvo"] = strict_mvo(snapshot, {}, classes, cfg).weights
    except PortfolioConstructionError as error:
        targets["neutral_mvo"] = str(error)
    return targets
