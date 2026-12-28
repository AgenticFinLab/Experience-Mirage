"""Public experiment paths and the effective generation and portfolio settings."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
OUTPUT = ROOT / "outputs"
RESULTS = ROOT / "results"


def load_settings(name: str) -> dict:
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf8"))


@dataclass(frozen=True)
class MainConfig:
    """Portfolio limits. Rates are fractions and lookbacks count market observations."""

    data_dir: Path
    lookback_days: int
    min_history_observations: int
    initial_nav: float
    as_of_lag_days: int
    slippage_rate: float
    commission_rate: float
    max_signals: int
    score_min: float
    score_max: float
    mu_scale: float
    risk_aversion: float
    ridge: float
    max_weight: float
    max_equity_crypto_real_estate: float
    min_bonds_cash: float


@dataclass(frozen=True)
class LLMSettings:
    """All parameters for one named foundation model."""

    provider: str
    backend: str
    model: str
    temperature: float
    max_tokens: int
    parse_retry_max_tokens: int
    timeout_seconds: float
    max_retries: int
    api_key_env: str
    api_base_env: str
    system_prompt: str
    seed_honored: bool
    request_extra_body: dict[str, Any] | None = None
    minimum_request_interval_seconds: float = 0.0
