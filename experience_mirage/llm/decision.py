"""Public LLM services used by main execution, audit, and diagnostics."""

from __future__ import annotations

from ..config.base import MainConfig
from .client import ConfiguredLLM
from .parsing import SignalParseError
from .prompts import parse_sparse_signals


def complete_and_parse_decision(
    llm: ConfiguredLLM,
    prompt: str,
    assets: list[str],
    cfg: MainConfig,
) -> tuple[dict[str, float], dict[str, str], float, bool]:
    """Call once and retry only a decision parse miss."""
    text = llm.complete(prompt, role="decision")
    try:
        parsed = parse_sparse_signals(text, assets, cfg)
        llm.calls[-1].parse_ok = True
        return parsed
    except SignalParseError:
        retry = llm.retry_parse(prompt, role="decision")
        parsed = parse_sparse_signals(retry, assets, cfg)
        llm.calls[-1].parse_ok = True
        return parsed
