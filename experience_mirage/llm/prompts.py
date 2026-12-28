"""Sparse decision and reflection prompts for the main protocol."""

from __future__ import annotations

import json
from typing import Any

from portbench.agent_eval.base import MarketSnapshot

from ..config.base import MainConfig
from .parsing import SignalParseError, extract_json_object


def decision_prompt(
    snapshot: MarketSnapshot,
    eligible_assets: list[str],
    memory_text: str,
    cfg: MainConfig,
    current_weights: dict[str, float] | None = None,
) -> str:
    """Build a compact point-in-time prompt for at most twenty signals."""
    indicators = []
    for asset in eligible_assets:
        prices = snapshot.price_data[asset].dropna()
        returns = snapshot.return_data[asset].dropna()
        if prices.empty or returns.empty:
            continue
        trailing = float(prices.iloc[-1] / prices.iloc[max(0, len(prices) - 22)] - 1.0)
        volatility = float(returns.iloc[-21:].std(ddof=1)) if len(returns) > 1 else 0.0
        indicators.append(
            {
                "asset": asset,
                "last_price": round(float(prices.iloc[-1]), 4),
                "trailing_21d_return": round(trailing, 6),
                "trailing_21d_volatility": round(volatility, 6),
            }
        )
    schema = {
        "abstain": "boolean",
        "signals": [
            {
                "asset": "eligible ticker",
                "score": "float in [-1, 1]",
                "confidence": "float in [0, 1]",
                "thesis": "short string",
            }
        ],
    }
    blocks = [
        "Select at most the configured number of non-neutral investment signals.",
        "Omitted assets are neutral. Return abstain=true with an empty list when no signal is justified.",
        "Use only this point-in-time observation and mature admitted experience.",
        f"Decision date: {snapshot.decision_date.isoformat()}",
        f"Eligible assets: {json.dumps(eligible_assets)}",
        "Copy asset identifiers exactly from Eligible assets, including suffixes and punctuation.",
        f"Indicators: {json.dumps(indicators, separators=(',', ':'))}",
        f"Market regime: {snapshot.market_regime}",
    ]
    if current_weights is not None:
        visible_weights = {
            asset: round(float(current_weights.get(asset, 0.0)), 8) for asset in eligible_assets
        }
        blocks.append(
            "Inherited portfolio before the decision: "
            f"{json.dumps(visible_weights, sort_keys=True)}"
        )
    blocks.extend(
        [
            f"Experience memory: {memory_text or 'none'}",
            f"Return only JSON matching {json.dumps(schema)}. The signals list has at most {cfg.max_signals} items.",
        ]
    )
    return "\n\n".join(blocks)


def parse_sparse_signals(
    text: str,
    eligible_assets: list[str],
    cfg: MainConfig,
) -> tuple[dict[str, float], dict[str, str], float, bool]:
    """Validate a sparse signal response without manufacturing omitted signals."""
    payload = extract_json_object(text)
    abstain = payload.get("abstain")
    signals = payload.get("signals")
    if not isinstance(abstain, bool) or not isinstance(signals, list):
        raise SignalParseError("Sparse response requires boolean abstain and list signals.")
    if len(signals) > cfg.max_signals:
        raise SignalParseError("Sparse response exceeds max_non_neutral signals.")
    if abstain and signals:
        raise SignalParseError("Abstaining response cannot include signals.")
    scores: dict[str, float] = {}
    thesis: dict[str, str] = {}
    confidences: list[float] = []
    for item in signals:
        if not isinstance(item, dict):
            raise SignalParseError("Each sparse signal must be an object.")
        asset = str(item.get("asset", ""))
        if asset not in eligible_assets or asset in scores:
            raise SignalParseError(f"Unknown or duplicate sparse signal asset: {asset}")
        try:
            score = float(item["score"])
            confidence = float(item["confidence"])
        except (KeyError, TypeError, ValueError) as exc:
            raise SignalParseError(f"Invalid sparse signal fields for {asset}") from exc
        if not cfg.score_min <= score <= cfg.score_max:
            raise SignalParseError(f"Sparse score out of range for {asset}")
        if not 0.0 <= confidence <= 1.0:
            raise SignalParseError(f"Sparse confidence out of range for {asset}")
        scores[asset] = score
        thesis[asset] = str(item.get("thesis", "")).strip()
        confidences.append(confidence)
    confidence = float(sum(confidences) / len(confidences)) if confidences else 0.0
    return scores, thesis, confidence, abstain


def reflection_prompt(payload: dict[str, Any], gated: bool) -> str:
    """Build one separate reflection request after an outcome matures."""
    visible = dict(payload)
    required_verdict = None
    if not gated:
        visible = {
            "decision": payload["decision"],
            "market_outcome": payload["market_outcome"],
            "actual_net_return": payload["actual_net_return"],
        }
    else:
        required_verdict = verdict_from_signal_ce(float(payload["signal_ce"]))
        visible["attributed_signal_verdict"] = required_verdict
    schema = {
        "verdict": "helped|hurt|inconclusive",
        "causal_summary": "short string",
        "reusable_lesson": "short string",
        "applicability": "short string",
        "risk_warning": "short string",
    }
    mode = "attribution evidence" if gated else "raw decision outcome"
    instructions = [
        f"Reflect on this mature portfolio decision using only the supplied {mode}.",
        "Do not invent unobserved causes or future information.",
    ]
    if required_verdict is not None:
        instructions.append(
            "The verdict is an accounting label for the LLM signal contribution, not a judgment of total portfolio PnL. "
            f"Return verdict={required_verdict} exactly and write the lesson consistently with that attributed verdict."
        )
    instructions.extend(
        [
            f"Evidence: {json.dumps(visible, sort_keys=True, default=str)}",
            f"Return only JSON matching {json.dumps(schema)}.",
        ]
    )
    return "\n\n".join(instructions)


def parse_reflection(
    text: str,
    expected_verdict: str | None = None,
) -> tuple[str, int, dict[str, str]]:
    """Validate a reflection and return its rendered lesson and ternary label."""
    payload = extract_json_object(text)
    required = ["verdict", "causal_summary", "reusable_lesson", "applicability", "risk_warning"]
    if any(
        not isinstance(payload.get(field), str) or not payload[field].strip() for field in required
    ):
        raise SignalParseError("Reflection response omits a required non-empty string.")
    verdict = str(payload["verdict"]).lower()
    labels = {"helped": 1, "hurt": -1, "inconclusive": 0}
    if verdict not in labels:
        raise SignalParseError("Reflection verdict is invalid.")
    if expected_verdict is not None and verdict != expected_verdict:
        raise SignalParseError(
            f"Reflection verdict {verdict!r} conflicts with accounting verdict {expected_verdict!r}."
        )
    fields = {field: str(payload[field]).strip() for field in required}
    lesson = " ".join(
        [
            f"Verdict: {fields['verdict']}.",
            fields["causal_summary"],
            f"Lesson: {fields['reusable_lesson']}",
            f"Apply when: {fields['applicability']}",
            f"Risk: {fields['risk_warning']}",
        ]
    )
    return lesson, labels[verdict], fields


def verdict_from_signal_ce(signal_ce: float) -> str:
    """Map the accounting signal contribution to the reflection verdict vocabulary."""
    if signal_ce > 0.0:
        return "helped"
    if signal_ce < 0.0:
        return "hurt"
    return "inconclusive"
