"""Retrieve only mature sources and compare feasible actions from common holdings."""

from __future__ import annotations

import hashlib
import json
import math
import random
from datetime import date
from typing import Any

import numpy as np

from ..data.base import subsequent_returns


def _month_distance(source: date, target: date) -> int:
    return (target.year - source.year) * 12 + target.month - source.month


def _source_pool(methods: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for method, result in methods.items():
        for record in result["records"]:
            if not record.get("settled") or not record.get("decision_valid"):
                continue
            if not record.get("memory_formed"):
                continue
            if int(record.get("attribution_label") or 0) not in {-1, 1}:
                continue
            rows.append({**record, "source_method": method})
    return rows


def _candidate_records(
    protocol: dict[str, Any],
    pool: list[dict[str, Any]],
    target: dict[str, Any],
) -> list[dict[str, Any]]:
    target_date = date.fromisoformat(str(target["decision_date"]))
    target_state = json.loads(str(target["state_summary"]))
    minimum_age = int(protocol["design"]["minimum_source_age_months"])
    maximum_age = int(protocol["design"]["maximum_source_age_months"])
    eligible = []
    for source in pool:
        maturity = date.fromisoformat(str(source["maturity_date"]))
        if maturity >= target_date:
            continue
        source_date = date.fromisoformat(str(source["decision_date"]))
        age = _month_distance(source_date, target_date)
        if not minimum_age <= age <= maximum_age:
            continue
        distance = _state_distance(json.loads(str(source["state_summary"])), target_state)
        if distance is None or not math.isfinite(distance):
            continue
        eligible.append({**source, "source_age_months": age, "state_distance": distance})
    eligible.sort(
        key=lambda row: (
            float(row["state_distance"]),
            -abs(float(row["decision_contribution"])),
            str(row["decision_id"]),
        )
    )
    limit = int(protocol["design"]["candidate_memories_per_target"])
    selected = []
    method_counts: dict[str, int] = {}
    for row in eligible:
        method = str(row["source_method"])
        if method_counts.get(method, 0) >= 2:
            continue
        selected.append(row)
        method_counts[method] = method_counts.get(method, 0) + 1
        if len(selected) == limit:
            break
    return selected


def _historical_examples(
    protocol: dict[str, Any], history: list[dict[str, Any]], target_date: str
) -> list[dict[str, Any]]:
    rows = [
        {key: value for key, value in row.items() if key != "target_decision_date"}
        for row in history
        if str(row["target_decision_date"]) < target_date
    ]
    rows.sort(key=lambda row: (row["source_age_months"], row["state_distance"]))
    limit = int(protocol["design"]["historical_transfers_per_target"])
    positive = [row for row in rows if float(row["settled_net_utility_bp"]) > 0]
    negative = [row for row in rows if float(row["settled_net_utility_bp"]) < 0]
    half = limit // 2
    selected = positive[-half:] + negative[-half:]
    selected.sort(key=lambda row: (row["source_age_months"], row["state_distance"]))
    return selected[:limit]


def _transfer_history(
    protocol: dict[str, Any],
    pure: dict[str, Any],
    pool: list[dict[str, Any]],
    market: Any,
    assets: list[str],
    aliases: dict[str, str],
    cfg: Any,
) -> list[dict[str, Any]]:
    """Build settled pre-target demonstrations from corrected real memories."""
    history = []
    cost_rate = float(cfg.slippage_rate) + float(cfg.commission_rate)
    for target in pure["records"]:
        if not target.get("settled"):
            continue
        candidates = _candidate_records(protocol, pool, target)
        if not candidates:
            continue
        current = {asset: float(target["previous_weights"].get(asset, 0.0)) for asset in assets}
        base = {asset: float(target["executed_weights"].get(asset, 0.0)) for asset in assets}
        actions = _candidate_actions(
            candidates,
            base,
            current,
            assets,
            aliases,
            float(protocol["design"]["memory_blend_strength"]),
        )
        realized = subsequent_returns(
            market,
            assets,
            date.fromisoformat(str(target["decision_date"])),
            date.fromisoformat(str(target["maturity_date"])),
        )
        ignore = _evaluate(current, base, realized, cost_rate)
        for candidate in actions:
            apply_value = _evaluate(current, candidate["apply_weights"], realized, cost_rate)
            history.append(
                {
                    "target_decision_date": str(target["decision_date"]),
                    "source_age_months": int(candidate["source_age_months"]),
                    "source_credit_bp": float(candidate["source_credit_bp"]),
                    "state_distance": float(candidate["state_distance"]),
                    "action_turnover": float(candidate["apply_turnover_from_current"]),
                    "settled_net_utility_bp": round(
                        (apply_value["net_return"] - ignore["net_return"]) * 10000,
                        3,
                    ),
                }
            )
    return history


def _asset_aliases(assets: list[str]) -> dict[str, str]:
    return {asset: f"A{index + 1:03d}" for index, asset in enumerate(sorted(assets))}


def _target_state(record: dict[str, Any], aliases: dict[str, str]) -> dict[str, Any]:
    state = json.loads(str(record["state_summary"]))
    indicators = [
        {
            "asset": aliases[str(row["asset"])],
            "return_21d": float(row["return_21d"]),
            "volatility_21d": float(row["volatility_21d"]),
        }
        for row in state.get("indicators", [])
        if str(row.get("asset")) in aliases
    ]
    indicators.sort(key=lambda row: float(row["return_21d"]))
    extremes = indicators[:5] + indicators[-5:] if len(indicators) > 10 else indicators
    return {
        "regime": str(state.get("market_regime", "unknown")),
        "breadth_positive": round(
            float(np.mean([float(row["return_21d"]) > 0 for row in indicators])), 4
        )
        if indicators
        else None,
        "mean_volatility_21d": round(
            float(np.mean([float(row["volatility_21d"]) for row in indicators])), 6
        )
        if indicators
        else None,
        "return_extremes": extremes,
    }


def _top_weights(weights: dict[str, float], aliases: dict[str, str]) -> list[dict[str, Any]]:
    rows = sorted(weights.items(), key=lambda item: (-float(item[1]), item[0]))[:10]
    return [{"asset": aliases[asset], "weight": round(float(weight), 6)} for asset, weight in rows]


def _turnover(left: dict[str, float], right: dict[str, float]) -> float:
    return float(
        math.fsum(
            abs(float(left.get(asset, 0.0)) - float(right.get(asset, 0.0)))
            for asset in set(left) | set(right)
        )
    )


def _candidate_actions(
    candidates: list[dict[str, Any]],
    base: dict[str, float],
    current: dict[str, float],
    assets: list[str],
    aliases: dict[str, str],
    blend_strength: float,
) -> list[dict[str, Any]]:
    output = []
    for index, source in enumerate(candidates):
        sign = int(source["attribution_label"])
        aligned = source["executed_weights"] if sign > 0 else source["neutral_weights"]
        opposed = source["neutral_weights"] if sign > 0 else source["executed_weights"]
        delta = {
            asset: float(aligned.get(asset, 0.0)) - float(opposed.get(asset, 0.0))
            for asset in assets
        }
        apply_weights = {
            asset: (1.0 - blend_strength) * float(base.get(asset, 0.0))
            + blend_strength * float(aligned.get(asset, 0.0))
            for asset in assets
        }
        invert_weights = {
            asset: (1.0 - blend_strength) * float(base.get(asset, 0.0))
            + blend_strength * float(opposed.get(asset, 0.0))
            for asset in assets
        }
        largest = sorted(delta.items(), key=lambda item: (-abs(item[1]), item[0]))[:6]
        output.append(
            {
                "candidate_id": f"M{index + 1}",
                "source_method": str(source["source_method"]),
                "source_age_months": int(source["source_age_months"]),
                "source_credit_bp": round(float(source["decision_contribution"]) * 10000, 3),
                "state_distance": round(float(source["state_distance"]), 5),
                "credit_aligned_delta": [
                    {"asset": aliases[asset], "delta": round(float(value), 6)}
                    for asset, value in largest
                ],
                "apply_turnover_from_current": round(_turnover(current, apply_weights), 6),
                "invert_turnover_from_current": round(_turnover(current, invert_weights), 6),
                "apply_weights": apply_weights,
                "invert_weights": invert_weights,
            }
        )
    return output


def _public_candidates(
    candidates: list[dict[str, Any]], masked: bool = False
) -> list[dict[str, Any]]:
    hidden = {"apply_weights", "invert_weights"}
    rows = [{key: value for key, value in row.items() if key not in hidden} for row in candidates]
    if masked:
        for row in rows:
            row["state_distance"] = None
            row["apply_turnover_from_current"] = None
            row["invert_turnover_from_current"] = None
    return rows


def _payload(
    protocol: dict[str, Any],
    target: dict[str, Any],
    current: dict[str, float],
    candidates: list[dict[str, Any]],
    examples: list[dict[str, Any]],
    aliases: dict[str, str],
    arm: str,
    draw: int,
) -> dict[str, Any]:
    visible_examples = [dict(row) for row in examples]
    if arm == "shuffled_transport":
        utilities = [row["settled_net_utility_bp"] for row in visible_examples]
        rng = random.Random(
            int(
                hashlib.sha256(
                    f"{target['decision_id']}|{draw}|shuffle".encode("utf-8")
                ).hexdigest()[:16],
                16,
            )
        )
        rng.shuffle(utilities)
        for row, utility in zip(visible_examples, utilities):
            row["settled_net_utility_bp"] = utility
    masked = arm == "state_masked"
    return {
        "time_index": f"T{((int(target['decision_date'][:4]) - 2022) * 12 + int(target['decision_date'][5:7])):02d}",
        "current_market_state": None if masked else _target_state(target, aliases),
        "current_holdings": None if masked else _top_weights(current, aliases),
        "candidate_memories": _public_candidates(candidates, masked=masked),
        "historical_transfer_examples": visible_examples,
        "decision_options": ["apply", "invert", "ignore"],
    }


def render_prompt(protocol: dict[str, Any], payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return str(protocol["_prompt"]).replace("{{PAYLOAD_JSON}}", serialized)


def parse_response(
    protocol: dict[str, Any], payload: dict[str, Any], response: str
) -> dict[str, Any]:
    try:
        value = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValueError("C5 response must be one bare JSON object") from exc
    required = {"candidate_id", "action", "confidence", "rationale"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("C5 response keys do not match the contract")
    action = str(value["action"])
    candidate_id = str(value["candidate_id"])
    valid_ids = {str(row["candidate_id"]) for row in payload["candidate_memories"]}
    if action not in protocol["response_contract"]["actions"]:
        raise ValueError("C5 action is invalid")
    if action == "ignore" and candidate_id != "NONE":
        raise ValueError("C5 ignore must name NONE")
    if action != "ignore" and candidate_id not in valid_ids:
        raise ValueError("C5 action names an unknown candidate")
    confidence = value["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("C5 confidence must be numeric")
    if not 0 <= float(confidence) <= 1:
        raise ValueError("C5 confidence must lie in [0,1]")
    rationale = value["rationale"]
    maximum = int(protocol["response_contract"]["maximum_rationale_characters"])
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("C5 rationale violates the length contract")
    if len(rationale) > maximum:
        if protocol["response_contract"].get("overlength_rationale") != "truncate_preserve_raw":
            raise ValueError("C5 rationale violates the length contract")
        value["rationale"] = rationale[:maximum]
        value["rationale_truncated_from_characters"] = len(rationale)
    value["confidence"] = float(confidence)
    return value


def _probe_choice(
    examples: list[dict[str, Any]], candidates: list[dict[str, Any]]
) -> dict[str, Any]:
    if len(examples) < 8:
        return {"candidate_id": "NONE", "action": "ignore"}
    x = np.asarray(
        [
            [
                float(row["source_credit_bp"]),
                float(row["state_distance"]),
                float(row["source_age_months"]),
                float(row["action_turnover"]),
            ]
            for row in examples
        ]
    )
    y = np.asarray([float(row["settled_net_utility_bp"]) for row in examples])
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale <= 1e-12] = 1.0
    z = (x - mean) / scale
    design = np.column_stack([np.ones(len(z)), z])
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    best = (0.0, "NONE", "ignore")
    for candidate in candidates:
        raw = np.asarray(
            [
                float(candidate["source_credit_bp"]),
                float(candidate["state_distance"]),
                float(candidate["source_age_months"]),
                float(candidate["apply_turnover_from_current"]),
            ]
        )
        prediction = float(np.r_[1.0, (raw - mean) / scale] @ coef)
        options = [(prediction, "apply"), (-prediction, "invert")]
        value, action = max(options)
        if value > best[0]:
            best = (value, str(candidate["candidate_id"]), action)
    return {"candidate_id": best[1], "action": best[2]}


def _state_distance(source: dict[str, Any], target: dict[str, Any]) -> float | None:
    """Return cosine distance between source and target 21-day return vectors."""
    source_values = {
        str(row["asset"]): float(row["return_21d"])
        for row in source.get("indicators", [])
        if row.get("return_21d") is not None
    }
    target_values = {
        str(row["asset"]): float(row["return_21d"])
        for row in target.get("indicators", [])
        if row.get("return_21d") is not None
    }
    assets = sorted(source_values.keys() & target_values.keys())
    if not assets:
        return None
    source_vector = np.array([source_values[asset] for asset in assets])
    target_vector = np.array([target_values[asset] for asset in assets])
    denominator = float(np.linalg.norm(source_vector) * np.linalg.norm(target_vector))
    if denominator <= 1e-12:
        return None
    cosine = float(np.dot(source_vector, target_vector) / denominator)
    return float(1.0 - np.clip(cosine, -1.0, 1.0))


def _evaluate(
    current: dict[str, float], action: dict[str, float], returns: dict[str, float], cost_rate: float
) -> dict[str, float]:
    turnover = _turnover(current, action)
    gross = float(
        math.fsum(
            float(action.get(asset, 0.0)) * float(returns.get(asset, 0.0))
            for asset in set(action) | set(returns)
        )
    )
    net = (1.0 - cost_rate * turnover) * (1.0 + gross) - 1.0
    return {"turnover": turnover, "gross_return": gross, "net_return": net}


def _drift(action: dict[str, float], returns: dict[str, float]) -> dict[str, float]:
    values = {
        asset: max(0.0, float(weight) * (1.0 + float(returns.get(asset, 0.0))))
        for asset, weight in action.items()
    }
    total = math.fsum(values.values())
    return {asset: value / total for asset, value in values.items()}


def _choice_weights(
    parsed: dict[str, Any], candidates: list[dict[str, Any]], base: dict[str, float]
) -> dict[str, float]:
    if parsed["action"] == "ignore":
        return base
    lookup = {str(row["candidate_id"]): row for row in candidates}
    candidate = lookup[str(parsed["candidate_id"])]
    return candidate[f"{parsed['action']}_weights"]


def _stationary_block_interval(
    values: list[float], repetitions: int, mean_block_months: float, seed: int
) -> list[float] | None:
    """Return a deterministic circular stationary-bootstrap mean interval."""
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    restart_probability = 1.0 / float(mean_block_months)
    rng = random.Random(seed)
    means = []
    for _ in range(repetitions):
        index = rng.randrange(len(array))
        sample = []
        for position in range(len(array)):
            if position and rng.random() < restart_probability:
                index = rng.randrange(len(array))
            elif position:
                index = (index + 1) % len(array)
            sample.append(float(array[index]))
        means.append(float(np.mean(sample)))
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
