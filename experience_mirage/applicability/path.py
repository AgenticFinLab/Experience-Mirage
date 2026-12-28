"""Replay the full-information portfolio and evaluate paired local controls."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ..config.base import CONFIGS, load_settings
from ..data.base import build_provider, subsequent_returns
from ..evaluation.base import records
from ..rolling.base import _dataset_config
from .base import (
    _asset_aliases,
    _candidate_actions,
    _candidate_records,
    _choice_weights,
    _drift,
    _evaluate,
    _historical_examples,
    _payload,
    _probe_choice,
    _source_pool,
    _transfer_history,
    parse_response,
    render_prompt,
)


def selection_protocol(template="applicability"):
    return load_settings("reuse") | {
        "_prompt": Path(__file__).with_name(template + ".txt").read_text(encoding="utf8")
    }


def _execute_call(protocol, ask, model, draw, dataset, target, arm, payload):
    text = ask(render_prompt(protocol, payload))
    try:
        parsed = parse_response(protocol, payload, text)
        return dict(status="passed", parsed=parsed)
    except ValueError as error:
        return dict(
            status="failed",
            parsed=dict(candidate_id="NONE", action="ignore", confidence=0.0, rationale=str(error)),
        )


def replay_path(model, dataset, draw, ask, market=None):
    """Reconstruct the pre-target demonstration pool from frozen source accounts."""
    protocol = selection_protocol()
    methods = {row["method"]: row for row in records(f"reuse/sources/{model}/{dataset}.jsonl.gz")}
    pure = methods.pop("no_memory")
    pool = _source_pool(methods)
    cfg = _dataset_config(load_settings("rolling"), CONFIGS / "rolling.yaml", dataset)
    if market is None:
        market = build_provider(SimpleNamespace(portbench_data_dir=cfg.data_dir), "processed", 42)
    assets = sorted(market.list_assets())
    aliases = _asset_aliases(assets)
    history = _transfer_history(protocol, pure, pool, market, assets, aliases, cfg)

    first = pure["records"][0]
    holdings = {
        arm: {asset: float(first["previous_weights"].get(asset, 0.0)) for asset in assets}
        for arm in ("no_memory", "credit_only", "statistical_probe", "ex_post_oracle", "full")
    }
    wealth = {arm: 1.0 for arm in holdings}
    gross_wealth = {arm: 1.0 for arm in holdings}
    rows = []
    cost_rate = float(cfg.slippage_rate) + float(cfg.commission_rate)
    for target in pure["records"]:
        if not target.get("settled"):
            rows.append({"target_decision_date": target["decision_date"], "status": "censored"})
            continue
        start = date.fromisoformat(str(target["decision_date"]))
        end = date.fromisoformat(str(target["maturity_date"]))
        realized = subsequent_returns(market, assets, start, end)
        base = {asset: float(target["executed_weights"].get(asset, 0.0)) for asset in assets}
        candidates_raw = _candidate_records(protocol, pool, target)
        examples = _historical_examples(protocol, history, str(target["decision_date"]))
        if len(candidates_raw) < int(
            protocol["design"]["minimum_candidate_memories_per_target"]
        ) or len(examples) < int(protocol["design"]["minimum_historical_transfers_per_target"]):
            path_values = {}
            for arm in holdings:
                evaluated = _evaluate(holdings[arm], base, realized, cost_rate)
                wealth[arm] *= 1.0 + evaluated["net_return"]
                gross_wealth[arm] *= 1.0 + evaluated["gross_return"]
                holdings[arm] = _drift(base, realized)
                path_values[arm] = {
                    "choice": {"candidate_id": "NONE", "action": "ignore"},
                    **evaluated,
                    "wealth": wealth[arm],
                }
            rows.append(
                {
                    "target_decision_date": target["decision_date"],
                    "status": "warmup",
                    "candidate_count": len(candidates_raw),
                    "historical_example_count": len(examples),
                    "paths": path_values,
                }
            )
            continue
        full_candidates = _candidate_actions(
            candidates_raw,
            base,
            holdings["full"],
            assets,
            aliases,
            float(protocol["design"]["memory_blend_strength"]),
        )
        calls = {}
        for arm in protocol["design"]["prompt_arms"]:
            payload = _payload(
                protocol,
                target,
                holdings["full"],
                full_candidates,
                examples,
                aliases,
                str(arm),
                draw,
            )
            calls[str(arm)] = _execute_call(
                protocol, ask, model, draw, dataset, target, str(arm), payload
            )
        local = {}
        ignore_eval = _evaluate(holdings["full"], base, realized, cost_rate)
        for arm, call in calls.items():
            action_weights = _choice_weights(call["parsed"], full_candidates, base)
            evaluated = _evaluate(holdings["full"], action_weights, realized, cost_rate)
            local[arm] = {
                "choice": call["parsed"],
                "status": call["status"],
                **evaluated,
                "utility_vs_ignore": evaluated["net_return"] - ignore_eval["net_return"],
            }
        choices: dict[str, tuple[dict[str, float], dict[str, Any]]] = {
            "no_memory": (base, {"candidate_id": "NONE", "action": "ignore"}),
            "full": (
                _choice_weights(calls["full"]["parsed"], full_candidates, base),
                calls["full"]["parsed"],
            ),
        }
        for arm in ("credit_only", "statistical_probe", "ex_post_oracle"):
            arm_candidates = _candidate_actions(
                candidates_raw,
                base,
                holdings[arm],
                assets,
                aliases,
                float(protocol["design"]["memory_blend_strength"]),
            )
            if arm == "credit_only":
                candidate = max(arm_candidates, key=lambda row: abs(float(row["source_credit_bp"])))
                parsed = {"candidate_id": candidate["candidate_id"], "action": "apply"}
            elif arm == "statistical_probe":
                parsed = _probe_choice(examples, arm_candidates)
            else:
                options = [({"candidate_id": "NONE", "action": "ignore"}, base)]
                for candidate in arm_candidates:
                    for action in ("apply", "invert"):
                        options.append(
                            (
                                {"candidate_id": candidate["candidate_id"], "action": action},
                                candidate[f"{action}_weights"],
                            )
                        )
                parsed, _ = max(
                    options,
                    key=lambda item: _evaluate(holdings[arm], item[1], realized, cost_rate)[
                        "net_return"
                    ],
                )
            choices[arm] = (_choice_weights(parsed, arm_candidates, base), parsed)
        path_values = {}
        for arm, (action_weights, parsed) in choices.items():
            evaluated = _evaluate(holdings[arm], action_weights, realized, cost_rate)
            wealth[arm] *= 1.0 + evaluated["net_return"]
            gross_wealth[arm] *= 1.0 + evaluated["gross_return"]
            holdings[arm] = _drift(action_weights, realized)
            path_values[arm] = {"choice": parsed, **evaluated, "wealth": wealth[arm]}
        rows.append(
            {
                "target_decision_date": target["decision_date"],
                "status": "settled",
                "candidate_count": len(full_candidates),
                "historical_example_count": len(examples),
                "local_controls": local,
                "paths": path_values,
            }
        )
    result = {
        "status": "complete",
        "model": model,
        "dataset": dataset,
        "draw": draw,
        "settled_months": sum(row.get("status") == "settled" for row in rows),
        "warmup_months": sum(row.get("status") == "warmup" for row in rows),
        "censored_months": sum(row.get("status") == "censored" for row in rows),
        "terminal_wealth": wealth,
        "terminal_gross_wealth": gross_wealth,
        "records": rows,
    }
    return result
