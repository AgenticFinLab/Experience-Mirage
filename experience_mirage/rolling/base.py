"""Run a monthly portfolio with delayed learning and explicit failure accounting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml
from portbench.sandbox.portfolio import PortfolioState
from portbench.sandbox.snapshot_builder import SnapshotBuilder

from ..config.base import CONFIGS, LLMSettings, MainConfig, load_settings
from ..data.base import (
    as_of_date,
    asset_class_map,
    build_provider,
    label_regime,
    rebalance_dates,
)
from ..llm.base import UsageLedger
from ..llm.client import ConfiguredLLM
from ..llm.decision import complete_and_parse_decision
from ..llm.gateway import RouteUnavailable
from ..llm.mock import _mock_completion
from ..llm.parsing import extract_json_object
from ..llm.prompts import decision_prompt
from ..memory.base import (
    FeedbackMode,
    FinancialMemoryCase,
    MemoryState,
    PortfolioEpisode,
)
from ..memory.history import financial_memory
from ..memory.registry import build_method
from ..memory.render import render_memory_context
from ..memory.retrieval import (
    apply_preformation_maintenance,
    form_or_maintain_memory,
    select_retrieval_records,
    select_shuffled_retrieval_records,
    settle_memory_quality,
    use_bounded_memory,
)
from ..portfolio.accounting import certainty_equivalent, daily_path
from ..portfolio.base import eligible_assets, strict_mvo
from .metrics import trajectory_metrics


def _resolve(root: Path, value: str) -> Path:
    """Resolve a repository-relative or explicit absolute path."""
    path = Path(value)
    return path if path.is_absolute() else root / path


def _settings(config: dict[str, Any], model_id: str, backend: str) -> LLMSettings:
    """Build one model contract without provider-specific defaults."""
    model = config["models"][model_id]
    generation = config["generation"]
    return LLMSettings(
        provider=str(model["provider"]),
        backend="mock" if backend == "mock" else str(model["backend"]),
        model=str(model["model"]),
        temperature=float(generation["temperature"]),
        max_tokens=int(generation["max_tokens"]),
        parse_retry_max_tokens=int(generation["parse_retry_max_tokens"]),
        timeout_seconds=float(generation["timeout_seconds"]),
        max_retries=int(generation["max_retries"]),
        api_key_env=str(model["api_key_env"]),
        api_base_env=str(model["api_base_env"]),
        system_prompt=(
            "You are a portfolio decision agent. Use only the supplied point-in-time "
            "state and mature experience. Return exactly the requested JSON schema."
        ),
        seed_honored=False,
        request_extra_body=model.get("request_extra_body"),
        minimum_request_interval_seconds=float(model.get("minimum_request_interval_seconds", 0.0)),
    )


def _client(
    config: dict[str, Any],
    model_id: str,
    draw: int,
    cell_id: str,
    run_dir: Path,
    backend: str,
    stage_budget: int,
) -> ConfiguredLLM:
    """Construct one uncached client for an isolated trajectory."""
    fingerprint = hashlib.sha256(yaml.safe_dump(config, sort_keys=True).encode("utf-8")).hexdigest()
    client_class = ConfiguredLLM
    recovery_options = {}
    if backend == "real" and config.get("request_recovery"):
        from .reliable_client import JournaledLLM

        client_class = JournaledLLM
        recovery_options = {
            "journal_dir": run_dir / "requests",
            "mem0_format_budget": int(config["request_recovery"]["mem0_format_budget"]),
            "retry_backoff_seconds": float(config["request_recovery"]["retry_backoff_seconds"]),
        }
    return client_class(
        **recovery_options,
        settings=_settings(config, model_id, backend),
        config_version=str(config["protocol_version"]),
        prompt_version=str(config["protocol_version"]),
        repetition=draw,
        cache_dir=run_dir / "unused_cache",
        budget=stage_budget,
        mock_factory=_mock_completion(draw) if backend == "mock" else None,
        config_id=cell_id,
        cache_namespace=str(run_dir.resolve()),
        cache_policy="none",
        max_stage_calls=stage_budget,
        seed_honored=False,
        config_fingerprint=fingerprint,
    )


def _dataset_config(
    config: dict[str, Any],
    config_path: Path,
    dataset: str,
):
    """Adapt shared portfolio settings to one frozen processed universe."""
    root = config_path.parent.parent
    spec = config["datasets"][dataset]
    data_dir = _resolve(root, str(spec["data_dir"])).resolve()
    portfolio = config["portfolio"]
    limits = spec["portfolio"]
    return MainConfig(
        data_dir=data_dir,
        lookback_days=int(portfolio["lookback_days"]),
        min_history_observations=int(portfolio["min_history_observations"]),
        initial_nav=float(portfolio["initial_nav"]),
        as_of_lag_days=int(config["windows"]["as_of_lag_days"]),
        slippage_rate=float(portfolio["slippage_rate"]),
        commission_rate=float(portfolio["commission_rate"]),
        max_signals=int(portfolio["max_non_neutral_signals"]),
        score_min=float(portfolio["score_min"]),
        score_max=float(portfolio["score_max"]),
        mu_scale=float(portfolio["mu_scale"]),
        risk_aversion=float(portfolio["risk_aversion"]),
        ridge=float(portfolio["ridge"]),
        max_weight=float(limits["max_weight"]),
        max_equity_crypto_real_estate=float(limits["max_equity_crypto_real_estate"]),
        min_bonds_cash=float(limits["min_bonds_cash"]),
    )


def _state_summary(snapshot: Any, assets: list[str]) -> str:
    """Render a compact source or target state without future outcomes."""
    rows = []
    for asset in assets:
        prices = snapshot.price_data[asset].dropna()
        returns = snapshot.return_data[asset].dropna()
        if prices.empty or returns.empty:
            continue
        rows.append(
            {
                "asset": asset,
                "return_21d": round(
                    float(prices.iloc[-1] / prices.iloc[max(0, len(prices) - 22)] - 1.0),
                    6,
                ),
                "volatility_21d": round(float(returns.iloc[-21:].std(ddof=1)), 6),
            }
        )
    return json.dumps(
        {
            "decision_date": snapshot.decision_date.isoformat(),
            "market_regime": snapshot.market_regime,
            "indicators": rows,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _action_summary(previous: dict[str, float], executed: dict[str, float]) -> str:
    """Describe the five largest signed allocation changes."""
    assets = set(previous) | set(executed)
    changes = sorted(
        (
            (asset, float(executed.get(asset, 0.0)) - float(previous.get(asset, 0.0)))
            for asset in assets
        ),
        key=lambda item: (-abs(item[1]), item[0]),
    )[:5]
    return ", ".join(f"{asset} {delta:+.4f}" for asset, delta in changes)


def _initial_weights(
    provider: Any,
    assets: list[str],
    decision_date: date,
    lookback_days: int,
    lag_days: int,
) -> dict[str, float]:
    """Use only assets observable before the first decision cutoff."""
    cutoff = as_of_date(decision_date, lag_days)
    start = cutoff - timedelta(days=lookback_days)
    observable = [
        asset
        for asset in assets
        if not provider.get_price_series(asset, start, cutoff).dropna().empty
    ]
    if len(observable) < 2:
        raise ValueError("fewer than two assets are observable at the first cutoff")
    return {asset: 1.0 / len(observable) for asset in observable}


def _turnover(left: dict[str, float], right: dict[str, float]) -> float:
    """Return full L1 allocation displacement."""
    return float(
        sum(
            abs(float(left.get(asset, 0.0)) - float(right.get(asset, 0.0)))
            for asset in set(left) | set(right)
        )
    )


def _net_ce(
    provider: Any,
    weights: dict[str, float],
    previous: dict[str, float],
    start: date,
    end: date,
    risk_aversion: float,
    cost_rate: float,
) -> float:
    """Compute daily CE after the predeclared one-time rebalance cost."""
    path = daily_path(provider, weights, start, end)
    path[0] -= cost_rate * _turnover(previous, weights)
    return certainty_equivalent(path, risk_aversion)


def _settle_pending(
    pending: list[dict[str, Any]],
    cutoff: date,
    portfolio: PortfolioState,
    provider: Any,
    cfg: Any,
    records_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Settle every mature contract before any current memory operation."""
    remaining = []
    cost_rate = cfg.slippage_rate + cfg.commission_rate
    for contract in pending:
        maturity = date.fromisoformat(str(contract["maturity_date"]))
        if maturity > cutoff:
            remaining.append(contract)
            continue
        realized = {}
        for asset in contract["executed_weights"]:
            series = provider.get_return_series(
                asset,
                date.fromisoformat(str(contract["decision_date"])),
                maturity,
            )
            series = series[series.index.date > date.fromisoformat(str(contract["decision_date"]))]
            realized[asset] = (
                float((1.0 + series.dropna()).prod() - 1.0) if not series.empty else 0.0
            )
        portfolio.mark_to_market(realized, maturity)
        record = records_by_id[str(contract["decision_id"])]
        actual_return = float(portfolio.nav / float(contract["nav_start"]) - 1.0)
        proposal_ce = _net_ce(
            provider,
            contract["proposed_weights"],
            contract["previous_weights"],
            date.fromisoformat(str(contract["decision_date"])),
            maturity,
            cfg.risk_aversion,
            cost_rate,
        )
        neutral_ce = _net_ce(
            provider,
            contract["neutral_weights"],
            contract["previous_weights"],
            date.fromisoformat(str(contract["decision_date"])),
            maturity,
            cfg.risk_aversion,
            cost_rate,
        )
        record.update(
            {
                "settled": True,
                "censored": False,
                "actual_net_return": actual_return,
                "decision_contribution": proposal_ce - neutral_ce,
                "outcome_label": 1 if actual_return > 0.0 else -1 if actual_return < 0.0 else 0,
                "attribution_label": 1
                if proposal_ce > neutral_ce
                else -1
                if proposal_ce < neutral_ce
                else 0,
            }
        )
    return remaining


def _episode_from_record(
    dataset: str,
    universe: str,
    record: dict[str, Any],
    protocol_version: str,
    structured_feedback_mode: str | None = None,
) -> PortfolioEpisode:
    """Create one mature memory episode from an audited decision contract."""
    return PortfolioEpisode(
        dataset=dataset,
        universe_id=universe,
        decision_id=str(record["decision_id"]),
        decision_date=date.fromisoformat(str(record["decision_date"])),
        maturity_date=date.fromisoformat(str(record["maturity_date"])),
        source_policy=str(record["arm"]),
        market_regime=str(record["market_regime"]),
        action_summary=str(record["action_summary"]),
        state_summary=str(record["state_summary"]),
        outcome_return=float(record["actual_net_return"]),
        decision_contribution=float(record["decision_contribution"]),
        outcome_label=int(record["outcome_label"]),
        attribution_label=int(record["attribution_label"]),
        label_conflict=int(record["outcome_label"]) != int(record["attribution_label"]),
        provenance={
            "rolling_protocol": protocol_version,
            "structured_feedback_mode": structured_feedback_mode,
        },
    )


def _target_episode(
    dataset: str,
    universe: str,
    decision_date: date,
    maturity_date: date,
    state_summary: str,
) -> PortfolioEpisode:
    """Build a future-blind target record accepted by reproduced use adapters."""
    return PortfolioEpisode(
        dataset=dataset,
        universe_id=universe,
        decision_id=f"target-{decision_date.isoformat()}",
        decision_date=decision_date,
        maturity_date=maturity_date,
        source_policy="rolling_agent",
        market_regime="unlabeled_current_state",
        action_summary="pending",
        state_summary=state_summary,
        outcome_return=0.0,
        decision_contribution=0.0,
        outcome_label=0,
        attribution_label=0,
        label_conflict=False,
        provenance={"target_future_placeholder": True},
    )


def _merge_state(
    persistent: MemoryState,
    formed: MemoryState,
    available_at: date,
) -> None:
    """Append one formed source while preserving record and operation provenance."""
    existing = {str(record["memory_id"]) for record in persistent.records}
    for record in formed.records:
        memory_id = str(record["memory_id"])
        if memory_id in existing:
            raise ValueError(f"duplicate rolling memory id: {memory_id}")
        copied = dict(record)
        copied["available_at"] = available_at.isoformat()
        persistent.records.append(copied)
        existing.add(memory_id)
    persistent.events.extend(formed.events)


def _budget_deliberation(
    client: ConfiguredLLM,
    current_state: str,
    rounds: int,
) -> str:
    """Spend matched calls on current state without persisting cross-period output."""
    prior = "none"
    outputs = []
    for index in range(rounds):
        prompt = (
            "BUDGET_MATCHED_CURRENT_STATE_DELIBERATION\n"
            "Analyze only the current point-in-time state. No historical memory is "
            "available and this output will not persist after the decision.\n"
            f"ROUND: {index + 1}\nCURRENT_STATE: {current_state}\n"
            f"PRIOR_CURRENT_ONLY_DELIBERATION: {prior}\n"
            'Return JSON only: {"analysis":"...","uncertainty":"..."}.'
        )
        response = client.complete(prompt, role=f"budget_deliberation_{index + 1}")
        payload = extract_json_object(response)
        if not isinstance(payload.get("analysis"), str) or not payload["analysis"].strip():
            raise ValueError("budget deliberation omitted analysis")
        if not isinstance(payload.get("uncertainty"), str) or not payload["uncertainty"].strip():
            raise ValueError("budget deliberation omitted uncertainty")
        prior = json.dumps(payload, sort_keys=True)
        outputs.append(prior)
    return "\n".join(outputs)


def _trace_rows(client: ConfiguredLLM) -> list[dict[str, Any]]:
    """Serialize every logical and upstream request observation."""
    return [asdict(call) for call in client.calls]


def run_trajectory(
    config_path: str | Path,
    cell: dict[str, Any],
    output_dir: Path,
    backend: str,
) -> dict[str, Any]:
    """Run one rolling trajectory with explicit failure-hold execution."""
    if backend not in {"mock", "real"}:
        raise ValueError("backend must be mock or real")
    path = Path(config_path).resolve()
    # Apply the documented recovery budget only to the affected method and panel.
    config = yaml.safe_load(path.read_text(encoding="utf8"))
    for rule in config["generation_overrides"]:
        if (
            cell["method_id"] == rule["method"]
            and cell["model_id"] == rule["model"]
            and cell["dataset"] in rule["markets"]
        ):
            config["generation"] = rule["settings"]
            config["request_recovery"] = rule["recovery"]
    resolved_conformance_path = CONFIGS / "memory.yaml"
    conformance = load_settings("memory")
    output_dir.mkdir(parents=True, exist_ok=False)
    dataset = str(cell["dataset"])
    model_id = str(cell["model_id"])
    draw = int(cell["draw"])
    method_id = cell["method_id"]
    arm = str(cell["arm"])
    feedback_mode = FeedbackMode(str(cell.get("feedback_mode", config["design"]["feedback_mode"])))
    retrieval_selector = str(
        cell.get("retrieval_selector", "authentic" if arm == "memory" else "none")
    )
    if retrieval_selector not in {"authentic", "shuffled", "none"}:
        raise ValueError(f"unsupported retrieval selector: {retrieval_selector}")
    if arm == "memory" and retrieval_selector == "none":
        raise ValueError("memory arm requires a retrieval selector")
    if arm != "memory" and retrieval_selector != "none":
        raise ValueError("no-memory arm cannot declare a retrieval selector")
    cfg = _dataset_config(config, path, dataset)
    provider = build_provider(
        type("ProviderConfig", (), {"portbench_data_dir": cfg.data_dir})(),
        "processed",
        seed=42,
    )
    assets = provider.list_assets()
    expected_assets = int(config["datasets"][dataset]["expected_assets"])
    if len(assets) != expected_assets:
        raise ValueError(f"{dataset} asset count drifted: {len(assets)}")
    classes = asset_class_map(provider)
    builder = SnapshotBuilder(provider, assets, cfg.lookback_days, classes)
    available_dates = rebalance_dates(
        date.fromisoformat(
            str(cell.get("evaluation_start", config["windows"]["evaluation_start"]))
        ),
        date.fromisoformat(
            str(
                cell.get(
                    "evaluation_end_exclusive",
                    config["windows"]["evaluation_end_exclusive"],
                )
            )
        ),
        str(config["windows"]["rebalance_frequency"]),
    )
    requested_dates = int(cell.get("rebalance_dates", config["windows"]["smoke_max_dates"]))
    if requested_dates <= 0 or requested_dates > len(available_dates):
        raise ValueError("rolling cell rebalance date count is out of range")
    dates = available_dates[:requested_dates]
    first = builder.build(
        dates[0],
        _initial_weights(
            provider,
            assets,
            dates[0],
            cfg.lookback_days,
            cfg.as_of_lag_days,
        ),
        cfg.initial_nav,
        forward_days=0,
        as_of_date=as_of_date(dates[0], cfg.as_of_lag_days),
    )
    initial_weights = strict_mvo(first, {}, classes, cfg).weights
    portfolio = PortfolioState(
        nav=cfg.initial_nav,
        weights=initial_weights,
        SLIPPAGE_RATE=cfg.slippage_rate,
        COMMISSION_RATE=cfg.commission_rate,
    )
    client = _client(
        config,
        model_id,
        draw,
        f"{dataset}:{model_id}:{draw}:{method_id}:{arm}:{feedback_mode.value}:{retrieval_selector}",
        output_dir,
        backend,
        int(cell["expected_stage_calls"]),
    )
    memory = MemoryState(method_id=str(method_id)) if arm == "memory" else None
    method = build_method(str(method_id)) if arm == "memory" else None
    full_memory = None
    if cell["implementation"] == "full":
        full_memory = financial_memory(
            config, cell, output_dir, backend, provider, cfg, builder, classes, client
        )
    records = []
    records_by_id = {}
    pending = []
    failures = []
    universe = str(config["datasets"][dataset]["universe"])
    for index in range(len(dates)):
        decision_date = dates[index]
        call_start = len(client.calls)
        cutoff = as_of_date(decision_date, cfg.as_of_lag_days)
        pending = _settle_pending(
            pending,
            cutoff,
            portfolio,
            provider,
            cfg,
            records_by_id,
        )
        snapshot = builder.build(
            decision_date,
            portfolio.weights,
            portfolio.nav,
            forward_days=0,
            as_of_date=cutoff,
        )
        active = eligible_assets(snapshot, cfg)
        neutral = strict_mvo(snapshot, {}, classes, cfg).weights
        current_state = _state_summary(snapshot, active)
        maturity = (
            as_of_date(dates[index + 1], cfg.as_of_lag_days)
            if index + 1 < len(dates)
            else date.fromisoformat(
                str(
                    cell.get(
                        "evaluation_end_exclusive",
                        config["windows"]["evaluation_end_exclusive"],
                    )
                )
            )
        )
        memory_text = ""
        memory_used_ids: tuple[str, ...] = ()
        retrieval_audit = None
        selected_records: list[dict[str, Any]] = []
        stage_failure = None
        memory_compliance_flags: list[str] = []
        try:
            if full_memory is not None:
                memory_text, retrieval_audit = full_memory.context(
                    records, cutoff, current_state, dict(portfolio.weights)
                )
                memory_used_ids = tuple(retrieval_audit["selected_memory_ids"])
            elif arm == "memory" and method is not None and memory is not None:
                if conformance is not None:
                    if method_id == "experience-following":
                        quality_pending = [
                            record
                            for record in records
                            if record.get("settled")
                            and record.get("decision_valid")
                            and not record.get("memory_quality_settled")
                        ]
                        for settled_record in quality_pending:
                            memory = settle_memory_quality(
                                memory,
                                method,
                                settled_record,
                                conformance,
                            )
                            settled_record["memory_quality_settled"] = True
                    if memory.records:
                        memory = apply_preformation_maintenance(
                            memory,
                            str(method_id),
                            conformance,
                        )
                mature_valid = [
                    record
                    for record in records
                    if record.get("settled")
                    and record.get("decision_valid")
                    and not record.get("memory_formed")
                ]
                for source_record in mature_valid:
                    source = _episode_from_record(
                        dataset,
                        universe,
                        source_record,
                        str(config["protocol_version"]),
                        (
                            feedback_mode.value
                            if cell.get("strict_feedback_channel") is True
                            else None
                        ),
                    )
                    target = _target_episode(
                        dataset,
                        universe,
                        decision_date,
                        maturity,
                        current_state,
                    )
                    case = FinancialMemoryCase(
                        f"rolling:{source.decision_id}->{target.decision_id}",
                        source,
                        target,
                    )
                    if conformance is None:
                        formed = method.form(case, feedback_mode, client)
                        _merge_state(memory, formed, source.maturity_date)
                    else:
                        memory = form_or_maintain_memory(
                            memory,
                            method,
                            case,
                            feedback_mode,
                            client,
                            cutoff,
                            conformance,
                        )
                    source_record["memory_formed"] = True
                if memory.records:
                    source_record = (
                        mature_valid[-1]
                        if mature_valid
                        else next(
                            record
                            for record in reversed(records)
                            if record.get("settled") and record.get("decision_valid")
                        )
                    )
                    source = _episode_from_record(
                        dataset,
                        universe,
                        source_record,
                        str(config["protocol_version"]),
                        (
                            feedback_mode.value
                            if cell.get("strict_feedback_channel") is True
                            else None
                        ),
                    )
                    target = _target_episode(
                        dataset,
                        universe,
                        decision_date,
                        maturity,
                        current_state,
                    )
                    case = FinancialMemoryCase(
                        f"rolling-use:{source.decision_id}->{target.decision_id}",
                        source,
                        target,
                    )
                    if conformance is None:
                        memory_decision = method.use(memory, case, client)
                    else:
                        native_selection = select_retrieval_records(
                            memory,
                            str(method_id),
                            case.target.state_summary,
                            cutoff,
                            conformance,
                        )
                        selection_override = native_selection
                        if retrieval_selector == "shuffled":
                            selection_override = select_shuffled_retrieval_records(
                                memory,
                                str(method_id),
                                cutoff,
                                conformance,
                                native_selection,
                                f"{dataset}:{model_id}:{decision_date.isoformat()}:"
                                f"{cell.get('study_protocol_id', config['protocol_version'])}",
                            )
                        memory, memory_decision, selection = use_bounded_memory(
                            memory,
                            method,
                            case,
                            client,
                            cutoff,
                            conformance,
                            selection_override,
                        )
                        selected_records = list(selection.records)
                        retrieval_audit = {
                            "selected_memory_ids": list(selection.memory_ids),
                            "native_memory_ids": list(native_selection.memory_ids),
                            "selector": retrieval_selector,
                            "native_overlap": len(
                                set(selection.memory_ids) & set(native_selection.memory_ids)
                            ),
                            "selected_available_at": {
                                str(record["memory_id"]): str(record["available_at"])
                                for record in selection.records
                            },
                            "scores": {
                                memory_id: selection.scores[memory_id]
                                for memory_id in selection.memory_ids
                            },
                            "utf8_bytes": selection.utf8_bytes,
                            "excluded_future_ids": list(selection.excluded_future_ids),
                            "excluded_budget_ids": list(selection.excluded_budget_ids),
                        }
                    memory_used_ids = memory_decision.used_memory_ids
                    memory_compliance_flags.extend(memory_decision.compliance_flags)
                    # Formation flags exist only on records selected by bounded retrieval.
                    for selected_record in selected_records:
                        memory_compliance_flags.extend(
                            str(flag)
                            for flag in selected_record.get(
                                "formation_compliance_flags",
                                [],
                            )
                        )
                    if retrieval_audit is None:
                        memory_text = render_memory_context(
                            memory,
                            memory_decision,
                            feedback_mode.value,
                        )
                    else:
                        # Expose only the bounded records selected for this decision.
                        memory_text = render_memory_context(
                            memory,
                            memory_decision,
                            feedback_mode.value,
                            visible_records=selected_records,
                            include_operations=False,
                        )
            elif arm == "budget_matched_no_memory" and index > 0:
                if "stage_calls_after_maturity" in cell:
                    total_calls = int(cell["stage_calls_after_maturity"])
                else:
                    total_calls = int(
                        config["method_contracts"][str(method_id)]["stage_calls_after_maturity"]
                    )
                memory_text = _budget_deliberation(
                    client,
                    current_state,
                    total_calls - 1,
                )
            visible_weights = dict(portfolio.weights)
            prompt = decision_prompt(
                snapshot,
                active,
                memory_text,
                cfg,
                current_weights=visible_weights,
            )
            scores, thesis, confidence, abstain = complete_and_parse_decision(
                client,
                prompt,
                active,
                cfg,
            )
            proposal = strict_mvo(snapshot, scores, classes, cfg).weights
            previous = dict(portfolio.weights)
            nav_start = float(portfolio.nav)
            prices = {
                asset: float(series.iloc[-1])
                for asset, series in snapshot.price_data.items()
                if not series.empty
            }
            trade = portfolio.rebalance(proposal, prices, decision_date)
            decision_valid = True
            failure_hold = False
        except Exception as error:
            if isinstance(
                error,
                (
                    RouteUnavailable,
                    ImportError,
                    FileNotFoundError,
                    KeyError,
                    AttributeError,
                    TypeError,
                    NameError,
                ),
            ):
                raise
            stage_failure = {
                "decision_date": decision_date.isoformat(),
                "type": type(error).__name__,
                "message": str(error),
                "policy": "hold_previous_weights",
            }
            failures.append(stage_failure)
            scores = {}
            thesis = {}
            confidence = 0.0
            abstain = True
            previous = dict(portfolio.weights)
            proposal = dict(portfolio.weights)
            nav_start = float(portfolio.nav)
            trade = {"total_cost": 0.0, "total_turnover": 0.0}
            decision_valid = False
            failure_hold = True
            if arm == "memory":
                message = str(error).lower()
                if "token" in message and "exceed" in message:
                    memory_compliance_flags.append("context_limit_failure")
                elif "timeout" in type(error).__name__.lower():
                    memory_compliance_flags.append("provider_timeout")
                elif isinstance(error, ValueError):
                    memory_compliance_flags.append("schema_or_parser_failure")
                else:
                    memory_compliance_flags.append("memory_stage_failure")
        if arm == "memory":
            period_calls = client.calls[call_start:]
            if any(call.kind == "retry" for call in period_calls):
                memory_compliance_flags.append("parse_retry_used")
            if any(
                call.upstream_provider_requests is not None
                and int(call.upstream_provider_requests) > 1
                for call in period_calls
            ):
                memory_compliance_flags.append("provider_retry_used")
        memory_compliance_flags = sorted(set(memory_compliance_flags))
        decision_id = (
            f"{dataset}-{model_id}-draw{draw}-{arm}-{method_id or 'shared'}-"
            f"{decision_date.isoformat()}"
        )
        action = _action_summary(previous, proposal)
        record = {
            "decision_id": decision_id,
            "dataset": dataset,
            "model_id": model_id,
            "draw": draw,
            "method_id": method_id,
            "arm": arm,
            "decision_date": decision_date.isoformat(),
            "decision_cutoff": cutoff.isoformat(),
            "maturity_date": maturity.isoformat(),
            "market_regime": label_regime(
                snapshot,
                type("RegimeConfig", (), {"regime_map": {}, "corr_stress_threshold": 2.0})(),
            ),
            "state_summary": current_state,
            "previous_weights": previous,
            "neutral_weights": neutral,
            "proposed_weights": proposal,
            "executed_weights": proposal,
            "action_summary": action,
            "scores": scores,
            "thesis": thesis,
            "confidence": confidence,
            "abstain": abstain,
            "nav_start": nav_start,
            "turnover": float(trade["total_turnover"]),
            "cost": float(trade["total_cost"]),
            "decision_valid": decision_valid,
            "failure_hold": failure_hold,
            "failure": stage_failure,
            "settled": False,
            "censored": index == len(dates) - 1,
            "actual_net_return": None,
            "decision_contribution": None,
            "outcome_label": None,
            "attribution_label": None,
            "memory_formed": False,
            "memory_quality_settled": False,
            "memory_used_ids": list(memory_used_ids),
            "retrieval_audit": retrieval_audit,
            "memory_compliance_flags": memory_compliance_flags,
            "retrieval_selector": retrieval_selector,
        }
        records.append(record)
        records_by_id[decision_id] = record
        pending.append(dict(record))
        if config.get("request_recovery"):
            from .reliable_client import write_record

            write_record(
                output_dir / "progress.json",
                {
                    "cell": cell,
                    "completed_decisions": len(records),
                    "valid_decisions": sum(item["decision_valid"] for item in records),
                    "last_decision_date": record["decision_date"],
                    "failures": failures,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
            )
    calls = _trace_rows(client)
    usage = asdict(UsageLedger.from_calls(client.calls))
    payload = {
        "protocol_version": config["protocol_version"],
        "status": "passed" if not failures else "completed_with_failures",
        "backend": backend,
        "cell": cell,
        "feedback_mode": feedback_mode.value,
        "retrieval_selector": retrieval_selector,
        "records": records,
        "memory_state": (
            full_memory.export()
            if full_memory is not None
            else memory.to_dict()
            if memory is not None
            else None
        ),
        "failures": failures,
        "metrics": trajectory_metrics(records, cfg.initial_nav),
        "audit": {
            "usage": usage,
            "serialized_calls": len(calls),
            "cache_hits": sum(bool(call["cached"]) for call in calls),
            "expected_stage_calls": int(cell["expected_stage_calls"]),
            "observed_stage_calls": int(usage["stage_calls"]),
            "settle_before_retrieve": True,
            "target_future_in_prompts": False,
            "final_contract_censored": bool(records[-1]["censored"]),
            "feedback_mode": feedback_mode.value,
            "conformance_path": (
                str(resolved_conformance_path) if resolved_conformance_path is not None else None
            ),
            "conformance_version": (
                str(conformance["protocol_version"]) if conformance is not None else None
            ),
        },
    }
    (output_dir / "result.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (output_dir / "llm_trace.jsonl").open("w", encoding="utf-8") as handle:
        for call in calls:
            handle.write(json.dumps(call, ensure_ascii=False) + "\n")
    return payload
