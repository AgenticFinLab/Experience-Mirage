"""Generate independent tasks, disclose only past evidence, then score the decision."""

import json
from types import SimpleNamespace

import numpy as np

from ..applicability.base import parse_response
from ..applicability.cues import _render_prompt, cue_payload
from ..applicability.interface import decide_target
from ..applicability.path import selection_protocol
from ..config.base import CONFIGS, load_settings
from ..evaluation.base import records
from ..llm.prompts import parse_sparse_signals
from ..portfolio.base import solve_moments
from ..rolling.base import _dataset_config
from .base import (
    crossed_payload,
    learning_families,
    learning_payload,
    parse_choice,
    parse_memory,
)
from .prompts import choice_prompt, formation_prompt


def inputs(task, model, market=None):
    """Make the evaluation split explicit before enumerating any controls."""
    if task == "generated":
        return [s for s in learning_families() if s["split"] == "evaluation"]
    if task in ("feedback", "references"):
        rows = records("formation/inputs.jsonl.gz")
    elif task == "interfaces":
        rows = records("reuse/interfaces.jsonl.gz")
    else:
        rows = [s for s in records("controlled/evidence.jsonl.gz") if s["model"] == model]
    return [s for s in rows if market is None or s["dataset"] == market]


def selection(sample, task, condition, repeat, ask):
    """Translate opaque choices back to the underlying action before scoring."""
    if task == "generated":
        payload = learning_payload(sample, condition)
        lookup = {row["candidate_id"]: row["candidate_id"] for row in payload["candidate_memories"]}
    elif task == "cues":
        protocol = selection_protocol("cue")
        payload, layout = cue_payload(protocol, sample, repeat, condition)
        lookup = {r["candidate_id"]: r["canonical_id"] for r in layout}
    else:
        payload, lookup = crossed_payload(
            sample["payload"], sample["mapping"], sample["id"], int(condition[1]), int(condition[3])
        )
    # Never serialize the hidden rule or next-period payoffs into the model input.
    prompt = _render_prompt(protocol, payload) if task == "cues" else choice_prompt(payload)
    response = ask(prompt)
    try:
        parsed = (
            parse_response(protocol, payload, response)
            if task == "cues"
            else parse_choice(response, list(lookup))
        )
        candidate = lookup.get(parsed["candidate_id"], "NONE")
        action = parsed["action"]
    except (ValueError, KeyError, TypeError) as error:
        return dict(
            valid=False,
            error=str(error),
            candidate_id="NONE",
            action="ignore",
            utility=0.0,
            correct=False if task == "generated" else None,
        )
    if task == "generated":
        key = f"{candidate}:{action}"
        return dict(
            valid=True,
            candidate_id=candidate,
            action=action,
            correct=key == sample["best"],
            utility=sample["truth"][key],
        )
    utility = 0.0 if action == "ignore" else sample["utilities_bp"][candidate][action]
    return dict(valid=True, candidate_id=candidate, action=action, utility=utility)


def formation(sample, condition, ask):
    """Intervene on evaluation while holding the source, opening holdings and optimizer fixed."""
    message = ask(formation_prompt(sample, condition))
    try:
        lesson = parse_memory(message)
    except (ValueError, KeyError, TypeError) as error:
        return dict(
            valid=False,
            formation_status="failed",
            decision_status="blocked",
            error=str(error),
            weights=sample["base"],
        )

    # Use the same prompt slot and ordering used for the paper.
    prompt = sample["decision_prompt"].replace("{{EXPERIENCE}}", json.dumps(lesson, sort_keys=True))
    reply = ask(prompt)
    cfg = _dataset_config(load_settings("rolling"), CONFIGS / "rolling.yaml", sample["dataset"])
    try:
        scores, thesis, confidence, abstain = parse_sparse_signals(reply, sample["assets"], cfg)
    except (ValueError, KeyError, TypeError) as error:
        return dict(
            valid=False,
            formation_status="passed",
            decision_status="failed",
            error=str(error),
            weights=sample["base"],
        )
    weights = solve_moments(
        sample["assets"],
        np.array(sample["mean"]),
        np.array(sample["volatility"]),
        np.array(sample["covariance"]),
        scores,
        sample["classes"],
        cfg,
    ).weights
    return dict(
        valid=True,
        formation_status="passed",
        decision_status="passed",
        weights=weights,
        lesson=lesson,
        thesis=thesis,
        confidence=confidence,
        abstain=abstain,
    )


def conditions(task):
    if task == "interfaces":
        return ["menu", "weights"]
    if task == "cues":
        return load_settings("reuse")["cue_arms"]
    return load_settings("controlled")["conditions"][task]


def evaluate(sample, task, condition, repeat, ask):
    if task == "interfaces":
        cfg = SimpleNamespace(**sample["constraints"])
        return [
            decide_target(sample, condition, memory, repeat, selection_protocol(), cfg, ask)
            for memory in (False, True)
        ]
    if task in ("feedback", "references"):
        return [formation(sample, condition, ask)]
    return [selection(sample, task, condition, repeat, ask)]


def settlement(sample, results, provider):
    """Price a new fixed-state choice after prediction, using the same month's opening portfolio."""
    from datetime import date

    from ..applicability.base import _evaluate
    from ..data.base import subsequent_returns

    # Maturity is the next rebalance in the frozen market calendar.
    source = records(f"reuse/sources/hy3/{sample['dataset']}.jsonl.gz")[0]
    trade = next(row for row in source["records"] if row["decision_date"] == sample["date"])
    returns = subsequent_returns(
        provider,
        provider.list_assets(),
        date.fromisoformat(sample["date"]),
        date.fromisoformat(trade["maturity_date"]),
    )
    baseline = _evaluate(sample["current"], sample["base"], returns, sample["cost_rate"])[
        "net_return"
    ]
    for result in results:
        account = _evaluate(sample["current"], result["weights"], returns, sample["cost_rate"])
        result.update(account, utility=10000 * (account["net_return"] - baseline))
    if len(results) == 2:
        # Direct weights and menu choices each use their own no-memory policy.
        results[1]["memory_gain_bp"] = 10000 * (results[1]["net_return"] - results[0]["net_return"])
