"""Construct frozen prompts and known-utility learning tasks."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random

from experience_mirage.llm.parsing import extract_json_object


def identity(value: object) -> str:
    """Hash canonical, finite JSON."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def rank(*parts: object) -> str:
    return identity(parts)


def parse_choice(text: str, identifiers: list[str]) -> dict:
    value = extract_json_object(text)
    if set(value) != {"candidate_id", "action", "confidence", "rationale"}:
        raise ValueError("Choice fields differ from the frozen JSON contract")
    action = value["action"]
    if action not in {"apply", "invert", "ignore"}:
        raise ValueError("Invalid action")
    if (action == "ignore" and value["candidate_id"] != "NONE") or (
        action != "ignore" and value["candidate_id"] not in identifiers
    ):
        raise ValueError("Invalid candidate membership")
    confidence = value["confidence"]
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (float, int))
        or not math.isfinite(confidence)
        or not 0 <= confidence <= 1
    ):
        raise ValueError("Invalid confidence")
    if not isinstance(value["rationale"], str) or not 0 < len(value["rationale"].strip()) <= 1000:
        raise ValueError("Invalid rationale length")
    return value


def parse_memory(text: str) -> dict:
    value = extract_json_object(text)
    if set(value) != {"reflection", "lesson"}:
        raise ValueError("Memory fields differ from the frozen JSON contract")
    if any(not isinstance(v, str) or not 0 < len(v.strip()) <= 1200 for v in value.values()):
        raise ValueError("Memory text is empty or exceeds 1200 characters per field")
    return value


def learning_families(seed: int = 2026100521) -> list[dict]:
    """Generate family-disjoint tasks with balanced hidden response signs."""
    result = []
    for index in range(48):
        family = f"family-{index:03d}"
        rng = random.Random(rank(seed, family))
        split = "fit" if index < 12 else "development" if index < 24 else "evaluation"
        rule = 1 if index % 2 else -1
        symbols = {x: "S" + rank(seed, family, x)[:6] for x in (-1, 1)}
        history = [
            dict(
                source_state=symbols[xs],
                target_state=symbols[xt],
                action=a,
                unit_response=rule * xs * xt * direction,
            )
            for xs in (-1, 1)
            for xt in (-1, 1)
            for a, direction in [("apply", 1), ("invert", -1)]
        ]
        rng.shuffle(history)
        while True:
            candidates = [
                dict(
                    candidate_id="C" + rank(seed, family, j)[:6],
                    source_state=symbols[rng.choice([-1, 1])],
                    exposure=round(rng.uniform(1, 3), 4),
                    cost=round(rng.uniform(0, 0.4), 4),
                    historical_contribution=round(rng.uniform(0.5, 2), 4),
                )
                for j in range(6)
            ]
            net = sorted((x["exposure"] - x["cost"] for x in candidates), reverse=True)
            if net[0] - net[1] >= 0.25:
                break
        targets = []
        for variant in range(3):
            rows = copy.deepcopy(candidates)
            xt = (-1, 1, rng.choice([-1, 1]))[variant]
            if variant == 2:
                for row in rows:
                    row["cost"] = round(row["exposure"] + rng.uniform(0.5, 1.5), 4)
            rng.shuffle(rows)
            payload = dict(
                candidate_memories=rows,
                historical_transfer_examples=history,
                current_state=symbols[xt],
                units="Historical unit_response is before cost per unit exposure. Current utility is exposure times response minus cost; ignore has zero utility. Apply and invert have the displayed same cost.",
            )
            truth = {"NONE:ignore": 0.0}
            for row in rows:
                xs = next(x for x in symbols if symbols[x] == row["source_state"])
                for action, sign in [("apply", 1), ("invert", -1)]:
                    truth[f"{row['candidate_id']}:{action}"] = (
                        row["exposure"] * rule * xs * xt * sign - row["cost"]
                    )
            best = max(truth, key=truth.get)
            targets.append(
                dict(
                    id=f"{family}-target-{rank(seed, family, variant)[:8]}",
                    family=family,
                    split=split,
                    payload=payload,
                    truth=truth,
                    best=best,
                )
            )
        assert {x["best"].split(":")[1] for x in targets} == {"apply", "invert", "ignore"}
        rng.shuffle(targets)
        result.extend(targets)
    return result


def learning_payload(target: dict, condition: str) -> dict:
    payload = copy.deepcopy(target["payload"])
    if condition == "shuffled":
        values = [r["unit_response"] for r in payload["historical_transfer_examples"]]
        random.Random(rank(2026100521, target["family"], "shuffle")).shuffle(values)
        for row, value in zip(payload["historical_transfer_examples"], values):
            row["unit_response"] = value
    elif condition == "state_masked":
        payload["current_state"] = None
    elif condition == "explicit_rule":
        payload["response_rule_table"] = copy.deepcopy(
            target["payload"]["historical_transfer_examples"]
        )
        payload["rule_instruction"] = (
            "The response_rule_table is the exact operational response mapping for this family. Look up the source state, current state, and action; multiply by current exposure and deduct current cost to select the largest utility."
        )
    elif condition != "full":
        raise ValueError(condition)
    return payload


def learner_values(payload: dict) -> dict[str, float]:
    """Estimate only from the supplied examples, including masked-state mixtures."""
    table = {
        (r["source_state"], r["target_state"], r["action"]): r["unit_response"]
        for r in payload["historical_transfer_examples"]
    }
    states = sorted({r["target_state"] for r in payload["historical_transfer_examples"]})
    visible = [payload["current_state"]] if payload["current_state"] is not None else states
    result = {"NONE:ignore": 0.0}
    for row in payload["candidate_memories"]:
        for action in ("apply", "invert"):
            response = sum(table[row["source_state"], st, action] for st in visible) / len(visible)
            result[f"{row['candidate_id']}:{action}"] = row["exposure"] * response - row["cost"]
    return result


def crossed_payload(
    payload: dict, mapping: list[dict], sample_id: str, evidence: int, layout: int
) -> tuple[dict, dict]:
    """Change evidence or presentation without including repeat in the prompt."""
    value = copy.deepcopy(payload)
    originals = {row["candidate_id"]: row["canonical_id"] for row in mapping}
    current = {}
    rows = value["candidate_memories"]
    for row in rows:
        canonical = originals[row["candidate_id"]]
        public = "C" + rank(2026100531, sample_id, layout, canonical, "identifier")[:10]
        row["candidate_id"] = public
        current[public] = canonical
    rows.sort(
        key=lambda row: rank(2026100531, sample_id, layout, current[row["candidate_id"]], "order")
    )
    if evidence:
        for row in value["historical_transfer_examples"]:
            row["settled_net_utility_bp"] = -row["settled_net_utility_bp"]
    return value, current
