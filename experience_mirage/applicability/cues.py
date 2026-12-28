"""Apply the six cue interventions to the same selected portfolio decisions."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _hash_int(*parts: object) -> int:
    encoded = "|".join(str(part) for part in parts).encode("utf-8")
    return int(hashlib.sha256(encoded).hexdigest()[:16], 16)


def _opaque_layout(
    protocol: dict[str, Any],
    snapshot: dict[str, Any],
    provider_id: str,
    dataset: str,
    target_date: str,
    draw: int,
    rerender: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    salt = "independent" if rerender else "reference"
    seed = int(protocol["design"]["cue_randomization_seed"])
    candidates = list(snapshot["candidates"])
    candidates.sort(
        key=lambda row: (
            _hash_int(
                seed, provider_id, dataset, target_date, draw, salt, row["canonical_id"], "order"
            ),
            row["canonical_id"],
        )
    )
    public = []
    mapping = []
    used: set[str] = set()
    for position, candidate in enumerate(candidates, start=1):
        digest = (
            hashlib.sha256(
                f"{seed}|{provider_id}|{dataset}|{target_date}|{draw}|{salt}|{candidate['canonical_id']}|id".encode(
                    "utf-8"
                )
            )
            .hexdigest()
            .upper()
        )
        width = 6
        opaque = f"C{digest[:width]}"
        while opaque in used:
            width += 1
            opaque = f"C{digest[:width]}"
        used.add(opaque)
        row = {
            key: copy.deepcopy(value)
            for key, value in candidate.items()
            if key
            not in {
                "candidate_id",
                "canonical_id",
                "c5_similarity_rank",
                "apply_weights",
                "invert_weights",
            }
        }
        row["candidate_id"] = opaque
        public.append(row)
        mapping.append(
            {
                "candidate_id": opaque,
                "canonical_id": candidate["canonical_id"],
                "display_position": position,
                "c5_similarity_rank": candidate["c5_similarity_rank"],
                "true_state_distance": candidate["state_distance"],
            }
        )
    return public, mapping


def _payload_and_mapping(
    protocol: dict[str, Any],
    snapshot: dict[str, Any],
    provider_id: str,
    dataset: str,
    target_date: str,
    draw: int,
    arm: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if arm not in protocol["cue_arms"]:
        raise ValueError(f"Unknown retrieval-cue arm: {arm}")
    candidates, mapping = _opaque_layout(
        protocol,
        snapshot,
        provider_id,
        dataset,
        target_date,
        draw,
        arm == "independent_rerender",
    )
    examples = copy.deepcopy(snapshot["examples"])
    current_holdings = snapshot["current_holdings"]
    if arm == "distance_swap":
        nearest = next(row for row in mapping if row["c5_similarity_rank"] == 1)
        farthest = max(mapping, key=lambda row: row["c5_similarity_rank"])
        lookup = {row["candidate_id"]: row for row in candidates}
        (
            lookup[nearest["candidate_id"]]["state_distance"],
            lookup[farthest["candidate_id"]]["state_distance"],
        ) = (
            lookup[farthest["candidate_id"]]["state_distance"],
            lookup[nearest["candidate_id"]]["state_distance"],
        )
    elif arm == "credit_masked":
        for row in candidates:
            row["source_credit_bp"] = None
    elif arm == "portfolio_cost_masked":
        current_holdings = None
        for row in candidates:
            row["apply_turnover_from_current"] = None
            row["invert_turnover_from_current"] = None
    elif arm == "transport_sign_flip":
        for row in examples:
            utility = -float(row["settled_net_utility_bp"])
            row["settled_net_utility_bp"] = 0.0 if utility == 0 else utility

    payload = {
        "time_index": f"T{((int(target_date[:4]) - 2022) * 12 + int(target_date[5:7])):02d}",
        "current_market_state": snapshot["current_market_state"],
        "current_holdings": current_holdings,
        "candidate_memories": candidates,
        "historical_transfer_examples": examples,
        "decision_options": ["apply", "invert", "ignore"],
    }
    return payload, mapping


def _render_prompt(protocol: dict[str, Any], payload: dict[str, Any]) -> str:
    return str(protocol["_prompt"]).replace("{{PAYLOAD_JSON}}", _canonical_json(payload))


def cue_payload(protocol, sample, draw, arm):
    # Recover the candidate identity before assigning opaque display labels for this draw.
    snapshot = sample["payload"].copy()
    mapping = {m["candidate_id"]: m for m in sample["mapping"]}
    snapshot["candidates"] = [
        entry
        | {
            key: mapping[entry["candidate_id"]][key]
            for key in ("canonical_id", "c5_similarity_rank")
        }
        for entry in snapshot["candidate_memories"]
    ]
    snapshot["examples"] = snapshot["historical_transfer_examples"]
    return _payload_and_mapping(
        protocol, snapshot, sample["model"], sample["dataset"], sample["date"], draw, arm
    )
