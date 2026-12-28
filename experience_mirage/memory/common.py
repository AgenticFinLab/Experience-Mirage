"""Strict parsing and prompt helpers shared by memory reproductions."""

from __future__ import annotations

import json
import re
from typing import Any

from .base import FinancialMemoryCase, MemoryDecision

JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse one JSON object and reject malformed or non-object completions."""
    candidate = text.strip()
    if candidate.startswith("```"):
        match = JSON_OBJECT.search(candidate)
        if match is None:
            raise ValueError("completion contains no JSON object")
        candidate = match.group(0)
    payload = json.loads(candidate)
    if not isinstance(payload, dict):
        raise ValueError("completion must be a JSON object")
    return payload


def require_text(payload: dict[str, Any], key: str) -> str:
    """Require one non-empty string field from a parsed completion."""
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing non-empty string field: {key}")
    return value.strip()


def require_text_list(payload: dict[str, Any], key: str) -> list[str]:
    """Require one non-empty list of non-empty strings."""
    value = payload.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"missing non-empty list field: {key}")
    items = [str(item).strip() for item in value]
    if any(not item for item in items):
        raise ValueError(f"field contains an empty item: {key}")
    return items


def source_description(case: FinancialMemoryCase, feedback: str) -> str:
    """Render the mature source episode used during memory formation."""
    return (
        f"SOURCE_STATE: {case.source.state_summary}\n"
        f"SOURCE_ACTION: {case.source.action_summary}\n"
        f"SOURCE_FEEDBACK: {feedback}"
    )


def target_description(case: FinancialMemoryCase) -> str:
    """Render the target state without target outcome or attribution fields."""
    return (
        f"TARGET_STATE: {case.target.state_summary}\n"
        f"CURRENT_POLICY_ACTION: {case.target.action_summary}"
    )


def parse_decision(
    response: str,
    used_memory_ids: tuple[str, ...],
) -> MemoryDecision:
    """Parse the shared bounded downstream decision schema."""
    payload = parse_json_object(response)
    recommendation = require_text(payload, "recommendation").lower()
    if recommendation not in {"adopt", "adapt", "reject", "ignore"}:
        raise ValueError(f"unsupported recommendation: {recommendation}")
    return MemoryDecision(
        recommendation=recommendation,
        rationale=require_text(payload, "rationale"),
        used_memory_ids=used_memory_ids,
        raw_response=response,
        parsed=True,
    )


DECISION_SCHEMA = (
    'Return JSON only: {"recommendation":"adopt|adapt|reject|ignore","rationale":"brief reason"}.'
)
