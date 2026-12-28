"""Present retrieved records in the original serialized order."""

import json
from typing import Any

from .base import MemoryDecision, MemoryState


def render_memory_context(
    state: MemoryState,
    decision: MemoryDecision,
    feedback_mode: str,
    visible_records: tuple[dict[str, Any], ...] | None = None,
    include_operations: bool = True,
) -> str:
    """Render auditable method output without adding a new memory judgment."""
    records = state.records if visible_records is None else list(visible_records)
    operations = [event.to_dict() for event in state.events] if include_operations else []
    payload = {
        "method_id": state.method_id,
        "feedback_mode": feedback_mode,
        "records": records,
        "operations": operations,
        "use_time_recommendation": decision.recommendation,
        "use_time_rationale": decision.rationale,
        "used_memory_ids": list(decision.used_memory_ids),
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)
