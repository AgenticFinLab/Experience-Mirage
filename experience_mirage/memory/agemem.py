"""Agentic context and memory operation adaptation following AgeMem."""

from __future__ import annotations

from typing import Any

from . import prompts
from .base import (
    CompletionClient,
    FeedbackMode,
    FinancialMemoryCase,
    MemoryDecision,
    MemoryState,
)
from .common import (
    parse_decision,
    parse_json_object,
    require_text,
    require_text_list,
)


class AgeMemMemory:
    """Expose AgeMem's six operations through an observable CPU controller."""

    method_id = "agemem"
    upstream_commit = "98f563f907d67b2f2436e3ae7b7ceff32e482814"
    upstream_sources = (
        "AgeMem_code_agentscope/agent.py",
        "AgeMem_code_agentscope/memory.py",
    )

    @staticmethod
    def _optional_text_list(payload: dict[str, Any], key: str) -> list[str]:
        """Parse an optional list while rejecting malformed list members."""
        value = payload.get(key, [])
        if not isinstance(value, list):
            raise ValueError(f"field must be a list: {key}")
        items = [str(item).strip() for item in value]
        if any(not item for item in items):
            raise ValueError(f"field contains an empty item: {key}")
        return items

    @staticmethod
    def _resolve_memory_id(
        reported_id: str,
        memory_ids: tuple[str, ...],
    ) -> str:
        """Resolve exact IDs after bounded display-wrapper normalization."""
        normalized = reported_id
        if reported_id.startswith("[") and reported_id.endswith("]"):
            normalized = reported_id[1:-1].strip()
        if normalized in memory_ids:
            return normalized
        matches = [
            memory_id for memory_id in memory_ids if memory_id.rsplit(":", 1)[0] == normalized
        ]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f"AgeMem reported unknown memory id: {reported_id}")

    def form(
        self,
        case: FinancialMemoryCase,
        feedback_mode: FeedbackMode,
        client: CompletionClient,
    ) -> MemoryState:
        """Summarize, filter, and add one source experience to memory."""
        feedback = case.source.feedback_text(feedback_mode)
        prompt = prompts.agemem_form_prompt(case, feedback)
        response = client.complete(prompt, role="agemem_form")
        payload = parse_json_object(response)
        summary = require_text(payload, "context_summary")
        filtered = self._optional_text_list(payload, "filtered_details")
        memory_id = f"{case.source.decision_id}:agemem"
        summary_id = f"{case.source.decision_id}:context-summary"
        record = {
            "memory_id": memory_id,
            "content": require_text(payload, "memory_content"),
            "memory_type": require_text(payload, "memory_type"),
            "retrieval_keys": require_text_list(payload, "retrieval_keys"),
            "context_summary": summary,
            "filtered_details": filtered,
            "feedback_mode": feedback_mode.value,
            "stage": 0,
        }
        state = MemoryState(method_id=self.method_id, records=[record])
        state.add_event(
            "summary_context",
            (case.source.decision_id,),
            (summary_id,),
            span="all",
        )
        state.add_event(
            "filter_context",
            (summary_id,),
            (summary_id,),
            removed_count=len(filtered),
            filtered_details=filtered,
        )
        state.add_event(
            "add_memory",
            (summary_id,),
            (memory_id,),
            memory_type=record["memory_type"],
            stage=0,
        )
        return state

    def use(
        self,
        state: MemoryState,
        case: FinancialMemoryCase,
        client: CompletionClient,
    ) -> MemoryDecision:
        """Retrieve memory, decide, and apply an explicit maintenance operation."""
        if not state.records:
            raise ValueError("AgeMem has no eligible memory to retrieve")
        memory_ids = tuple(str(record["memory_id"]) for record in state.records)
        state.add_event(
            "retrieve_memory",
            (),
            memory_ids,
            query=case.target.state_summary,
            top_k=len(memory_ids),
            retrieval_keys={
                str(record["memory_id"]): record["retrieval_keys"] for record in state.records
            },
        )
        rendered = "\n".join(
            f"[{record['memory_id']}] {record['content']}" for record in state.records
        )
        prompt = prompts.agemem_use_prompt(case, rendered)
        response = client.complete(prompt, role="agemem_use")
        payload = parse_json_object(response)
        if len(memory_ids) == 1 and not payload.get("used_memory_id"):
            memory_id = memory_ids[0]
        else:
            memory_id = self._resolve_memory_id(
                require_text(payload, "used_memory_id"),
                memory_ids,
            )
        decision = parse_decision(response, (memory_id,))
        operation = require_text(payload, "memory_operation").lower()
        self.apply_operation(
            state,
            memory_id,
            operation,
            updated_content=str(payload.get("updated_content", "")).strip(),
            confirmation=payload.get("delete_confirmation") is True,
        )
        return decision

    def apply_operation(
        self,
        state: MemoryState,
        memory_id: str,
        operation: str,
        updated_content: str = "",
        confirmation: bool = False,
    ) -> bool:
        """Apply retain, update, or confirmed delete with an explicit trace."""
        record = next(
            (candidate for candidate in state.records if candidate["memory_id"] == memory_id),
            None,
        )
        if record is None:
            raise KeyError(f"unknown memory: {memory_id}")
        if operation == "retain":
            state.add_event("retain_memory", (memory_id,), (memory_id,))
            return True
        if operation == "update":
            if not updated_content:
                raise ValueError("AgeMem update requires updated_content")
            record["content"] = updated_content
            state.add_event(
                "update_memory",
                (memory_id,),
                (memory_id,),
                updated_content=updated_content,
            )
            return True
        if operation == "delete":
            if not confirmation:
                state.add_event(
                    "delete_memory",
                    (memory_id,),
                    (memory_id,),
                    confirmation=False,
                    success=False,
                )
                return False
            state.records.remove(record)
            state.add_event(
                "delete_memory",
                (memory_id,),
                (),
                confirmation=True,
                success=True,
            )
            return True
        raise ValueError(f"unsupported AgeMem memory operation: {operation}")
