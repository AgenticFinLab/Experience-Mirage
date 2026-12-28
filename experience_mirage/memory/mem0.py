"""Fact extraction and add-update-delete memory operations following Mem0."""

from __future__ import annotations

import json
from copy import deepcopy

from . import prompts
from .base import (
    CompletionClient,
    FeedbackMode,
    FinancialMemoryCase,
    MemoryDecision,
    MemoryState,
)
from .common import (
    DECISION_SCHEMA,
    parse_decision,
    parse_json_object,
    require_text,
    require_text_list,
)


class Mem0Memory:
    """Extract salient facts and apply explicit memory-edit operations."""

    method_id = "mem0"
    upstream_commit = "19cb89aff472325c707f64b2f34ae6afdbf7faf7"
    upstream_sources = ("mem0/memory/main.py", "mem0/configs/prompts.py")

    def form(
        self,
        case: FinancialMemoryCase,
        feedback_mode: FeedbackMode,
        client: CompletionClient,
    ) -> MemoryState:
        """Extract durable facts and add them to an initially empty memory store."""
        feedback = case.source.feedback_text(feedback_mode)
        prompt = prompts.mem0_form_prompt(case, feedback)
        response = client.complete(prompt, role="mem0_extract")
        payload = parse_json_object(response)
        facts = require_text_list(payload, "facts")
        operations = payload.get("operations")
        if not isinstance(operations, list) or len(operations) != len(facts):
            raise ValueError("Mem0 operations must align one-to-one with extracted facts")
        records = []
        for operation in operations:
            if not isinstance(operation, dict) or operation.get("event") != "ADD":
                raise ValueError("Mem0 empty-store smoke accepts only ADD operations")
            index = int(operation.get("fact_index", -1))
            if index < 0 or index >= len(facts):
                raise ValueError("Mem0 fact_index is out of range")
            records.append(
                {
                    "memory_id": f"{case.source.decision_id}:fact:{index}",
                    "fact": facts[index],
                    "operation": "ADD",
                    "feedback_mode": feedback_mode.value,
                }
            )
        state = MemoryState(method_id=self.method_id, records=records)
        fact_ids = tuple(record["memory_id"] for record in records)
        state.add_event("extract_facts", (case.source.decision_id,), fact_ids)
        state.add_event("compare_memory", fact_ids, (), existing_count=0)
        state.add_event("add_update_delete", fact_ids, fact_ids, operations=["ADD"] * len(fact_ids))
        return state

    def use(
        self,
        state: MemoryState,
        case: FinancialMemoryCase,
        client: CompletionClient,
    ) -> MemoryDecision:
        """Retrieve extracted facts and use them as fallible current context."""
        memory_ids = tuple(record["memory_id"] for record in state.records)
        state.add_event(
            "retrieve_facts",
            (),
            memory_ids,
            query=case.target.state_summary,
            retrieval="all_facts_minimal_store",
        )
        facts = "\n".join(f"- {record['fact']}" for record in state.records)
        prompt = prompts.mem0_use_prompt(DECISION_SCHEMA, case, facts)
        response = client.complete(prompt, role="mem0_use")
        return parse_decision(response, memory_ids)

    def maintain(
        self,
        state: MemoryState,
        case: FinancialMemoryCase,
        feedback_mode: FeedbackMode,
        client: CompletionClient,
        existing_candidates: tuple[dict, ...],
        *,
        max_records_per_source: int | None = None,
        format_retries: int = 0,
    ) -> MemoryState:
        """Atomically add, update, delete, or retain facts in a rolling store."""
        feedback = case.source.feedback_text(feedback_mode)
        if format_retries not in (0, 1):
            raise ValueError("Mem0 permits at most one format correction")
        rendered_existing = json.dumps(
            [
                {"memory_id": record["memory_id"], "fact": record["fact"]}
                for record in existing_candidates
            ],
            ensure_ascii=False,
        )
        limit = (
            f"Emit at most {max_records_per_source} ADD operations. "
            if max_records_per_source is not None
            else ""
        )
        prompt = prompts.mem0_maintain_prompt(case, feedback, limit, rendered_existing)
        response = client.complete(prompt, role="mem0_maintain")
        for attempt in range(format_retries + 1):
            try:
                return self._apply_maintenance(
                    state,
                    case,
                    feedback_mode,
                    existing_candidates,
                    response,
                    max_records_per_source,
                )
            except ValueError as error:
                if attempt == format_retries:
                    raise
                response = client.complete(
                    f"{prompt}\nPREVIOUS_RESPONSE:\n{response}\n"
                    f"Validation error: {error}. Return corrected JSON adhering "
                    "to the same source evidence and operation constraints.",
                    role="mem0_maintain_retry",
                    count_stage=False,
                    kind="retry",
                )
        raise AssertionError("unreachable Mem0 correction state")

    @staticmethod
    def _apply_maintenance(
        state: MemoryState,
        case: FinancialMemoryCase,
        feedback_mode: FeedbackMode,
        existing_candidates: tuple[dict, ...],
        response: str,
        max_records_per_source: int | None,
    ) -> MemoryState:
        """Validate the full operation batch before committing any edits."""
        payload = parse_json_object(response)
        facts = require_text_list(payload, "facts")
        operations = payload.get("operations")
        if not isinstance(operations, list) or not operations:
            raise ValueError("Mem0 rolling maintenance requires operations")

        working = deepcopy(state)
        candidates = {str(record["memory_id"]) for record in existing_candidates}
        changed_ids = []
        added_count = 0
        operation_names = []
        for operation_index, operation in enumerate(operations):
            if not isinstance(operation, dict):
                raise ValueError("Mem0 operation must be an object")
            event = require_text(operation, "event").upper()
            if event not in {"ADD", "UPDATE", "DELETE", "NONE"}:
                raise ValueError(f"unsupported Mem0 operation: {event}")
            operation_names.append(event)
            if event == "NONE":
                continue
            memory_id = str(operation.get("memory_id", "")).strip()
            if event == "ADD":
                fact_index = int(operation.get("fact_index", -1))
                if fact_index < 0 or fact_index >= len(facts):
                    raise ValueError("Mem0 ADD fact_index is out of range")
                memory_id = f"{case.source.decision_id}:fact:{fact_index}:{operation_index}"
                if any(str(record["memory_id"]) == memory_id for record in working.records):
                    raise ValueError(f"duplicate Mem0 fact id: {memory_id}")
                added_count += 1
                if max_records_per_source is not None and added_count > max_records_per_source:
                    raise ValueError(f"Mem0 allows at most {max_records_per_source} ADD operations")
                working.records.append(
                    {
                        "memory_id": memory_id,
                        "fact": facts[fact_index],
                        "operation": "ADD",
                        "feedback_mode": feedback_mode.value,
                        "source_decision_id": case.source.decision_id,
                    }
                )
                changed_ids.append(memory_id)
                continue
            if memory_id not in candidates:
                raise ValueError("Mem0 may update or delete only a supplied existing candidate")
            record = next(
                record for record in working.records if str(record["memory_id"]) == memory_id
            )
            if event == "UPDATE":
                fact_index = int(operation.get("fact_index", -1))
                if fact_index < 0 or fact_index >= len(facts):
                    raise ValueError("Mem0 UPDATE fact_index is out of range")
                record["fact"] = facts[fact_index]
                record["operation"] = "UPDATE"
                record["last_update_source_decision_id"] = case.source.decision_id
                changed_ids.append(memory_id)
            else:
                working.records.remove(record)
                changed_ids.append(memory_id)
        working.add_event(
            "extract_facts",
            (case.source.decision_id,),
            tuple(
                f"{case.source.decision_id}:candidate-fact:{index}" for index in range(len(facts))
            ),
        )
        working.add_event(
            "compare_memory",
            tuple(sorted(candidates)),
            (),
            existing_count=len(candidates),
        )
        working.add_event(
            "add_update_delete",
            tuple(sorted(candidates)),
            tuple(changed_ids),
            operations=operation_names,
        )
        return working
