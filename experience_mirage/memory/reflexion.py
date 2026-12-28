"""Outcome-conditioned verbal reflection following the Reflexion lifecycle."""

from __future__ import annotations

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
)


class ReflexionMemory:
    """Form a verbal reflection after feedback and inject it into the next trial."""

    method_id = "reflexion"
    upstream_commit = "218cf0ef1df84b05ce379dd4a8e47f17766733a0"
    upstream_sources = (
        "hotpotqa_runs/agents.py",
        "alfworld_runs/generate_reflections.py",
        "alfworld_runs/env_history.py",
    )

    def form(
        self,
        case: FinancialMemoryCase,
        feedback_mode: FeedbackMode,
        client: CompletionClient,
    ) -> MemoryState:
        """Generate the feedback-conditioned reflection stored for the next trial."""
        feedback = case.source.feedback_text(feedback_mode)
        prompt = prompts.reflexion_form_prompt(case, feedback)
        response = client.complete(prompt, role="reflexion_form")
        payload = parse_json_object(response)
        memory_id = f"{case.source.decision_id}:reflection"
        record = {
            "memory_id": memory_id,
            "reflection": require_text(payload, "reflection"),
            "lesson": require_text(payload, "lesson"),
            "feedback_mode": feedback_mode.value,
            "source_decision_id": case.source.decision_id,
        }
        state = MemoryState(method_id=self.method_id, records=[record])
        state.add_event(
            "form_reflection",
            (case.source.decision_id,),
            (memory_id,),
            feedback_mode=feedback_mode.value,
        )
        return state

    def use(
        self,
        state: MemoryState,
        case: FinancialMemoryCase,
        client: CompletionClient,
    ) -> MemoryDecision:
        """Retrieve recent reflections and inject them into the target decision."""
        records = state.records[-3:]
        memory_ids = tuple(record["memory_id"] for record in records)
        state.add_event("retrieve_reflection", (), memory_ids, limit=3)
        reflections = "\n".join(
            f"- {record['reflection']} Strategy: {record['lesson']}" for record in records
        )
        prompt = prompts.reflexion_use_prompt(DECISION_SCHEMA, case, reflections)
        response = client.complete(prompt, role="reflexion_use")
        state.add_event(
            "inject_reflection",
            memory_ids,
            (case.target.decision_id,),
            target_decision_id=case.target.decision_id,
        )
        return parse_decision(response, memory_ids)
