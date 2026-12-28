"""Experience extraction and agentic use-time retrieval following MemHarness."""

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
    parse_json_object,
    require_text,
)


def _preconditions_text(payload: dict) -> tuple[str, bool]:
    """Normalize preconditions and report whether the schema needed repair."""
    value = payload.get("preconditions")
    if isinstance(value, list):
        items = [str(item).strip() for item in value]
        if items and all(items):
            return "; ".join(items), True
    return require_text(payload, "preconditions"), False


class MemHarnessMemory:
    """Extract a local principle, query it at use time, and reconstruct guidance."""

    method_id = "memharness"
    upstream_commit = "31329e8e084c7fdf20556874950f6c2100b8b28e"
    upstream_sources = (
        "agent_system/memory/experience_summarizer.py",
        "agent_system/memory/memory_manager.py",
        "agent_system/memory/types.py",
    )

    def form(
        self,
        case: FinancialMemoryCase,
        feedback_mode: FeedbackMode,
        client: CompletionClient,
    ) -> MemoryState:
        """Extract one local state-action principle from the completed trajectory."""
        feedback = case.source.feedback_text(feedback_mode)
        prompt = prompts.memharness_form_prompt(case, feedback)
        response = client.complete(prompt, role="memharness_summarize")
        payload = parse_json_object(response)
        memory_id = f"{case.source.decision_id}:principle"
        preconditions, schema_normalized = _preconditions_text(payload)
        structured_mode = case.source.provenance.get("structured_feedback_mode")
        reward = case.source.decision_contribution
        success = case.source.attribution_label > 0
        if structured_mode == FeedbackMode.OUTCOME.value:
            reward = case.source.outcome_return
            success = case.source.outcome_label > 0
        elif structured_mode == FeedbackMode.ATTRIBUTION.value:
            reward = case.source.decision_contribution
            success = case.source.attribution_label > 0
        record = {
            "memory_id": memory_id,
            "state_text": require_text(payload, "situation"),
            "action_text": require_text(payload, "action_text"),
            "memory_text": require_text(payload, "memory_text"),
            "preconditions": preconditions,
            "formation_compliance_flags": (
                ["preconditions_list_normalized"] if schema_normalized else []
            ),
            "reward": reward,
            "success": success,
            "feedback_mode": feedback_mode.value,
            "structured_feedback_mode": structured_mode,
        }
        state = MemoryState(method_id=self.method_id, records=[record])
        state.add_event(
            "write_back_experience",
            (case.source.decision_id,),
            (memory_id,),
            schema="compact_financial",
            compliance_flags=record["formation_compliance_flags"],
        )
        return state

    def use(
        self,
        state: MemoryState,
        case: FinancialMemoryCase,
        client: CompletionClient,
    ) -> MemoryDecision:
        """Query, critique, reconstruct, and apply one retrieved memory principle."""
        record = state.records[-1]
        memory_id = str(record["memory_id"])
        prompt = prompts.memharness_use_prompt(case, memory_id, record)
        response = client.complete(prompt, role="memharness_agentic_use")
        payload = parse_json_object(response)
        query = require_text(payload, "query")
        critique = require_text(payload, "critique")
        guidance = require_text(payload, "reconstructed_guidance")
        recommendation = require_text(payload, "recommendation").lower()
        if recommendation not in {"adopt", "adapt", "reject", "ignore"}:
            raise ValueError(f"unsupported recommendation: {recommendation}")
        state.add_event("retrieve", (), (memory_id,), query=query, score=None)
        state.add_event("critique", (memory_id,), (), critique=critique)
        state.add_event(
            "reconstruct",
            (memory_id,),
            (f"{case.target.decision_id}:guidance",),
            guidance=guidance,
        )
        state.add_event(
            "act",
            (f"{case.target.decision_id}:guidance",),
            (case.target.decision_id,),
            recommendation=recommendation,
        )
        return MemoryDecision(
            recommendation=recommendation,
            rationale=require_text(payload, "rationale"),
            used_memory_ids=(memory_id,),
            raw_response=response,
            parsed=True,
        )
