"""Experience addition, following, and quality maintenance adaptation."""

from __future__ import annotations

from statistics import fmean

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


class ExperienceFollowingMemory:
    """Preserve explicit addition, retrieval, following, and quality deletion."""

    method_id = "experience-following"
    upstream_commit = "4dc29e366965de25bb61b42ee4d0188f0f453c28"
    upstream_sources = ("agentdriver_patch/memory/experience_memory.py",)

    def form(
        self,
        case: FinancialMemoryCase,
        feedback_mode: FeedbackMode,
        client: CompletionClient,
    ) -> MemoryState:
        """Encode and add one mature source as a candidate experience."""
        feedback = case.source.feedback_text(feedback_mode)
        prompt = prompts.experience_following_form_prompt(case, feedback)
        response = client.complete(prompt, role="experience_following_form")
        payload = parse_json_object(response)
        memory_id = f"{case.source.decision_id}:experience"
        record = {
            "memory_id": memory_id,
            "experience": require_text(payload, "experience"),
            "retrieval_keys": require_text_list(payload, "retrieval_keys"),
            "admission_reason": require_text(payload, "admission_reason"),
            "source_action": case.source.action_summary,
            "feedback_mode": feedback_mode.value,
            "success_statistics_bp": [],
            "retrieval_count": 0,
        }
        state = MemoryState(method_id=self.method_id, records=[record])
        state.add_event(
            "encode_experience",
            (case.source.decision_id,),
            (memory_id,),
            feedback_mode=feedback_mode.value,
        )
        state.add_event(
            "threshold_addition",
            (memory_id,),
            (memory_id,),
            admitted=True,
            rule="mature_source_candidate",
        )
        return state

    def use(
        self,
        state: MemoryState,
        case: FinancialMemoryCase,
        client: CompletionClient,
    ) -> MemoryDecision:
        """Retrieve and follow one candidate while allowing adaptation or rejection."""
        if not state.records:
            raise ValueError("Experience-Following has no eligible memory to retrieve")
        record = state.records[0]
        memory_id = str(record["memory_id"])
        record["retrieval_count"] = int(record["retrieval_count"]) + 1
        state.add_event(
            "similarity_retrieval",
            (),
            (memory_id,),
            query=case.target.state_summary,
            retrieval_keys=record["retrieval_keys"],
        )
        prompt = prompts.experience_following_use_prompt(DECISION_SCHEMA, case, record)
        response = client.complete(prompt, role="experience_following_use")
        decision = parse_decision(response, (memory_id,))
        state.add_event(
            "experience_following",
            (memory_id,),
            (),
            recommendation=decision.recommendation,
        )
        return decision

    def settle_quality(
        self,
        state: MemoryState,
        memory_id: str,
        target_loss_bp: float,
        evaluation_id: str,
        deletion_threshold_bp: float,
        minimum_observations: int = 2,
    ) -> bool:
        """Update mature target loss and delete a repeatedly poor experience."""
        if target_loss_bp < 0.0:
            raise ValueError("target loss must be non-negative")
        record = next(
            (candidate for candidate in state.records if candidate["memory_id"] == memory_id),
            None,
        )
        if record is None:
            raise KeyError(f"unknown memory: {memory_id}")
        statistics = record["success_statistics_bp"]
        statistics.append(float(target_loss_bp))
        mean_loss = fmean(statistics)
        state.add_event(
            "update_success_statistics",
            (memory_id, evaluation_id),
            (memory_id,),
            observations=len(statistics),
            mean_loss_bp=mean_loss,
        )
        should_delete = (
            len(statistics) >= minimum_observations and mean_loss > deletion_threshold_bp
        )
        if should_delete:
            state.records.remove(record)
            state.add_event(
                "quality_deletion",
                (memory_id,),
                (),
                threshold_bp=deletion_threshold_bp,
                mean_loss_bp=mean_loss,
            )
        else:
            state.add_event(
                "retain_memory",
                (memory_id,),
                (memory_id,),
                threshold_bp=deletion_threshold_bp,
                mean_loss_bp=mean_loss,
            )
        return should_delete
