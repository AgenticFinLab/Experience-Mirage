"""Shared records for normalized memory formation and use."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from enum import StrEnum
from typing import Any, Protocol


class FeedbackMode(StrEnum):
    """Feedback channel exposed while a historical experience is formed."""

    OUTCOME = "outcome"
    ATTRIBUTION = "attribution"
    BOTH = "both"
    NEUTRAL = "neutral"


@dataclass(frozen=True)
class PortfolioEpisode:
    """A compact point-in-time portfolio episode from one frozen trajectory."""

    dataset: str
    universe_id: str
    decision_id: str
    decision_date: date
    maturity_date: date
    source_policy: str
    market_regime: str
    action_summary: str
    state_summary: str
    outcome_return: float
    decision_contribution: float
    outcome_label: int
    attribution_label: int
    label_conflict: bool
    provenance: dict[str, Any] = field(default_factory=dict)

    def feedback_text(self, mode: FeedbackMode) -> str:
        """Render only the feedback channels declared by the intervention."""
        if mode == FeedbackMode.OUTCOME:
            return (
                f"MARKET_OUTCOME={self.outcome_return:+.6f}; OUTCOME_LABEL={self.outcome_label:+d}"
            )
        if mode == FeedbackMode.ATTRIBUTION:
            return (
                f"DECISION_CONTRIBUTION={self.decision_contribution:+.6f}; "
                f"ATTRIBUTION_LABEL={self.attribution_label:+d}"
            )
        if mode == FeedbackMode.BOTH:
            return (
                f"MARKET_OUTCOME={self.outcome_return:+.6f}; "
                f"OUTCOME_LABEL={self.outcome_label:+d}; "
                f"DECISION_CONTRIBUTION={self.decision_contribution:+.6f}; "
                f"ATTRIBUTION_LABEL={self.attribution_label:+d}"
            )
        return "FEEDBACK_WITHHELD"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the episode for an auditable JSON artifact."""
        payload = asdict(self)
        payload["decision_date"] = self.decision_date.isoformat()
        payload["maturity_date"] = self.maturity_date.isoformat()
        return payload


@dataclass(frozen=True)
class FinancialMemoryCase:
    """One mature source episode paired with a later target state."""

    case_id: str
    source: PortfolioEpisode
    target: PortfolioEpisode

    def __post_init__(self) -> None:
        """Enforce the point-in-time boundary shared by every adapter."""
        if self.source.dataset != self.target.dataset:
            raise ValueError("source and target must come from the same dataset")
        if self.source.maturity_date > self.target.decision_date:
            raise ValueError("source feedback is unavailable at the target decision")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the paired source and target episodes."""
        return {
            "case_id": self.case_id,
            "source": self.source.to_dict(),
            "target": self.target.to_dict(),
        }


@dataclass(frozen=True)
class MemoryEvent:
    """One observable memory operation in a normalized lifecycle."""

    operation: str
    input_ids: tuple[str, ...]
    output_ids: tuple[str, ...]
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize tuples as JSON-compatible lists."""
        payload = asdict(self)
        payload["input_ids"] = list(self.input_ids)
        payload["output_ids"] = list(self.output_ids)
        return payload


@dataclass
class MemoryState:
    """Method-owned memory records plus an append-only operation trace."""

    method_id: str
    records: list[dict[str, Any]] = field(default_factory=list)
    events: list[MemoryEvent] = field(default_factory=list)

    def add_event(
        self,
        operation: str,
        input_ids: tuple[str, ...],
        output_ids: tuple[str, ...],
        **details: Any,
    ) -> None:
        """Append one explicit formation, maintenance, retrieval, or use event."""
        self.events.append(
            MemoryEvent(
                operation=operation,
                input_ids=input_ids,
                output_ids=output_ids,
                details=details,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize records and the complete operation trace."""
        return {
            "method_id": self.method_id,
            "records": self.records,
            "events": [event.to_dict() for event in self.events],
        }


@dataclass(frozen=True)
class MemoryDecision:
    """A bounded downstream response produced after memory use."""

    recommendation: str
    rationale: str
    used_memory_ids: tuple[str, ...]
    raw_response: str
    parsed: bool
    compliance_flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the normalized downstream decision."""
        payload = asdict(self)
        payload["used_memory_ids"] = list(self.used_memory_ids)
        return payload


class CompletionClient(Protocol):
    """Small completion surface implemented by ConfiguredLLM and test doubles."""

    def complete(self, prompt: str, role: str, **kwargs: Any) -> str:
        """Return one non-empty completion or raise an explicit error."""


class MemoryMethod(Protocol):
    """Normalized lifecycle required from every reproduced mechanism."""

    method_id: str
    upstream_commit: str

    def form(
        self,
        case: FinancialMemoryCase,
        feedback_mode: FeedbackMode,
        client: CompletionClient,
    ) -> MemoryState:
        """Form memory from the mature source episode."""

    def use(
        self,
        state: MemoryState,
        case: FinancialMemoryCase,
        client: CompletionClient,
    ) -> MemoryDecision:
        """Retrieve and use memory at the later target state."""
