"""Layered financial memory and trading reflection following FinMem."""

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


def _normalize_investment_decision(value: str) -> str:
    """Map a detailed provider response to FinMem's three decision labels."""
    normalized = value.strip().lower()
    if normalized in {"buy", "hold", "sell"}:
        return normalized
    buy_markers = ("buy", "add", "increase", "allocate", "overweight", "long")
    sell_markers = ("sell", "reduce", "cut", "decrease", "underweight", "short")
    has_buy = any(marker in normalized for marker in buy_markers)
    has_sell = any(marker in normalized for marker in sell_markers)
    if has_buy and has_sell:
        return "hold"
    if has_buy:
        return "buy"
    if has_sell:
        return "sell"
    if "hold" in normalized:
        return "hold"
    return "hold"


class FinMemSystem:
    """Reproduce FinMem's layered bank, retrieval, reflection, and access tracking."""

    method_id = "finmem"
    upstream_commit = "be814aa47970de9bf2fdd6a1d5a60ae5cf361b46"
    upstream_sources = (
        "puppy/agent.py",
        "puppy/memorydb.py",
        "puppy/reflection.py",
    )

    def form(
        self,
        case: FinancialMemoryCase,
        feedback_mode: FeedbackMode,
        client: CompletionClient,
    ) -> MemoryState:
        """Ingest one market episode into short-, mid-, and long-term layers."""
        feedback = case.source.feedback_text(feedback_mode)
        source_id = case.source.decision_id
        records = [
            {
                "memory_id": f"{source_id}:short",
                "layer": "short",
                "text": f"Recent action: {case.source.action_summary}",
                "importance": 1.0,
                "recency": 1.0,
                "access_count": 0,
            },
            {
                "memory_id": f"{source_id}:mid",
                "layer": "mid",
                "text": f"Mature feedback: {feedback}",
                "importance": 1.0,
                "recency": 1.0,
                "access_count": 0,
            },
            {
                "memory_id": f"{source_id}:long",
                "layer": "long",
                "text": (
                    f"Regime and policy context: {case.source.market_regime}; "
                    f"{case.source.source_policy}"
                ),
                "importance": 1.0,
                "recency": 1.0,
                "access_count": 0,
            },
        ]
        state = MemoryState(method_id=self.method_id, records=records)
        for record in records:
            state.add_event(
                f"add_{record['layer']}_memory",
                (source_id,),
                (record["memory_id"],),
                compound_score=record["importance"] * record["recency"],
                feedback_mode=feedback_mode.value,
            )
        return state

    def use(
        self,
        state: MemoryState,
        case: FinancialMemoryCase,
        client: CompletionClient,
    ) -> MemoryDecision:
        """Query all layers, reflect, decide, and record which memories were accessed."""
        retrieved = sorted(
            state.records,
            key=lambda record: -float(record["importance"] * record["recency"]),
        )
        memory_ids = tuple(str(record["memory_id"]) for record in retrieved)
        state.add_event(
            "query_layered_memory",
            (),
            memory_ids,
            layers=[record["layer"] for record in retrieved],
            query=case.target.state_summary,
        )
        rendered = "\n".join(
            f"[{record['layer'].upper()} {record['memory_id']}] {record['text']}"
            for record in retrieved
        )
        prompt = prompts.finmem_use_prompt(case, memory_ids, rendered)
        response = client.complete(prompt, role="finmem_reflect_decide")
        payload = parse_json_object(response)
        used = payload.get("used_memory_ids")
        if not isinstance(used, list) or not used:
            raise ValueError("FinMem must report accessed memory ids")
        reported_ids = tuple(map(str, used))
        unknown = sorted(set(reported_ids) - set(memory_ids))
        used_ids = tuple(memory_id for memory_id in reported_ids if memory_id in memory_ids)
        if not used_ids:
            raise ValueError(f"FinMem reported unknown memory ids: {unknown}")
        recommendation = require_text(payload, "recommendation").lower()
        if recommendation not in {"adopt", "adapt", "reject", "ignore"}:
            raise ValueError(f"unsupported recommendation: {recommendation}")
        raw_investment_decision = require_text(payload, "investment_decision")
        investment_decision = _normalize_investment_decision(raw_investment_decision)
        compliance_flags = []
        if raw_investment_decision.strip().lower() != investment_decision:
            compliance_flags.append("detailed_investment_decision_normalized")
        if unknown:
            compliance_flags.append("unknown_memory_id_ignored")
        reflection_id = f"{case.target.decision_id}:reflection"
        state.records.append(
            {
                "memory_id": reflection_id,
                "layer": "reflection",
                "text": require_text(payload, "summary_reason"),
                "importance": 1.0,
                "recency": 1.0,
                "access_count": 0,
                "investment_decision": investment_decision,
                "investment_decision_raw": raw_investment_decision,
                "investment_decision_normalized": (
                    raw_investment_decision.strip().lower() != investment_decision
                ),
                "ignored_unknown_memory_ids": unknown,
                "compliance_flags": compliance_flags,
            }
        )
        for record in retrieved:
            if record["memory_id"] in used_ids:
                record["access_count"] += 1
        state.add_event(
            "trading_reflection",
            used_ids,
            (reflection_id,),
            investment_decision=investment_decision,
        )
        state.add_event(
            "update_access_counter",
            used_ids,
            used_ids,
            increment=1,
            feedback_update="pending_target_maturity",
        )
        return MemoryDecision(
            recommendation=recommendation,
            rationale=require_text(payload, "summary_reason"),
            used_memory_ids=used_ids,
            raw_response=response,
            parsed=True,
            compliance_flags=tuple(compliance_flags),
        )
