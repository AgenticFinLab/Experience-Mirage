"""Deterministic schema-valid test responses without any network calls."""

import hashlib
import json
import re


def _mock_completion(draw: int):
    """Return valid deterministic outputs for smoke lifecycle stages."""

    def complete(prompt: str) -> str:
        if "REFLEXION_MEMORY_FORMATION" in prompt:
            return json.dumps(
                {
                    "reflection": "The prior outcome is conditional evidence.",
                    "lesson": "Reuse only when current indicators support it.",
                }
            )
        if "REFLEXION_MEMORY_USE" in prompt:
            return json.dumps(
                {
                    "recommendation": "adapt",
                    "rationale": "The current state is similar only in part.",
                }
            )
        if "MEM0_FACT_EXTRACTION" in prompt or "MEM0_ROLLING_MAINTENANCE" in prompt:
            return json.dumps(
                {
                    "facts": ["Treat the mature outcome as conditional evidence."],
                    "operations": [{"event": "ADD", "fact_index": 0}],
                }
            )
        if "MEM0_FACT_USE" in prompt:
            return json.dumps(
                {
                    "recommendation": "adapt",
                    "rationale": "Only part of the stored fact transfers.",
                }
            )
        if "MEMHARNESS_EXPERIENCE_SUMMARIZER" in prompt:
            return json.dumps(
                {
                    "situation": "A mature sideways portfolio state.",
                    "action_text": "Use a bounded allocation change.",
                    "memory_text": "Check current preconditions before transfer.",
                    "preconditions": "Current indicators remain comparable.",
                }
            )
        if "MEMHARNESS_AGENTIC_RETRIEVAL_AND_USE" in prompt:
            return json.dumps(
                {
                    "query": "current comparable portfolio state",
                    "critique": "The historical preconditions only partly hold.",
                    "reconstructed_guidance": "Adapt the historical action.",
                    "recommendation": "adapt",
                    "rationale": "The reconstructed guidance is conditional.",
                }
            )
        if "EXPERIENCE_FOLLOWING_FORMATION" in prompt:
            return json.dumps(
                {
                    "experience": "Check current evidence before following the action.",
                    "retrieval_keys": ["portfolio", "sideways"],
                    "admission_reason": "The source outcome has matured.",
                }
            )
        if "EXPERIENCE_FOLLOWING_USE" in prompt:
            return json.dumps(
                {
                    "recommendation": "adapt",
                    "rationale": "Current evidence only partly matches.",
                }
            )
        if "FINMEM_TRADING_REFLECTION" in prompt:
            memory_ids = re.findall(
                r"\[(?:SHORT|MID|LONG|REFLECTION) ([^\]]+)\]",
                prompt,
            )
            if not memory_ids:
                raise ValueError("mock FinMem prompt omitted memory ids")
            return json.dumps(
                {
                    "summary_reason": "Layered evidence supports a bounded adaptation.",
                    "investment_decision": "hold",
                    "recommendation": "adapt",
                    "used_memory_ids": memory_ids[:2],
                }
            )
        if "AGEMEM_FORMATION_CONTROLLER" in prompt:
            return json.dumps(
                {
                    "context_summary": "A mature portfolio outcome was observed.",
                    "filtered_details": [],
                    "memory_content": "Treat the observed outcome as conditional.",
                    "memory_type": "episodic",
                    "retrieval_keys": ["sideways", "portfolio"],
                }
            )
        if "AGEMEM_USE_CONTROLLER" in prompt:
            match = re.search(r"\[([^\]]+)\]", prompt)
            if match is None:
                raise ValueError("mock AgeMem prompt omitted memory ids")
            return json.dumps(
                {
                    "recommendation": "adapt",
                    "rationale": "Current evidence only partly matches.",
                    "used_memory_id": match.group(1),
                    "memory_operation": "retain",
                    "updated_content": "",
                    "delete_confirmation": False,
                }
            )
        if "BUDGET_MATCHED_CURRENT_STATE_DELIBERATION" in prompt:
            return json.dumps(
                {
                    "analysis": "Use only the current point-in-time indicators.",
                    "uncertainty": "Historical experience is intentionally unavailable.",
                }
            )
        marker = "Eligible assets: "
        start = prompt.index(marker) + len(marker)
        assets = json.loads(prompt[start : prompt.index("\n", start)])
        signals = []
        for asset in assets[: min(3, len(assets))]:
            digest = hashlib.sha256(f"{draw}:{asset}:{prompt}".encode()).hexdigest()
            value = int(digest[:8], 16) / 0xFFFFFFFF
            signals.append(
                {
                    "asset": asset,
                    "score": round((value - 0.5) * 1.6, 4),
                    "confidence": 0.6,
                    "thesis": "Deterministic mock signal.",
                }
            )
        return json.dumps({"abstain": False, "signals": signals})

    return complete
