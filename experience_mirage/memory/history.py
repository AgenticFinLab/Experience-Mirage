"""Expose only settled financial source episodes to the complete memory methods."""

from __future__ import annotations

import json
from datetime import date


class FinancialHistory:
    def __init__(self, protocol, cell, directory, backend, market, cfg, builder, classes, client):
        self.protocol, self.cell, self.directory, self.backend = protocol, cell, directory, backend
        self.market, self.cfg, self.builder, self.classes, self.client = (
            market,
            cfg,
            builder,
            classes,
            client,
        )
        self.events, self.entries = [], {}

    def source_feedback(self, source):
        field = (
            "actual_net_return"
            if self.cell["feedback_mode"] == "outcome"
            else "decision_contribution"
        )
        return source[field]

    def context(self, records, cutoff, state, weights):
        # Every trace entry represents an action already observed at this target cutoff.
        for source in records:
            if source["settled"] and source["decision_valid"] and not source.get("memory_formed"):
                if date.fromisoformat(source["maturity_date"]) > cutoff:
                    raise ValueError("Attempted to learn from an unmatured financial decision.")
                self.admit(source, cutoff)
                source["memory_formed"] = True
        selected = self.retrieve(state, weights) if self.entries else []
        ids = [r["id"] for r in selected]
        audit = dict(
            selected_memory_ids=ids,
            source_ids={r["id"]: r["sources"] for r in selected},
            selected_available_at={r["id"]: r["available_at"] for r in selected},
            selector="authentic",
        )
        if any(r["available_at"] > cutoff.isoformat() for r in selected):
            raise ValueError("Future financial memory in retrieval.")
        return (json.dumps(selected, ensure_ascii=False, sort_keys=True) if selected else ""), audit

    def export(self):
        return dict(
            method_id=self.cell["method_id"],
            implementation="full",
            records=list(self.entries.values()),
            events=self.events,
        )


def financial_memory(protocol, cell, directory, backend, market, cfg, builder, classes, client):
    if cell["method_id"] == "reflexion":
        from experience_mirage.memory.reflexion_full import FinancialReflexion

        implementation = FinancialReflexion
    elif cell["method_id"] == "mem0":
        from experience_mirage.memory.mem0_full import FinancialMem0

        implementation = FinancialMem0
    elif cell["method_id"] == "finmem":
        from experience_mirage.memory.finmem_full import FinancialFinMem

        implementation = FinancialFinMem
    else:
        raise ValueError(f"No complete financial memory for {cell['method_id']}.")
    return implementation(protocol, cell, directory, backend, market, cfg, builder, classes, client)
