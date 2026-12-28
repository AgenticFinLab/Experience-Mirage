"""Deterministic retrieval contracts for rolling memory conformance."""

from __future__ import annotations

import hashlib
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from typing import Any

from ..memory.base import (
    CompletionClient,
    FeedbackMode,
    FinancialMemoryCase,
    MemoryDecision,
    MemoryMethod,
    MemoryState,
)

LEXICAL_TOKEN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class RetrievalSelection:
    """Selected mature records and their auditable retrieval accounting."""

    records: tuple[dict[str, Any], ...]
    scores: dict[str, float]
    utf8_bytes: int
    excluded_future_ids: tuple[str, ...]
    excluded_budget_ids: tuple[str, ...]

    @property
    def memory_ids(self) -> tuple[str, ...]:
        """Return selected memory identifiers in retrieval order."""
        return tuple(str(record["memory_id"]) for record in self.records)


def _lexical_tokens(text: str) -> set[str]:
    """Tokenize normalized ASCII terms for deterministic lexical overlap."""
    return set(LEXICAL_TOKEN.findall(text.lower()))


def _field_text(value: Any) -> str:
    """Render one configured record field without hidden serialization rules."""
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    return str(value) if value is not None else ""


def _record_text(record: dict[str, Any], fields: list[str]) -> str:
    """Render only fields declared by the method retrieval contract."""
    return "\n".join(_field_text(record.get(field)) for field in fields).strip()


def _lexical_score(query: str, record_text: str) -> float:
    """Return Jaccard overlap with an exact zero for disjoint text."""
    query_tokens = _lexical_tokens(query)
    record_tokens = _lexical_tokens(record_text)
    union = query_tokens | record_tokens
    if not union:
        return 0.0
    return len(query_tokens & record_tokens) / len(union)


def _available_at(record: dict[str, Any]) -> date:
    """Parse the required rolling availability timestamp."""
    value = record.get("available_at")
    if value is None:
        raise ValueError(f"memory record lacks available_at: {record.get('memory_id')}")
    return date.fromisoformat(str(value))


def _rank_group(
    records: list[dict[str, Any]],
    query: str,
    fields: list[str],
    mode: str,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Rank one eligible record group with deterministic tie breaking."""
    scores = {}
    for record in records:
        memory_id = str(record["memory_id"])
        scores[memory_id] = (
            0.0 if mode == "recency" else _lexical_score(query, _record_text(record, fields))
        )
    ranked = sorted(
        records,
        key=lambda record: (
            -scores[str(record["memory_id"])],
            -_available_at(record).toordinal(),
            str(record["memory_id"]),
        ),
    )
    return ranked, scores


def select_retrieval_records(
    state: MemoryState,
    method_id: str,
    query: str,
    decision_cutoff: date,
    config: dict[str, Any],
) -> RetrievalSelection:
    """Select mature records under method-specific top-k and byte ceilings."""
    method = config["methods"][method_id]
    retrieval = method["retrieval"]
    fields = [str(field) for field in retrieval["text_fields"]]
    top_k = int(retrieval["top_k"])
    max_bytes = int(config["retrieval_contract"]["max_retrieval_tokens"])

    eligible = []
    excluded_future = []
    for record in state.records:
        if _available_at(record) <= decision_cutoff:
            eligible.append(record)
        else:
            excluded_future.append(str(record["memory_id"]))

    scores: dict[str, float] = {}
    if retrieval["mode"] == "layerwise_lexical":
        group_field = str(retrieval["group_field"])
        ranked = []
        groups = sorted({_field_text(record.get(group_field)) for record in eligible})
        for group in groups:
            group_records = [
                record for record in eligible if _field_text(record.get(group_field)) == group
            ]
            group_ranked, group_scores = _rank_group(
                group_records,
                query,
                fields,
                "lexical",
            )
            ranked.extend(group_ranked[:top_k])
            scores.update(group_scores)
    else:
        ranked, scores = _rank_group(
            eligible,
            query,
            fields,
            str(retrieval["mode"]),
        )
        ranked = ranked[:top_k]

    selected = []
    excluded_budget = []
    used_bytes = 0
    for record in ranked:
        memory_id = str(record["memory_id"])
        rendered = f"{memory_id}\n{_record_text(record, fields)}"
        record_bytes = len(rendered.encode("utf-8"))
        separator_bytes = 1 if selected else 0
        if used_bytes + separator_bytes + record_bytes > max_bytes:
            excluded_budget.append(memory_id)
            continue
        selected.append(record)
        used_bytes += separator_bytes + record_bytes

    return RetrievalSelection(
        records=tuple(selected),
        scores={memory_id: scores[memory_id] for memory_id in scores},
        utf8_bytes=used_bytes,
        excluded_future_ids=tuple(excluded_future),
        excluded_budget_ids=tuple(excluded_budget),
    )


def select_shuffled_retrieval_records(
    state: MemoryState,
    method_id: str,
    decision_cutoff: date,
    config: dict[str, Any],
    native: RetrievalSelection,
    shuffle_key: str,
) -> RetrievalSelection:
    """Select an equal-cardinality deterministic PIT-safe shuffled view."""
    method = config["methods"][method_id]
    fields = [str(field) for field in method["retrieval"]["text_fields"]]
    max_bytes = int(config["retrieval_contract"]["max_retrieval_tokens"])
    eligible = [record for record in state.records if _available_at(record) <= decision_cutoff]
    excluded_future = [
        str(record["memory_id"])
        for record in state.records
        if _available_at(record) > decision_cutoff
    ]
    native_ids = set(native.memory_ids)
    alternatives = [record for record in eligible if str(record["memory_id"]) not in native_ids]

    # Prefer a disjoint intervention once the candidate bank is large enough.
    candidates = alternatives if len(alternatives) >= len(native.records) else eligible
    ranked = sorted(
        candidates,
        key=lambda record: (
            hashlib.sha256(f"{shuffle_key}|{record['memory_id']}".encode("utf-8")).hexdigest(),
            str(record["memory_id"]),
        ),
    )
    selected = []
    excluded_budget = []
    used_bytes = 0
    for record in ranked:
        memory_id = str(record["memory_id"])
        rendered = f"{memory_id}\n{_record_text(record, fields)}"
        record_bytes = len(rendered.encode("utf-8"))
        separator_bytes = 1 if selected else 0
        if used_bytes + separator_bytes + record_bytes > max_bytes:
            excluded_budget.append(memory_id)
            continue
        selected.append(record)
        used_bytes += separator_bytes + record_bytes
        if len(selected) == len(native.records):
            break
    if len(selected) != len(native.records):
        raise ValueError("shuffled retrieval cannot match native cardinality")
    scores = {str(record["memory_id"]): float(index) for index, record in enumerate(ranked)}
    return RetrievalSelection(
        records=tuple(selected),
        scores=scores,
        utf8_bytes=used_bytes,
        excluded_future_ids=tuple(excluded_future),
        excluded_budget_ids=tuple(excluded_budget),
    )


def _initialize_finmem_record(
    record: dict[str, Any],
    method_config: dict[str, Any],
) -> None:
    """Apply the frozen expected-value initialization to one new FinMem record."""
    layer = str(record.get("layer", ""))
    initialization = method_config["formation"]["deterministic_importance_initialization"]
    if layer not in initialization:
        raise ValueError(f"unsupported FinMem layer: {layer}")
    record["importance"] = float(initialization[layer])
    record["recency"] = 1.0
    record["decay_steps"] = 0
    record["access_count"] = int(record.get("access_count", 0))
    record["importance_initialization"] = "deterministic_expected_value"


def _enforce_retention(
    state: MemoryState,
    method_id: str,
    config: dict[str, Any],
) -> None:
    """Apply a declared retention rule or fail before capacity is exceeded."""
    retention = config["methods"][method_id]["retention"]
    max_records = int(retention["max_records"])
    if method_id == "reflexion" and len(state.records) > max_records:
        ordered = sorted(
            state.records,
            key=lambda record: (
                _available_at(record),
                str(record["memory_id"]),
            ),
        )
        removed = ordered[: len(state.records) - max_records]
        removed_ids = {str(record["memory_id"]) for record in removed}
        state.records = [
            record for record in state.records if str(record["memory_id"]) not in removed_ids
        ]
        state.add_event(
            "retention_drop_oldest",
            tuple(sorted(removed_ids)),
            (),
            max_records=max_records,
        )
    if len(state.records) > max_records:
        raise ValueError(
            f"{method_id} memory capacity exceeded: {len(state.records)} > {max_records}"
        )


def apply_preformation_maintenance(
    state: MemoryState,
    method_id: str,
    config: dict[str, Any],
) -> MemoryState:
    """Apply deterministic maintenance that matures before new formation."""
    working = deepcopy(state)
    if method_id != "finmem":
        return working
    if "formation" not in config["methods"]["finmem"]:
        raise ValueError("FinMem deterministic maintenance requires conformance v2")

    method_config = config["methods"]["finmem"]
    removed_ids = []
    for record in working.records:
        layer = str(record.get("layer", ""))
        params = method_config["maintenance"]["layers"].get(layer)
        if params is None:
            raise ValueError(f"unsupported FinMem layer: {layer}")
        steps = int(record.get("decay_steps", 0)) + 1
        importance = float(record["importance"]) * float(params["importance_factor"])
        recency = math.exp(-steps / float(params["recency_factor"]))
        record["importance"] = importance
        record["recency"] = recency
        record["decay_steps"] = steps
        if recency < float(params["recency_threshold"]) or importance < float(
            params["importance_threshold"]
        ):
            removed_ids.append(str(record["memory_id"]))
    working.add_event(
        "finmem_decay",
        tuple(str(record["memory_id"]) for record in working.records),
        tuple(str(record["memory_id"]) for record in working.records),
        deterministic=True,
    )
    if removed_ids:
        removed = set(removed_ids)
        working.records = [
            record for record in working.records if str(record["memory_id"]) not in removed
        ]
        working.add_event(
            "finmem_cleanup",
            tuple(removed_ids),
            (),
            rule="recency_or_importance_below_frozen_threshold",
        )
    _enforce_retention(working, method_id, config)
    return working


def merge_formed_state(
    persistent: MemoryState,
    formed: MemoryState,
    available_at: date,
    config: dict[str, Any],
) -> MemoryState:
    """Atomically merge a formed source into a bounded persistent bank."""
    if persistent.method_id != formed.method_id:
        raise ValueError("formed memory method does not match persistent bank")
    working = deepcopy(persistent)
    existing = {str(record["memory_id"]) for record in working.records}
    method_config = config["methods"][persistent.method_id]
    for record in formed.records:
        memory_id = str(record["memory_id"])
        if memory_id in existing:
            raise ValueError(f"duplicate rolling memory id: {memory_id}")
        copied = deepcopy(record)
        copied["available_at"] = available_at.isoformat()
        if persistent.method_id == "finmem":
            _initialize_finmem_record(copied, method_config)
        working.records.append(copied)
        existing.add(memory_id)
    working.events.extend(deepcopy(formed.events))
    _enforce_retention(working, persistent.method_id, config)
    return working


def form_or_maintain_memory(
    persistent: MemoryState,
    method: MemoryMethod,
    case: FinancialMemoryCase,
    feedback_mode: FeedbackMode,
    client: CompletionClient,
    available_at: date,
    config: dict[str, Any],
) -> MemoryState:
    """Form one source while preserving method-specific rolling maintenance."""
    if persistent.method_id == "mem0":
        selection = select_retrieval_records(
            persistent,
            "mem0",
            case.source.state_summary,
            available_at,
            config,
        )
        candidate_limit = int(config["methods"]["mem0"]["formation"]["existing_candidates_top_k"])
        maintain = getattr(method, "maintain", None)
        if maintain is None:
            raise TypeError("Mem0 rolling conformance requires maintain()")
        working = maintain(
            persistent,
            case,
            feedback_mode,
            client,
            selection.records[:candidate_limit],
            max_records_per_source=int(
                config["methods"]["mem0"]["formation"]["max_records_per_source"]
            ),
            format_retries=int(config["methods"]["mem0"]["formation"].get("format_retries", 0)),
        )
        known = {str(record["memory_id"]) for record in persistent.records}
        new_record_count = sum(str(record["memory_id"]) not in known for record in working.records)
        max_new_records = int(config["methods"]["mem0"]["formation"]["max_records_per_source"])
        if new_record_count > max_new_records:
            raise ValueError("Mem0 formation exceeded the frozen per-source record ceiling")
        for record in working.records:
            if str(record["memory_id"]) not in known:
                record["available_at"] = available_at.isoformat()
        working.add_event(
            "bounded_formation_candidates",
            (),
            selection.memory_ids[:candidate_limit],
            top_k=candidate_limit,
            ranking_backend=config["retrieval_contract"]["ranking_backend"],
        )
        _enforce_retention(working, "mem0", config)
        return working

    formed = method.form(case, feedback_mode, client)
    return merge_formed_state(persistent, formed, available_at, config)


def _commit_selected_view(
    persistent: MemoryState,
    selected: RetrievalSelection,
    view: MemoryState,
    method_id: str,
    available_at: date,
    config: dict[str, Any],
) -> MemoryState:
    """Commit only selected mutations and method-declared new records."""
    working = deepcopy(persistent)
    selected_ids = set(selected.memory_ids)
    view_by_id = {str(record["memory_id"]): deepcopy(record) for record in view.records}
    original_by_id = {
        str(record["memory_id"]): index for index, record in enumerate(working.records)
    }
    for memory_id in selected_ids:
        if memory_id in view_by_id:
            working.records[original_by_id[memory_id]] = view_by_id[memory_id]
    deleted_ids = selected_ids - set(view_by_id)
    if deleted_ids:
        working.records = [
            record for record in working.records if str(record["memory_id"]) not in deleted_ids
        ]

    method_config = config["methods"][method_id]
    new_ids = set(view_by_id) - selected_ids
    if new_ids and method_id != "finmem":
        raise ValueError(f"{method_id} use created undeclared memory records")
    existing_ids = {str(record["memory_id"]) for record in working.records}
    for memory_id in sorted(new_ids):
        if memory_id in existing_ids:
            raise ValueError(f"memory use created duplicate id: {memory_id}")
        record = view_by_id[memory_id]
        record["available_at"] = available_at.isoformat()
        if method_id == "finmem":
            _initialize_finmem_record(record, method_config)
        working.records.append(record)
        existing_ids.add(memory_id)
    _enforce_retention(working, method_id, config)
    return working


def use_bounded_memory(
    persistent: MemoryState,
    method: MemoryMethod,
    case: FinancialMemoryCase,
    client: CompletionClient,
    decision_cutoff: date,
    config: dict[str, Any],
    selection: RetrievalSelection | None = None,
) -> tuple[MemoryState, MemoryDecision, RetrievalSelection]:
    """Retrieve a bounded PIT view, use it atomically, and commit its mutations."""
    method_id = persistent.method_id
    if selection is None:
        selection = select_retrieval_records(
            persistent,
            method_id,
            case.target.state_summary,
            decision_cutoff,
            config,
        )
    if not selection.records:
        raise ValueError(f"{method_id} has no memory inside the retrieval budget")
    view = MemoryState(
        method_id=method_id,
        records=deepcopy(list(selection.records)),
    )
    decision = method.use(view, case, client)
    unknown_used = set(decision.used_memory_ids) - set(selection.memory_ids)
    if unknown_used:
        raise ValueError(
            f"{method_id} used memories outside the bounded retrieval view: {sorted(unknown_used)}"
        )
    working = _commit_selected_view(
        persistent,
        selection,
        view,
        method_id,
        case.target.decision_date,
        config,
    )
    working.add_event(
        "bounded_retrieval",
        (),
        selection.memory_ids,
        scores={memory_id: selection.scores[memory_id] for memory_id in selection.memory_ids},
        utf8_bytes=selection.utf8_bytes,
        excluded_future_ids=list(selection.excluded_future_ids),
        excluded_budget_ids=list(selection.excluded_budget_ids),
        ranking_backend=config["retrieval_contract"]["ranking_backend"],
    )
    working.events.extend(deepcopy(view.events))
    return working, decision, selection


def settle_memory_quality(
    persistent: MemoryState,
    method: MemoryMethod,
    decision_record: dict[str, Any],
    config: dict[str, Any],
) -> MemoryState:
    """Apply mature target-quality feedback to Experience-Following records."""
    if persistent.method_id != "experience-following":
        return deepcopy(persistent)
    used_ids = tuple(map(str, decision_record.get("memory_used_ids", ())))
    if not used_ids:
        return deepcopy(persistent)
    contribution = float(decision_record["decision_contribution"])
    target_loss_bp = max(0.0, -contribution * 10_000.0)
    maintenance = config["methods"]["experience-following"]["maintenance"]
    settle_quality = getattr(method, "settle_quality", None)
    if settle_quality is None:
        raise TypeError("Experience-Following requires settle_quality()")
    working = deepcopy(persistent)
    for memory_id in used_ids:
        settle_quality(
            working,
            memory_id,
            target_loss_bp,
            str(decision_record["decision_id"]),
            float(maintenance["deletion_threshold_bp"]),
            int(maintenance["minimum_observations"]),
        )
    _enforce_retention(working, "experience-following", config)
    return working
