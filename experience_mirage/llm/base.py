"""Account for every call, including retries and failures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class CallRecord:
    """One model completion used for a portfolio decision."""

    role: str
    prompt: str
    output: str
    prompt_chars: int
    output_chars: int
    latency_seconds: float
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    empty: bool
    parse_ok: bool
    cached: bool = False
    origin_provider_request: bool = True
    upstream_provider_requests: Optional[int] = None
    total_tokens: Optional[int] = None
    tokens_unavailable: bool = True
    kind: str = "stage"
    count_stage: bool = True


@dataclass
class UsageLedger:
    """Auditable per-decision inference budget with unknown tokens preserved."""

    stage_calls: int = 0
    provider_requests: int = 0
    upstream_provider_requests: Optional[int] = None
    tool_rounds: int = 0
    parse_retries: int = 0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    tokens_unavailable: bool = True
    latency_seconds: float = 0.0

    @classmethod
    def from_calls(cls, calls: list[CallRecord]) -> "UsageLedger":
        """Aggregate observable usage without zero-filling unavailable tokens."""
        ledger = cls()
        known_input = True
        known_output = True
        known_total = True
        input_sum = 0
        output_sum = 0
        total_sum = 0
        known_upstream_requests = True
        upstream_request_sum = 0
        for call in calls:
            if call.kind == "retry":
                ledger.parse_retries += 1
            elif call.kind == "tool":
                ledger.tool_rounds += 1
            if call.kind == "stage" and call.count_stage:
                ledger.stage_calls += 1
            if call.origin_provider_request:
                ledger.provider_requests += 1
            if call.upstream_provider_requests is None:
                known_upstream_requests = False
            else:
                upstream_request_sum += int(call.upstream_provider_requests)
            ledger.latency_seconds += float(call.latency_seconds)
            if call.input_tokens is None:
                known_input = False
            else:
                input_sum += int(call.input_tokens)
            if call.output_tokens is None:
                known_output = False
            else:
                output_sum += int(call.output_tokens)
            if call.total_tokens is None:
                known_total = False
            else:
                total_sum += int(call.total_tokens)
        ledger.input_tokens = input_sum if known_input and calls else None
        ledger.output_tokens = output_sum if known_output and calls else None
        ledger.total_tokens = total_sum if known_total and calls else None
        ledger.upstream_provider_requests = (
            upstream_request_sum if known_upstream_requests and calls else None
        )
        ledger.tokens_unavailable = ledger.total_tokens is None
        return ledger
