"""Persist every provider attempt for the scoped rolling execution."""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from openai import APIConnectionError, APITimeoutError

from ..llm.client import BudgetExceeded, ConfiguredLLM


def retryable(error: Exception) -> bool:
    """Retry transport failures and explicitly transient HTTP responses."""
    if isinstance(error, (APIConnectionError, APITimeoutError)):
        return True
    status = getattr(error, "status_code", None)
    return status in (408, 409, 429) or isinstance(status, int) and status >= 500


def write_record(path: Path, payload: dict) -> None:
    """Flush a complete record before publishing it."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class JournaledLLM(ConfiguredLLM):
    """Bound transport retries and retain dispatches with unknown billing."""

    def __init__(
        self,
        *,
        journal_dir: Path,
        retry_backoff_seconds: float,
        mem0_format_budget: int = 47,
        **kwargs,
    ):
        settings = kwargs["settings"]
        self.maximum_attempts = 1 + settings.max_retries
        if not 1 <= self.maximum_attempts <= 3:
            raise ValueError("Rolling recovery allows at most three attempts")
        kwargs["settings"] = replace(settings, backend="openai_compat_single_attempt")
        super().__init__(**kwargs)
        self.journal_dir = journal_dir
        self.journal_dir.mkdir(parents=True, exist_ok=False)
        self.retry_backoff_seconds = retry_backoff_seconds
        self.mem0_format_budget = mem0_format_budget
        self.mem0_format_corrections = 0
        self.attempt_sequence = 0
        self.logical_sequence = 0
        self.blocked_reason = None
        self.exhausted_streak = 0
        self._complete_fn = self._complete_with_attempts

    def complete(self, prompt: str, role: str, **kwargs) -> str:
        """Bind request journals to the scientific stage and retry type."""
        if role == "mem0_maintain_retry":
            if self.mem0_format_corrections >= self.mem0_format_budget:
                raise BudgetExceeded("Mem0 format-correction budget exhausted")
            self.mem0_format_corrections += 1
        self.current_role = role
        self.current_kind = kwargs.get("kind", "stage")
        self.logical_sequence += 1
        return super().complete(prompt, role, **kwargs)

    def _complete_with_attempts(self, prompt: str) -> str:
        if self.blocked_reason:
            raise RuntimeError(self.blocked_reason)
        for attempt in range(1, self.maximum_attempts + 1):
            if attempt > 1:
                time.sleep(self.retry_backoff_seconds * 2 ** (attempt - 2))
            self.attempt_sequence += 1
            stem = self.journal_dir / f"request-{self.attempt_sequence:05d}"
            record = {
                "logical_request": self.logical_sequence,
                "attempt": attempt,
                "role": self.current_role,
                "kind": self.current_kind,
                "requested_model": self.settings.model,
                "temperature": self.settings.temperature,
                "max_tokens": self.settings.max_tokens,
                "timeout_seconds": self.settings.timeout_seconds,
                "config_fingerprint": self.config_fingerprint,
                "prompt": prompt,
                "dispatched_at": datetime.now(timezone.utc).isoformat(),
                "status": "dispatched",
                "billing_status": "unknown",
                "cost": None,
                "cost_status": "account_price_unavailable",
            }
            write_record(stem.with_suffix(".dispatch.json"), record)
            before = self._adapter.resource_usage()
            started = time.monotonic()
            try:
                response = self._adapter.complete(prompt)
            except Exception as error:
                transient = retryable(error)
                record.update(
                    status="billing_unknown"
                    if isinstance(error, APIConnectionError)
                    else "provider_error",
                    error_type=type(error).__name__,
                    http_status=getattr(error, "status_code", None),
                    retryable=transient,
                    latency_seconds=time.monotonic() - started,
                )
                write_record(stem.with_suffix(".result.json"), record)
                if not transient:
                    self.blocked_reason = f"Provider requires review: {type(error).__name__}"
                    raise
                if attempt == self.maximum_attempts:
                    self.exhausted_streak += 1
                    if self.exhausted_streak >= 3:
                        self.blocked_reason = (
                            "Three consecutive logical requests exhausted transport retries"
                        )
                    raise
            else:
                self.exhausted_streak = 0
                after = self._adapter.resource_usage()
                record.update(
                    status="received",
                    response=response,
                    latency_seconds=time.monotonic() - started,
                    billing_status="provider_usage_reported"
                    if after["token_exact"] > before["token_exact"]
                    else "unknown",
                    usage={
                        key: after[key] - before[key]
                        for key in ("input_tokens", "output_tokens", "token_exact")
                    },
                    **self._adapter.last_response_metadata,
                )
                write_record(stem.with_suffix(".result.json"), record)
                return response
        raise AssertionError("unreachable provider retry state")
