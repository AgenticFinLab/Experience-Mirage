"""Budgeted LLM client with parameters supplied by versioned configuration."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from ..config.base import ROOT, LLMSettings
from ..llm.base import CallRecord

load_dotenv(ROOT / ".env")

_rate_limiter_guard = threading.Lock()
_rate_limiter_locks: dict[str, threading.Lock] = {}
_last_request_started: dict[str, float] = {}


class BudgetExceeded(RuntimeError):
    """Raised when the per-decision safety cap is exhausted."""


class EmptyCompletionError(RuntimeError):
    """Raised when the provider returns empty text after retries."""


class SingleAttemptOpenAIAdapter:
    """OpenAI-compatible adapter with exactly one SDK request per completion."""

    def __init__(self, settings: LLMSettings, client_factory=None):
        if client_factory is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError(
                    "openai package required. Install with: pip install openai"
                ) from exc
            client_factory = OpenAI
        kwargs = {
            "api_key": os.environ.get(settings.api_key_env),
            "timeout": settings.timeout_seconds,
            "max_retries": 0,
        }
        api_base = os.environ[settings.api_base_env] or None
        if api_base:
            kwargs["base_url"] = api_base
        self._client = client_factory(**kwargs)
        self._model = settings.model
        self._max_tokens = settings.max_tokens
        self._temperature = settings.temperature
        self._system_prompt = settings.system_prompt
        self._request_extra_body = dict(settings.request_extra_body or {})
        self._minimum_request_interval_seconds = float(settings.minimum_request_interval_seconds)
        # Models served by one endpoint share its request-rate budget.
        self._rate_key = api_base or "default"
        with _rate_limiter_guard:
            self._rate_lock = _rate_limiter_locks.setdefault(self._rate_key, threading.Lock())
        self._usage_lock = threading.Lock()
        self._usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "token_exact": 0,
            "request_count": 0,
        }

    def complete(self, prompt: str) -> str:
        """Issue one chat-completions request without SDK or content retries."""
        if self._minimum_request_interval_seconds > 0:
            with self._rate_lock:
                previous = _last_request_started.get(self._rate_key)
                if previous is not None:
                    remaining = self._minimum_request_interval_seconds - (
                        time.perf_counter() - previous
                    )
                    if remaining > 0:
                        time.sleep(remaining)
                _last_request_started[self._rate_key] = time.perf_counter()
        with self._usage_lock:
            self._usage["request_count"] += 1
        request: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        if self._request_extra_body:
            request["extra_body"] = self._request_extra_body
        response = self._client.chat.completions.create(**request)
        self.last_response_metadata = {
            "response_id": getattr(response, "id", None),
            "response_model": getattr(response, "model", None),
            "finish_reason": (
                getattr(response.choices[0], "finish_reason", None)
                if getattr(response, "choices", None)
                else None
            ),
        }
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
        with self._usage_lock:
            self._usage["input_tokens"] += input_tokens
            self._usage["output_tokens"] += output_tokens
            self._usage["token_exact"] += total_tokens
        choices = list(getattr(response, "choices", None) or [])
        if not choices:
            return ""
        message = getattr(choices[0], "message", None)
        return str(getattr(message, "content", None) or "")

    def resource_usage(self) -> dict[str, int]:
        """Return exact request and provider-reported token counts."""
        with self._usage_lock:
            return dict(self._usage)


class ConfiguredLLM:
    """
    Thin wrapper around a PortBench adapter or a local mock.

    Temperature, tokens, timeout, and retries are read from LLMSettings only.
    """

    def __init__(
        self,
        settings: LLMSettings,
        config_version: str,
        prompt_version: str,
        repetition: int,
        cache_dir: Path,
        budget: int,
        mock_factory=None,
        config_id: str = "",
        cache_namespace: str = "",
        cache_policy: str = "shared_stage",
        tool_names: list[str] | None = None,
        max_stage_calls: int | None = None,
        seed_honored: bool = False,
        config_fingerprint: str = "",
    ):
        self.settings = settings
        self.config_version = config_version
        self.prompt_version = prompt_version
        self.repetition = repetition
        self.cache_dir = cache_dir
        self.budget = budget
        self.config_id = config_id
        self.cache_namespace = cache_namespace
        self.cache_policy = cache_policy
        self.tool_names = list(tool_names or [])
        self.max_stage_calls = int(max_stage_calls or budget)
        self.seed_honored = bool(seed_honored)
        self.config_fingerprint = config_fingerprint
        api_base = os.environ.get(settings.api_base_env) or "default"
        self._endpoint_rate_key = api_base
        self._minimum_request_interval_seconds = float(settings.minimum_request_interval_seconds)
        with _rate_limiter_guard:
            self._endpoint_rate_lock = _rate_limiter_locks.setdefault(
                self._endpoint_rate_key, threading.Lock()
            )
        self.stage_calls = 0
        self.provider_requests = 0
        self.upstream_provider_requests = 0
        self.parse_retries = 0
        self.tool_rounds = 0
        self.calls: list[CallRecord] = []
        self._adapter = None
        self._mock_factory = mock_factory
        if settings.backend == "mock":
            if mock_factory is None:
                raise ValueError("mock backend requires mock_factory.")
            self._complete_fn = mock_factory
        elif settings.backend == "openai_compat":
            self._adapter = self._build_openai_adapter(settings)
            self._complete_fn = self._adapter.complete
        elif settings.backend == "openai_compat_single_attempt":
            self._adapter = SingleAttemptOpenAIAdapter(settings)
            self._complete_fn = self._adapter.complete
        else:
            raise ValueError(f"Unsupported llm.backend: {settings.backend}")

    @staticmethod
    def _build_openai_adapter(settings: LLMSettings):
        """Construct PortBench OpenAIAdapter using only YAML fields."""
        from portbench.agent_eval.llm_adapters import OpenAIAdapter

        api_key = os.environ.get(settings.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Environment variable {settings.api_key_env} is not set.")
        api_base = os.environ[settings.api_base_env] or None
        return OpenAIAdapter(
            model=settings.model,
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
            system_prompt=settings.system_prompt,
            max_retries=settings.max_retries,
            base_url=api_base,
            api_key_env=settings.api_key_env,
            timeout=settings.timeout_seconds,
        )

    def remaining(self) -> int:
        """Return unused stage-completion slots under the safety cap."""
        return self.max_stage_calls - self.stage_calls

    def complete(
        self,
        prompt: str,
        role: str,
        count_stage: bool = True,
        kind: str = "stage",
        max_tokens: int | None = None,
    ) -> str:
        """
        Run one completion.

        Stage slots are counted only for kind=stage. Empty replies raise
        EmptyCompletionError. Tokens that the provider does not return stay None.
        """
        tokens_limit = int(max_tokens or self.settings.max_tokens)
        if kind == "stage" and count_stage and self.stage_calls >= self.max_stage_calls:
            raise BudgetExceeded(f"Stage cap {self.max_stage_calls} exhausted before role={role}.")
        cache_key = self._cache_key(prompt, tokens_limit, role, kind)
        cached = self._read_cache(cache_key) if self.cache_policy != "none" else None
        started = time.perf_counter()
        hit_cache = cached is not None
        usage_before = self._adapter_usage()
        if hit_cache:
            text = str(cached.get("text") or "")
            latency = 0.0
            input_tokens = cached.get("input_tokens")
            output_tokens = cached.get("output_tokens")
            total_tokens = cached.get("total_tokens")
            origin_provider_request = bool(cached.get("origin_provider_request", True))
            upstream_provider_requests = 0
        else:
            if (
                self.settings.backend == "openai_compat"
                and self._minimum_request_interval_seconds > 0
            ):
                with self._endpoint_rate_lock:
                    previous = _last_request_started.get(self._endpoint_rate_key)
                    if previous is not None:
                        remaining = self._minimum_request_interval_seconds - (
                            time.perf_counter() - previous
                        )
                        if remaining > 0:
                            time.sleep(remaining)
                    _last_request_started[self._endpoint_rate_key] = time.perf_counter()
            original_max = None
            if self._adapter is not None and tokens_limit != self.settings.max_tokens:
                original_max = self._adapter._max_tokens
                self._adapter._max_tokens = tokens_limit
            try:
                try:
                    text = self._complete_fn(prompt)
                except Exception:
                    latency = time.perf_counter() - started
                    self.provider_requests += 1
                    usage_after = self._adapter_usage()
                    input_tokens, output_tokens, total_tokens = self._usage_delta(
                        usage_before,
                        usage_after,
                    )
                    upstream_provider_requests = self._request_delta(
                        usage_before,
                        usage_after,
                    )
                    if upstream_provider_requests is not None:
                        self.upstream_provider_requests += upstream_provider_requests
                    self._append_call(
                        prompt=prompt,
                        role=role,
                        text="",
                        latency=latency,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        total_tokens=total_tokens,
                        hit_cache=False,
                        origin_provider_request=True,
                        upstream_provider_requests=upstream_provider_requests,
                        kind=kind,
                        count_stage=count_stage,
                    )
                    raise
            finally:
                if original_max is not None:
                    self._adapter._max_tokens = original_max
            latency = time.perf_counter() - started
            self.provider_requests += 1
            usage_after = self._adapter_usage()
            input_tokens, output_tokens, total_tokens = self._usage_delta(
                usage_before,
                usage_after,
            )
            upstream_provider_requests = self._request_delta(
                usage_before,
                usage_after,
            )
            if upstream_provider_requests is not None:
                self.upstream_provider_requests += upstream_provider_requests
            origin_provider_request = True
            if self.cache_policy != "none":
                self._write_cache(
                    cache_key,
                    prompt,
                    text,
                    role,
                    kind,
                    input_tokens,
                    output_tokens,
                    total_tokens,
                )
        empty = self._append_call(
            prompt=prompt,
            role=role,
            text=text,
            latency=latency,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            hit_cache=hit_cache,
            origin_provider_request=origin_provider_request,
            upstream_provider_requests=upstream_provider_requests,
            kind=kind,
            count_stage=count_stage,
        )
        if empty:
            raise EmptyCompletionError(f"Empty completion for role={role}.")
        return text

    def _append_call(
        self,
        *,
        prompt: str,
        role: str,
        text: str,
        latency: float,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        total_tokens: Optional[int],
        hit_cache: bool,
        origin_provider_request: bool,
        upstream_provider_requests: Optional[int],
        kind: str,
        count_stage: bool,
    ) -> bool:
        """Record one successful or failed logical completion attempt."""
        if kind == "stage" and count_stage:
            self.stage_calls += 1
        elif kind == "retry":
            self.parse_retries += 1
        elif kind == "tool":
            self.tool_rounds += 1
        empty = not str(text or "").strip()
        self.calls.append(
            CallRecord(
                role=role,
                prompt=prompt,
                output=text or "",
                prompt_chars=len(prompt),
                output_chars=len(text or ""),
                latency_seconds=latency,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                empty=empty,
                parse_ok=False,
                cached=hit_cache,
                origin_provider_request=origin_provider_request,
                upstream_provider_requests=upstream_provider_requests,
                total_tokens=total_tokens,
                tokens_unavailable=total_tokens is None,
                kind=kind,
                count_stage=count_stage,
            )
        )
        return empty

    def retry_parse(self, prompt: str, role: str) -> str:
        """Retry once with the configured larger max_tokens after a parse miss."""
        return self.complete(
            prompt,
            role=f"{role}_retry",
            count_stage=False,
            kind="retry",
            max_tokens=self.settings.parse_retry_max_tokens,
        )

    def _adapter_usage(self) -> Optional[dict]:
        """Snapshot PortBench adapter usage when the backend exposes it."""
        if self._adapter is None or not hasattr(self._adapter, "resource_usage"):
            return None
        return dict(self._adapter.resource_usage())

    def _usage_delta(
        self,
        before: Optional[dict],
        after: Optional[dict],
    ) -> tuple[Optional[int], Optional[int], Optional[int]]:
        """Return (input, output, total) token deltas. Unknown values are None."""
        if before is None or after is None:
            return None, None, None
        input_delta = int(after.get("input_tokens") or 0) - int(before.get("input_tokens") or 0)
        output_delta = int(after.get("output_tokens") or 0) - int(before.get("output_tokens") or 0)
        total_delta = int(after.get("token_exact") or 0) - int(before.get("token_exact") or 0)
        if total_delta <= 0:
            return None, None, None
        return input_delta or None, output_delta or None, total_delta

    @staticmethod
    def _request_delta(
        before: Optional[dict],
        after: Optional[dict],
    ) -> Optional[int]:
        """Return the provider-reported request delta, including retries."""
        if before is None or after is None:
            return None
        if "request_count" not in before or "request_count" not in after:
            return None
        return int(after["request_count"]) - int(before["request_count"])

    def _cache_key(self, prompt: str, max_tokens: int, role: str, kind: str) -> str:
        """Hash the full request fingerprint used for this completion."""
        payload = {
            "backend": self.settings.backend,
            "cache_policy": self.cache_policy,
            "cache_namespace": self.cache_namespace,
            "config_version": self.config_version,
            "config_fingerprint": self.config_fingerprint,
            "kind": kind,
            "max_tokens": max_tokens,
            "model": self.settings.model,
            "prompt": prompt,
            "prompt_version": self.prompt_version,
            "role": role,
            "system_prompt": self.settings.system_prompt,
            "temperature": self.settings.temperature,
            "tool_names": self.tool_names,
            "request_extra_body": self.settings.request_extra_body,
        }
        # Isolated runs never share completions across configurations.
        if self.cache_policy == "isolated":
            payload["config_id"] = self.config_id
            payload["repetition"] = self.repetition
        else:
            payload["repetition"] = self.repetition
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _read_cache(self, key: str) -> Optional[dict]:
        """Return a cached payload when the exact key exists."""
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "text" not in payload:
            return None
        return payload

    def _write_cache(
        self,
        key: str,
        prompt: str,
        text: str,
        role: str,
        kind: str,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        total_tokens: Optional[int],
    ) -> None:
        """Persist prompt, completion, and usage under the versioned cache key."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{key}.json"
        path.write_text(
            json.dumps(
                {
                    "model": self.settings.model,
                    "backend": self.settings.backend,
                    "config_version": self.config_version,
                    "config_fingerprint": self.config_fingerprint,
                    "prompt_version": self.prompt_version,
                    "cache_policy": self.cache_policy,
                    "cache_namespace": self.cache_namespace,
                    "config_id": self.config_id,
                    "repetition": self.repetition,
                    "role": role,
                    "kind": kind,
                    "prompt": prompt,
                    "text": text,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "origin_provider_request": True,
                    "seed_honored": self.seed_honored,
                },
                ensure_ascii=True,
            ),
            encoding="utf-8",
        )
