"""Parse structured JSON without silent default values."""

from __future__ import annotations

import json
import re
from typing import Any

_VALID_DIRECTIONS = {"buy", "hold", "sell"}


class SignalParseError(ValueError):
    """Raised when the model output is empty, truncated, or invalid."""


def extract_json_object(text: str) -> dict[str, Any]:
    """
    Extract the first JSON object from a model reply.

    Raises SignalParseError on empty text or invalid JSON.
    """
    if text is None or not str(text).strip():
        raise SignalParseError("Empty model output.")
    stripped = str(text).strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            raise SignalParseError("JSON root is a list, not an object.")
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if not match:
        raise SignalParseError("No JSON object in model output.")
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise SignalParseError(f"Invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SignalParseError("JSON root is not an object.")
    return parsed


def extract_json_value(text: str) -> Any:
    """Extract a JSON object or array from text."""
    if text is None or not str(text).strip():
        raise SignalParseError("Empty model output.")
    stripped = str(text).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    match = re.search(r"[\[\{].*[\]\}]", stripped, flags=re.DOTALL)
    if not match:
        raise SignalParseError("No JSON value in model output.")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise SignalParseError(f"Invalid JSON: {exc}") from exc
