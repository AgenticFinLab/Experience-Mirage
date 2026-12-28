"""Factories and role metadata for reproduced memory methods."""

from __future__ import annotations

from typing import Callable

from .agemem import AgeMemMemory
from .base import MemoryMethod
from .experience_following import ExperienceFollowingMemory
from .finmem import FinMemSystem
from .mem0 import Mem0Memory
from .memharness import MemHarnessMemory
from .reflexion import ReflexionMemory

METHOD_FACTORIES: dict[str, Callable[[], MemoryMethod]] = {
    "reflexion": ReflexionMemory,
    "mem0": Mem0Memory,
    "memharness": MemHarnessMemory,
    "experience-following": ExperienceFollowingMemory,
    "agemem": AgeMemMemory,
    "finmem": FinMemSystem,
}

MECHANISM_METHODS = (
    "reflexion",
    "mem0",
    "memharness",
    "experience-following",
    "agemem",
    "finmem",
)

FULL_SYSTEM_METHODS = ("memharness", "finmem")


def build_method(method_id: str) -> MemoryMethod:
    """Construct one registered reproduction adapter."""
    try:
        factory = METHOD_FACTORIES[method_id]
    except KeyError as error:
        raise KeyError(f"unknown memory method: {method_id}") from error
    return factory()
