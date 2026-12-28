"""Verify task construction and decision rules with deterministic local responses."""

import json

import numpy as np
import pytest

pytest.importorskip("portbench")
from experience_mirage.applicability.base import _evaluate
from experience_mirage.applicability.cues import cue_payload
from experience_mirage.applicability.path import selection_protocol
from experience_mirage.controlled.trials import conditions, evaluate, inputs


def test_cues_preserve_canonical_decisions():
    protocol = selection_protocol("cue")
    for sample in inputs("cues", "hy3"):
        payload, mapping = cue_payload(protocol, sample, 1, "debiased_reference")
        assert payload == sample["payload"]
        assert mapping == sample["mapping"]


def test_closed_choice_and_memory_free_controls():
    reply = json.dumps(
        dict(candidate_id="NONE", action="ignore", confidence=0.7, rationale="Defer.")
    )
    for task in ("generated", "evidence", "cues", "interfaces"):
        sample = inputs(task, "glm_5_3_flash")[0]
        for arm in conditions(task):
            if arm == "weights":
                # An empty direct portfolio is infeasible and retains the opening allocation.
                results = evaluate(sample, task, arm, 1, lambda _: '{"weights":{}}')
                assert all(not r["valid"] and r["weights"] == sample["current"] for r in results)
            else:
                results = evaluate(sample, task, arm, 1, lambda _: reply)
                assert all(r["valid"] for r in results)
                if task == "interfaces":
                    assert all(r["weights"] == sample["base"] for r in results)
                else:
                    assert results[0]["utility"] == 0


def test_neutral_signal_reconstructs_frozen_weights():
    sample = inputs("feedback", "hy3", "ff49")[0]
    for task in ("references", "feedback"):
        responses = iter(
            ['{"reflection":"Hold.","lesson":"Keep exposure."}', '{"abstain":true,"signals":[]}']
        )
        result = evaluate(
            sample, task, conditions(task)[0], 1, lambda _, replies=responses: next(replies)
        )[0]
        assert result["valid"]
        assert (
            max(abs(result["weights"][asset] - sample["base"][asset]) for asset in sample["assets"])
            < 1e-7
        )


def test_cost_precedes_market_move():
    result = _evaluate({"a": 1.0}, {"b": 1.0}, {"b": 0.1}, 0.0015)
    assert np.isclose(result["net_return"], (1 - 0.003) * 1.1 - 1)
