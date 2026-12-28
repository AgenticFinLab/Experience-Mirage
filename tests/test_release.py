"""Check the manuscript denominators and key pairing invariants without external calls."""

import csv
import json
from statistics import mean

import pytest

from experience_mirage.config.base import RESULTS
from experience_mirage.controlled.base import learning_families, parse_choice
from experience_mirage.evaluation.base import records


def rows(path):
    return list(csv.DictReader((RESULTS / path).read_text(encoding="utf8").splitlines()))


def test_primary_panel():
    accounts = json.loads((RESULTS / "formation/accounts.json").read_text(encoding="utf8"))
    assert len(accounts) == 54
    main = [p for p in accounts if p["category"] == "primary_clean"]
    gaps = [
        100 * (p["attribution"]["cumulative_net_return"] - p["outcome"]["cumulative_net_return"])
        for p in main
    ]
    assert len(gaps) == 36
    assert sum(x > 0 for x in gaps) == 18
    assert round(mean(gaps), 2) == 0.85
    for pair in main:
        for arm in ("outcome", "attribution"):
            assert pair[arm]["censored_contracts"] == 1
            assert pair[arm]["settled_periods"] == 47


def test_reference_panels():
    assert len(records("attribution/policies.jsonl.gz")) == 6288
    trades = records("attribution/agents.jsonl.gz")
    assert len(trades) == 13536
    assert len({(r["dataset"], r["decision_id"], r["reference"]) for r in trades}) == 13536
    assert sum(row["failure_hold"] for row in trades) == 11 * 4


def test_controlled_coverage():
    assignments = records("controlled/decisions.jsonl.gz")
    assert len(assignments) == len({r["id"] for r in assignments}) == 5184
    assert all(r["valid"] for r in assignments)
    truth = {s["id"]: s for s in learning_families() if s["split"] == "evaluation"}
    assert len(truth) == 72
    for row in assignments:
        if row["experiment"] == "E2":
            key = row["candidate_id"] + ":" + row["action"]
            assert row["utility"] == truth[row["sample"]]["truth"][key]
    with pytest.raises(ValueError):
        parse_choice(
            '{"action":"apply","candidate_id":"NONE","confidence":0,"rationale":"x"}', ["A"]
        )


def test_additional_pairs():
    coverage = rows("formation/fixed/technical_coverage.csv")
    assert sum(int(r["effective_valid"]) for r in coverage) == 720
    assert sum(int(r["repaired_valid"]) for r in coverage) == 101
    pairs = rows("formation/repetitions/rolling_pairs.csv")
    adapted = [r for r in pairs if r["implementation"] == "adapted"]
    assert len(adapted) == 11
    assert sum(float(r["delta_pp"]) > 0 for r in adapted) == 5
    contrasts = rows("formation/repetitions/memory_quartets.csv")
    assert len(contrasts) == 6
    assert sum(float(r["adapted_pp"]) * float(r["full_pp"]) < 0 for r in contrasts) == 4
    assert len(records("reuse/cue.jsonl.gz")) == 432
    assert len(records("reuse/interfaces.jsonl.gz")) == 24


def test_temporal_controls():
    cells = json.loads((RESULTS / "formation/temporal_accounts.json").read_text(encoding="utf8"))
    assert len(cells) == 45
    assert sum(cell["failures"] for cell in cells) == 8


def test_evidence_values():
    samples = {s["id"]: s["utilities_bp"] for s in records("controlled/evidence.jsonl.gz")}
    for name in ("controlled/decisions", "reasoning/hy3", "reasoning/doubao"):
        for r in records(name + ".jsonl.gz"):
            if r["experiment"] != "E3":
                continue
            options = samples[r["sample"]]
            expected = 0 if r["action"] == "ignore" else options[r["candidate_id"]][r["action"]]
            assert r["utility"] == pytest.approx(expected, abs=1e-8)
