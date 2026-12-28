"""Recompute contrasts from released decisions, preserving the unit of pairing."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml

from experience_mirage.attribution.base import summarize_market
from experience_mirage.attribution.sensitivity import sensitivity
from experience_mirage.config.base import CONFIGS, OUTPUT, RESULTS

from .contrasts import e1_summary, e2_summary, e3_summary, estimate
from .tables import extract, read_estimates, write_tables

TABLES = OUTPUT / "tables"


def records(path: str | Path) -> list[dict]:
    """Keep the original record order for seeded family resampling."""
    with gzip.open(RESULTS / path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def report(name, rows):
    pd.DataFrame(rows).to_csv(TABLES / f"{name}.csv", index=False)


def historical():
    """Keep all dates in the resampling frame, including dates below threshold."""
    config = yaml.safe_load((CONFIGS / "attribution.yaml").read_text(encoding="utf8"))
    for bank in ("policies", "agents"):
        trades = records(f"attribution/{bank}.jsonl.gz")
        summaries, changes, ranks = [], [], []
        for market, analysis in config["markets"].items():
            subset = [row for row in trades if row["dataset"] == market]
            rates, paired, overlap = summarize_market(subset, config, analysis)
            summaries.extend(rates)
            changes.extend(paired)
            ranks.extend(overlap)
        report(bank, summaries)
        report(f"{bank}_changes", changes)
        report(f"{bank}_rankings", ranks)

        # Reprice the same actions for all nine cost and threshold combinations.
        if bank == "agents":
            settings = yaml.safe_load((CONFIGS / "sensitivity.yaml").read_text(encoding="utf8"))
            overall, by_method = sensitivity(pd.DataFrame(trades), settings)
            report("fees_and_thresholds", overall)
            report("by_method", by_method)


def controlled():
    """Resample identical months or generated families within each contrast."""
    groups = defaultdict(list)
    for row in records("controlled/decisions.jsonl.gz"):
        groups[row["experiment"]].append(row)
    summary = {
        "E1": e1_summary(groups["E1"]),
        "E2": e2_summary(groups["E2"]),
        "E3": e3_summary(groups["E3"]),
    }
    extract(summary)
    write_tables(read_estimates(), records)


def rolling():
    """Separate clean pairs from the two mixed-feedback sensitivity methods."""
    pairs = []
    for pair in json.loads((RESULTS / "formation/accounts.json").read_text(encoding="utf8")):
        entry = {k: pair[k] for k in ("market", "model", "method", "category")}
        for arm in ("outcome", "attribution"):
            entry[arm + "_pp"] = 100 * pair[arm]["cumulative_net_return"]
            entry[arm + "_failures"] = pair[arm]["failed_decisions"]
        entry["delta_pp"] = entry["attribution_pp"] - entry["outcome_pp"]
        pairs.append(entry)
    report("rolling", pairs)

    # Each rerun starts with empty memory. Pair by draw before comparing implementations.
    runs = pd.read_csv(RESULTS / "formation/repetitions/rolling_pairs.csv")
    runs["delta_pp"] = runs.attribution_pp - runs.outcome_pp
    repeated = runs.loc[runs.implementation == "adapted"]
    report("repetitions", repeated)
    quartet = runs.pivot(
        index=["method", "dataset", "draw"], columns="implementation", values="delta_pp"
    ).dropna()
    quartet["full_minus_adapted_pp"] = quartet.full - quartet.adapted
    report("implementations", quartet.reset_index())


def fixed_states():
    """Test feedback effects against independent regeneration in the same state."""
    observations = pd.read_csv(
        RESULTS / "formation/fixed/paired_targets.csv", float_precision="round_trip"
    )
    rows = []
    for (market, reference), group in observations.groupby(["dataset", "reference"]):
        entry = {
            "dataset": market,
            "reference": reference,
            "within": group.within.mean(),
            "across": group.across.mean(),
        }
        for metric in ("excess", "relative_minus_absolute_bp"):
            # Multiplicity covers the twelve market and reference combinations.
            stats = estimate(dict(zip(group.date, group[metric])), 2026100511, 12)
            entry[metric] = stats["mean"]
            entry[metric + "_low"], entry[metric + "_high"] = stats["simultaneous_interval"]
        rows.append(entry)
    report("fixed_states", rows)


def reuse():
    """Compute interface-specific gains against their own memory-free controls."""
    decisions = pd.read_csv(RESULTS / "reuse/interface_decisions.csv")
    grid = decisions.pivot(
        index=["dataset", "date", "repeat", "interface"], columns="memory", values="net_return"
    )
    if grid.isna().any().any():
        raise ValueError("Incomplete interface pairing")
    gains = (10000 * (grid[True] - grid[False])).unstack("interface")
    gains["direct_minus_menu"] = gains.weights - gains.menu
    report("interfaces", gains.groupby(level="dataset").mean().reset_index())

    path_rows = []
    for path in sorted((RESULTS / "reuse/paths").glob("*/*.jsonl.gz")):
        market, draw = path.name.split(".")[0].rsplit("-", 1)
        months = [r for r in records(path) if r["status"] == "settled"]
        paths = months[-1]["paths"]
        path_rows.append(
            dict(
                model=path.parent.name,
                dataset=market,
                draw=draw,
                settled=len(months),
                full_minus_no_memory_pp=100
                * (paths["full"]["wealth"] - paths["no_memory"]["wealth"]),
                oracle_minus_full_pp=100
                * (paths["ex_post_oracle"]["wealth"] - paths["full"]["wealth"]),
            )
        )
    report("paths", path_rows)

    # Thinking effects compare the same task, layout and repetition across modes.
    rows = records("reasoning/hy3.jsonl.gz") + records("reasoning/doubao.jsonl.gz")
    frame = pd.DataFrame(rows)
    groups = ["model", "experiment", "dataset", "condition", "thinking"]
    summary = frame.groupby(groups, dropna=False).agg(
        n=("valid", "size"),
        valid=("valid", "sum"),
        utility=("utility", "mean"),
        regret=("regret", "mean"),
    )
    report("reasoning", summary.reset_index())
    choices = []
    for unit in records("reuse/cue.jsonl.gz"):
        baseline = unit["calls"]["debiased_reference"]["choice"]
        for arm, result in unit["calls"].items():
            choices.append(
                dict(
                    model=unit["model"],
                    market=unit["dataset"],
                    arm=arm,
                    changed=any(
                        result["choice"].get(key) != baseline.get(key)
                        for key in ("canonical_id", "action")
                    ),
                )
            )
    rates = (
        pd.DataFrame(choices)
        .groupby(["model", "market", "arm"])
        .changed.agg(["size", "sum", "mean"])
    )
    report("cue_changes", rates.reset_index())


def reproduce():
    """Run the offline analyses and format the manuscript tables."""
    TABLES.mkdir(parents=True, exist_ok=True)
    for analysis in (historical, rolling, fixed_states, reuse, controlled):
        analysis()
