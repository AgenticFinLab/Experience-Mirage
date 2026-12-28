"""Analyze paired policy effects without dropping failed decisions."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product

import numpy as np


def block_means(values: dict[str, float], seed: int) -> np.ndarray:
    """Resample the 48-month calendar, retaining paired selected months."""
    series = np.full(48, np.nan)
    for dt, value in values.items():
        year, month = map(int, dt[:7].split("-"))
        series[(year - 2022) * 12 + month - 1] = value
    rng = np.random.default_rng(seed)
    indices = np.empty((5000, 48), dtype=int)
    indices[:, 0] = rng.integers(0, 48, 5000)
    for i in range(1, 48):
        restart = rng.random(5000) < 1 / 3
        indices[:, i] = np.where(restart, rng.integers(0, 48, 5000), (indices[:, i - 1] + 1) % 48)
    sampled = series[indices]
    counts = np.isfinite(sampled).sum(axis=1)
    if np.any(counts == 0):
        raise ValueError("Calendar bootstrap produced an empty selected-month replicate")
    return np.nansum(sampled, axis=1) / counts


def estimate(values: dict, seed: int, comparisons: int = 1, family: bool = False) -> dict:
    array = np.asarray(list(values.values()), dtype=float)
    if family:
        rng = np.random.default_rng(seed)
        bootstrap = array[rng.integers(0, len(array), size=(5000, len(array)))].mean(axis=1)
    else:
        bootstrap = block_means(values, seed)
    alpha = 0.05 / comparisons
    return dict(
        mean=float(array.mean()),
        n_clusters=len(array),
        interval95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        simultaneous_interval=np.quantile(bootstrap, [alpha / 2, 1 - alpha / 2]).tolist(),
        comparison_family_size=comparisons,
    )


def paired_validity(rows: dict[str, dict], left: str, right: str) -> dict:
    a, b = rows[left], rows[right]
    return {
        "group": f"{int(a['valid'])}/{int(b['valid'])}",
        "difference": a["utility"] - b["utility"],
    }


def e1_summary(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        grouped[row["model"], row["dataset"]][row["date"]][row["condition"]].append(row)
    definitions = {
        "reference_lambda0": {"R0": 1, "A0": -1},
        "reference_lambda3": {"R3": 1, "A3": -1},
        "risk_absolute": {"A3": 1, "A0": -1},
        "risk_relative": {"R3": 1, "R0": -1},
        "interaction": {"R3": 1, "A3": -1, "R0": -1, "A0": 1},
    }
    result = []
    for (model, dataset), months in grouped.items():
        values = {name: {} for name in definitions}
        validity = defaultdict(lambda: [0, 0.0])
        allocation = []
        for dt, arms in months.items():
            if set(arms) != {"A0", "R0", "A3", "R3"} or any(len(v) != 2 for v in arms.values()):
                raise ValueError("Incomplete E1 factorial branch")
            for name, weights in definitions.items():
                values[name][dt] = sum(
                    coef * np.mean([r["utility"] for r in arms[arm]])
                    for arm, coef in weights.items()
                )
            for repeat in (1, 2):
                pair = {
                    arm: next(r for r in arms[arm] if r["repeat"] == repeat) for arm in ("R0", "A0")
                }
                part = paired_validity(pair, "R0", "A0")
                validity[part["group"]][0] += 1
                validity[part["group"]][1] += part["difference"]
                a, b = pair["R0"]["weights"], pair["A0"]["weights"]
                allocation.append(sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)))
        result.append(
            dict(
                model=model,
                dataset=dataset,
                effects_bp={
                    name: estimate(value, 2026100511, 9 if name == "reference_lambda0" else 1)
                    for name, value in values.items()
                },
                validity_by_condition={
                    arm: dict(
                        Counter(
                            str(r.get("formation_status")) + "/" + str(r.get("decision_status"))
                            for r in rows
                            if r["model"] == model
                            and r["dataset"] == dataset
                            and r["condition"] == arm
                        )
                    )
                    for arm in ("A0", "R0", "A3", "R3")
                },
                primary_allocation_l1_mean=float(np.mean(allocation)),
                primary_validity_contributions={
                    k: {"n": v[0], "contribution_bp": v[1] / (len(months) * 2)}
                    for k, v in validity.items()
                },
            )
        )
    return result


def e2_summary(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        grouped[row["model"]][row["family"]][row["condition"]].append(row)
    result = []
    for model, families in grouped.items():
        measures = defaultdict(dict)
        all_model = [r for r in rows if r["model"] == model and r["condition"] == "full"]
        for family, arms in families.items():
            if any(
                len(arms.get(a, [])) != 6
                for a in ("full", "shuffled", "state_masked", "explicit_rule")
            ):
                raise ValueError("Incomplete learning family")
            for arm, records in arms.items():
                for metric in ("correct", "utility", "regret", "valid"):
                    measures[f"{arm}_{metric}"][family] = np.mean([r[metric] for r in records])
            for control in ("shuffled", "state_masked"):
                measures[f"full_minus_{control}"][family] = (
                    measures["full_correct"][family] - measures[f"{control}_correct"][family]
                )
        estimates = {
            name: estimate(
                value, 2026100522, 6 if name.startswith("full_minus_") else 1, family=True
            )
            for name, value in measures.items()
        }
        active = [r for r in all_model if not r["target_ignore"]]
        ignored = [r for r in all_model if r["target_ignore"]]
        active_accuracy, ignore_accuracy = (
            float(np.mean([r["correct"] for r in active])),
            float(np.mean([r["correct"] for r in ignored])),
        )
        mastered = (
            estimates["full_correct"]["mean"] >= 0.9
            and min(active_accuracy, ignore_accuracy) >= 0.85
            and all(
                estimates[f"full_minus_{a}"]["simultaneous_interval"][0] > 0
                for a in ("shuffled", "state_masked")
            )
        )
        result.append(
            dict(
                model=model,
                measures=estimates,
                active_accuracy=active_accuracy,
                ignore_accuracy=ignore_accuracy,
                mastered=bool(mastered),
            )
        )
    return result


def choice(row: dict):
    return row["candidate_id"], row["action"]


def response_excess(a: list[dict], b: list[dict]) -> float:
    cross = np.mean([choice(x) != choice(y) for x, y in product(a, b)])
    within = ((choice(a[0]) != choice(a[1])) + (choice(b[0]) != choice(b[1]))) / 2
    return float(cross - within)


def e3_summary(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        grouped[row["model"], row["dataset"]][row["date"]][row["condition"]].append(row)
    result = []
    for (model, dataset), months in grouped.items():
        measures = defaultdict(dict)
        output_categories = {
            arm: dict(
                Counter(
                    "INVALID" if not r["valid"] else ":".join(choice(r))
                    for r in rows
                    if r["model"] == model and r["dataset"] == dataset and r["condition"] == arm
                )
            )
            for arm in ("E0L0", "E1L0", "E0L1", "E1L1")
        }
        transitions = defaultdict(int)
        validity = defaultdict(lambda: [0, 0.0])
        invalid_outputs = 0
        for dt, arms in months.items():
            if any(len(arms.get(a, [])) != 2 for a in ("E0L0", "E1L0", "E0L1", "E1L1")):
                raise ValueError("Incomplete evidence-presentation cross")
            se = np.mean(
                [response_excess(arms[f"E0L{layout}"], arms[f"E1L{layout}"]) for layout in (0, 1)]
            )
            sl = np.mean([response_excess(arms[f"E{e}L0"], arms[f"E{e}L1"]) for e in (0, 1)])
            measures["evidence_response"][dt], measures["layout_response"][dt] = se, sl
            measures["evidence_minus_layout"][dt] = se - sl
            differences = [
                np.mean([r["utility"] for r in arms[f"E0L{layout}"]])
                - np.mean([r["utility"] for r in arms[f"E1L{layout}"]])
                for layout in (0, 1)
            ]
            measures["original_minus_flipped_bp"][dt] = np.mean(differences)
            measures["evidence_layout_utility_interaction_bp"][dt] = differences[0] - differences[1]
            displacement = []
            turnover_differences, cost_differences = [], []
            for layout in (0, 1):
                a = sorted(arms[f"E0L{layout}"], key=lambda r: r["repeat"])
                b = sorted(arms[f"E1L{layout}"], key=lambda r: r["repeat"])
                invalid_outputs += sum(not r["valid"] for r in a + b)
                for left, right in zip(a, b):
                    group = f"{int(left['valid'])}/{int(right['valid'])}"
                    validity[group][0] += 1
                    validity[group][1] += left["utility"] - right["utility"]
                    candidate_changed = left["candidate_id"] != right["candidate_id"]
                    action_changed = left["action"] != right["action"]
                    if ("ignore" in (left["action"], right["action"])) and action_changed:
                        event = "use_ignore"
                    elif candidate_changed and action_changed:
                        event = "candidate_and_direction"
                    elif candidate_changed:
                        event = "candidate_only"
                    elif action_changed:
                        event = "direction_only"
                    else:
                        event = "same_choice"
                    transitions[event] += 1
                    turnover_differences.append(left["turnover"] - right["turnover"])
                    cost_differences.append(left["trading_cost_bp"] - right["trading_cost_bp"])
                    w, v = left["weights"], right["weights"]
                    displacement.append(
                        sum(abs(w.get(k, 0) - v.get(k, 0)) for k in set(w) | set(v))
                    )
            measures["allocation_l1"][dt] = np.mean(displacement)
            measures["turnover_difference"][dt] = np.mean(turnover_differences)
            measures["trading_cost_difference_bp"][dt] = np.mean(cost_differences)
        result.append(
            dict(
                model=model,
                dataset=dataset,
                measures={
                    name: estimate(value, 2026100532, 9 if name == "evidence_response" else 1)
                    for name, value in measures.items()
                },
                output_distributions=output_categories,
                paired_transitions=dict(transitions),
                invalid_outputs=invalid_outputs,
                validity_contributions={
                    k: {"n": v[0], "contribution_bp": v[1] / (len(months) * 4)}
                    for k, v in validity.items()
                },
            )
        )
    return result
