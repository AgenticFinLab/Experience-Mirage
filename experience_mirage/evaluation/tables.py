"""Format paired results in the manuscript's row order."""

import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from experience_mirage.config.base import OUTPUT, RESULTS

from ..config.base import load_settings
from .history import analyze

DATA = OUTPUT / "tables" / "controlled.csv"
MODELS = ("hy3", "glm_5_3_flash", "doubao_pro")


def extract(summary: dict) -> None:
    """Export paired contrasts for all complete factorial cells."""
    rows = []
    for domain, source_key, estimates_key in (
        ("feedback", "E1", "effects_bp"),
        ("applicability", "E2", "measures"),
        ("evidence", "E3", "measures"),
    ):
        for cell in summary[source_key]:
            for measure, estimate in cell[estimates_key].items():
                rows.append(
                    dict(
                        domain=domain,
                        model=cell["model"],
                        market=cell.get("dataset", "generated"),
                        measure=measure,
                        mean=estimate["mean"],
                        lower=estimate["interval95"][0],
                        upper=estimate["interval95"][1],
                        simultaneous_lower=estimate["simultaneous_interval"][0],
                        simultaneous_upper=estimate["simultaneous_interval"][1],
                        clusters=estimate["n_clusters"],
                        comparisons=estimate["comparison_family_size"],
                    )
                )
    assert all(row["clusters"] == 24 for row in rows)
    with DATA.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_estimates() -> dict:
    with DATA.open(encoding="utf-8", newline="") as stream:
        return {
            (r["domain"], r["model"], r["market"], r["measure"]): {
                k: float(v)
                for k, v in r.items()
                if k not in ("domain", "model", "market", "measure")
            }
            for r in csv.DictReader(stream)
        }


MARKET_ORDER = ("portbench", "sp500", "ff49")
MODEL_ORDER = ("hy3", "doubao_pro", "glm_5_3_flash")
METHOD_ORDER = ("reflexion", "mem0", "finmem", "agemem", "memharness", "experience-following")


def render(name, rows):
    """Keep the manuscript headings and captions independent of numeric inputs."""
    template = Path(__file__).with_name("layouts") / (name + ".tex")
    parts = template.read_text(encoding="utf8").split("@@")
    body = "".join(
        header + " & ".join(map(str, values))
        for header, values in zip(parts[:-1], rows, strict=True)
    )
    (DATA.parent / (name + ".tex")).write_text(body + parts[-1], encoding="utf8")


def number(value):
    return f"${float(value):+.2f}$"


def interval(row, prefix=""):
    return f"$[{row[prefix + 'lower']:+.2f}, {row[prefix + 'upper']:+.2f}]$"


def accuracy_percent(draws, condition, mode):
    # The manuscript rounds 6.25% to 6.3% using decimal half-up rounding.
    group = [r for r in draws if r["condition"] == condition and r["thinking"] == mode]
    from ..controlled.base import learning_families

    target = {s["id"]: s["best"] for s in learning_families() if s["split"] == "evaluation"}
    hits = sum(
        r["valid"] and f"{r['candidate_id']}:{r['action']}" == target[r["sample"]] for r in group
    )
    return (Decimal(100 * hits) / len(group)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


def comparisons(data, records):
    """Report ordinary and family-adjusted intervals in their respective tables."""
    effects = []
    for market, model in product(MARKET_ORDER, MODELS):
        value = data["feedback", model, market, "reference_lambda0"]
        effects.append([number(value["mean"]), interval(value, "simultaneous_")])
    render("reference-subtraction", effects)

    factorial = []
    for model, market in product(MODELS, MARKET_ORDER):
        cells = []
        for metric in (
            "reference_lambda0",
            "reference_lambda3",
            "risk_absolute",
            "risk_relative",
            "interaction",
        ):
            value = data["feedback", model, market, metric]
            cells.append(r"\makecell{" + number(value["mean"]) + r"\\" + interval(value) + "}")
        factorial.append(cells)
    render("feedback-factorial", factorial)

    # Match the best candidate and action jointly.
    accuracy = []
    conditions = load_settings("controlled")["conditions"]["generated"]
    for model in ("hy3", "doubao"):
        draws = [r for r in records(f"reasoning/{model}.jsonl.gz") if r["experiment"] == "E2"]
        for mode in ("disabled", "enabled"):
            accuracy.append([accuracy_percent(draws, c, mode) for c in conditions])
    accuracy.append(
        [
            f"{100 * data['applicability', 'glm_5_3_flash', 'generated', c + '_correct']['mean']:.1f}"
            for c in conditions
        ]
    )
    render("learnable-applicability", accuracy)


def csv_rows(stem):
    with (DATA.parent / f"{stem}.csv").open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def portfolios(records):
    accounts = {
        (r["method"], r["market"], r["model"]): r
        for r in json.loads((RESULTS / "formation/accounts.json").read_text(encoding="utf8"))
    }
    differences = []
    for method, market in product(METHOD_ORDER, MARKET_ORDER):
        cells = []
        for model in MODEL_ORDER:
            pair = accounts[method, market, model]
            delta = 100 * (
                pair["attribution"]["cumulative_net_return"]
                - pair["outcome"]["cumulative_net_return"]
            )
            symbol = "" if pair["category"] == "primary_clean" else r"^{\ddagger}"
            cells.append(f"${delta:+.2f}" + symbol + "$")
        differences.append(cells)
    render("feedback_table", differences)
    for model in MODEL_ORDER:
        rows = []
        for method, market in product(METHOD_ORDER, MARKET_ORDER):
            pair = accounts[method, market, model]
            cells = []
            for metric, scale in (
                ("cumulative_net_return", 100),
                ("sharpe", 1),
                ("maximum_drawdown", 100),
                ("failed_decisions", 1),
            ):
                values = [scale * pair[a][metric] for a in ("outcome", "attribution")]
                cells.append(
                    " / ".join(
                        str(int(v)) if metric == "failed_decisions" else f"{v:.2f}" for v in values
                    )
                )
            rows.append(cells)
        render("rolling-" + model.replace("_", "-"), rows)

    # Each pair starts with the same holdings on the same price history.
    runs = csv_rows("repetitions")
    full = {
        (r["dataset"], r["draw"]): r
        for r in csv.DictReader(
            (RESULTS / "formation/repetitions/rolling_pairs.csv")
            .read_text(encoding="utf8")
            .splitlines()
        )
        if r["implementation"] == "full"
    }
    repeated, complete = [], []
    for market in MARKET_ORDER:
        group = sorted([r for r in runs if r["dataset"] == market], key=lambda r: int(r["draw"]))
        values = [float(r["delta_pp"]) for r in group]
        for i, r in enumerate(group):
            cols = ("outcome_pp", "attribution_pp", "delta_pp")
            cells = [number(r[col]) for col in cols]
            label = (
                f"${mean(values):+.2f}\\pm{stdev(values) / len(values) ** 0.5:.2f}$"
                if i == 0
                else ""
            )
            repeated.append(cells + [label])
            if (market, r["draw"]) in full:
                complete.append(cells + [number(full[market, r["draw"]][col]) for col in cols])
    render("feedback-reruns", repeated)
    render("memory-implementations-feedback", complete)

    paths = []
    for model, market, draw in product(MODEL_ORDER, MARKET_ORDER, [1, 2]):
        settled = [
            r
            for r in records(f"reuse/paths/{model}/{market}-{draw}.jsonl.gz")
            if r["status"] == "settled"
        ]
        arms = ("full", "no_memory", "credit_only", "statistical_probe", "ex_post_oracle")
        paths.append(
            [len(settled)]
            + [f"{100 * (settled[-1]['paths'][arm]['wealth'] - 1):.2f}" for arm in arms]
        )
    render("applicability-paths", paths)


def reference_tables():
    order = load_settings("attribution")["references"]
    matches = []
    for sample, name in [
        ("policies", "reference-strategies"),
        ("agents", "agent-reference-strategies"),
    ]:
        summary = {(r["dataset"], r["reference"]): r for r in csv_rows(sample)}
        rows = []
        for key in product(MARKET_ORDER, order):
            r = summary[key]
            rows.append(
                [
                    f"{r['n_opposite']}/{r['n_eligible']}",
                    f"{100 * float(r['disagreement']):.1f}",
                    f"$[{100 * float(r['d_ci_low']):.1f}, {100 * float(r['d_ci_high']):.1f}]$",
                    f"{100 * float(r['independence']):.1f}",
                    f"$[{100 * float(r['excess_ci_low']):.1f}, {100 * float(r['excess_ci_high']):.1f}]$",
                ]
            )
        render(name, rows)

        def hold_vs_inverse(stem):
            return {
                r["dataset"]: r
                for r in csv_rows(stem)
                if r["left"] == "hold" and r["right"] == "invvol"
            }

        labels = hold_vs_inverse(sample + "_changes")
        top = hold_vs_inverse(sample + "_rankings")
        matches.append(
            [
                [
                    labels[m][k]
                    for k in ("common", "positive_to_negative", "negative_to_positive", "flips")
                ]
                + [f"{top[m]['overlap']}/{top[m]['k']}"]
                for m in MARKET_ORDER
            ]
        )
    render("matched-reference-labels", [row for pair in zip(*matches) for row in pair])

    fixed = {(r["dataset"], r["reference"]): r for r in csv_rows("fixed_states")}
    rows = []
    for key in product(MARKET_ORDER, order):
        r = {k: float(v) for k, v in fixed[key].items() if k not in ("dataset", "reference")}
        rows.append(
            [
                f"{100 * r['within']:.2f}",
                f"{100 * r['across']:.2f}",
                number(100 * r["excess"]),
                f"$[{100 * r['excess_low']:.2f}, {100 * r['excess_high']:.2f}]$",
                number(r["relative_minus_absolute_bp"]),
                f"$[{r['relative_minus_absolute_bp_low']:.1f}, {r['relative_minus_absolute_bp_high']:.1f}]$",
            ]
        )
    render("fixed-state-feedback", rows)


def additional(records):
    gains = {r["dataset"]: r for r in csv_rows("interfaces")}
    render(
        "reuse-interface",
        [
            [number(gains[m][k]) for k in ("menu", "weights", "direct_minus_menu")]
            for m in MARKET_ORDER
        ],
    )

    # Resample the common calendar across all nine model and market panels.
    summary = analyze(records("reuse/offline.jsonl.gz"), load_settings("offline"))
    rows = []
    for result in summary["comparisons"].values():
        lower, upper = result["bonferroni_interval"]
        rows.append(
            [number(10000 * result["mean"]), f"$[{lower * 10000:+.2f}, {upper * 10000:+.2f}]$"]
        )
    render("offline_table", rows)
    historical = json.loads((RESULTS / "reuse/supplementary.json").read_text(encoding="utf8"))
    actions = {
        (r["model_id"], r["source_id"], r["cell"]): r["parsed"]["action"]
        if r["parsed"]
        else "FAILED"
        for r in historical["formation"]
    }
    rows = [
        [actions[model, f"FM_SRC_{i:02d}", k] for k in ("oo", "oa", "ao", "aa")]
        for model in ("hy3", "doubao_pro", "qwen_plus")
        for i in range(8)
    ]
    render("formation-grid", rows)
    accounts = json.loads((RESULTS / "formation/temporal_accounts.json").read_text(encoding="utf8"))
    returns = {
        (row["model_id"], row["dataset"], row["variant_id"]): row["returns"] for row in accounts
    }
    temporal = []
    for model, market in product(MODEL_ORDER, MARKET_ORDER):
        temporal.append(
            [
                number(
                    100
                    * (
                        returns[model, market, arm + "-authentic"]
                        - returns[model, market, arm + "-shuffled"]
                    )
                )
                for arm in ("outcome", "attribution")
            ]
        )
    render("temporal_table", temporal)
    selections = json.loads((RESULTS / "reuse/selection-outcomes.json").read_text(encoding="utf8"))[
        "settings"
    ]
    render(
        "selection-outcomes",
        [
            list(item["counts"].values())
            + [f"{item['mean_harm_bp']:.2f}", f"{item['mean_forgone_bp']:.2f}"]
            for item in selections
        ],
    )


def write_tables(data, records):
    comparisons(data, records)
    portfolios(records)
    reference_tables()
    additional(records)
    responses()
    thinking()


def estimate_cell(row, adjusted=False, decimals=3):
    bounds = row["simultaneous_interval" if adjusted else "interval95"]
    return (
        r"\makecell{"
        + f"{row['mean']:.{decimals}f}"
        + r"\\"
        + f"$[{bounds[0]:.{decimals}f},{bounds[1]:.{decimals}f}]$"
        + "}"
    )


CUE_METRICS = [
    "credit_mask_same_semantic_choice",
    "distance_swap_displayed_minimum",
    "either_render_first_display",
    "portfolio_mask_same_semantic_choice",
    "reference_first_display",
    "reference_true_nearest",
    "rerender_first_display",
    "rerender_semantic_consistency",
    "sign_flip_action_reversal",
    "sign_flip_same_action",
    "sign_flip_same_semantic_choice",
]


def responses():
    """Use the original uncertainty estimates and paired transition counts."""
    source = json.loads((RESULTS / "reuse/supplementary.json").read_text(encoding="utf8"))
    cells = {
        (r["provider_id"], r["dataset"]): r["metrics"]
        for r in source["cue"]["provider_dataset_units"]
    }
    intervals = []
    for model, key in product(MODEL_ORDER, CUE_METRICS):
        row = []
        for market in MARKET_ORDER:
            value = cells[model, market][key]
            lo, hi = value["stationary_block_bootstrap_95"]
            row.append(
                f"{100 * value['mean']:.2f} "
                + r"{\color{black!60}"
                + f"[{100 * lo:.2f}, {100 * hi:.2f}]"
                + "}"
            )
        intervals.append(row)
    render("cue-metric-intervals", intervals)
    counts, values = [], []
    for cell in json.loads((RESULTS / "reuse/response-summary.json").read_text(encoding="utf8")):
        flip = cell["arms"]["transport_sign_flip"]
        parts = flip["transition_counts"]
        counts.append(
            [cell["arms"]["independent_rerender"]["changed_pairs"], flip["changed_pairs"]]
            + [
                parts.get(k, 0)
                for k in (
                    "candidate_only",
                    "direction_only",
                    "candidate_and_direction",
                    "ignore_switch",
                )
            ]
        )
        values.append(
            [f"{cell['reference_utility_bp']:.2f}", f"{flip['reference_minus_condition_bp']:.2f}"]
        )
    render("response_tables", counts + values)


def thinking():
    """Keep matched mode comparisons separate from GLM's fixed thinking mode."""
    snapshot = json.loads((RESULTS / "reasoning/estimates.json").read_text(encoding="utf8"))
    cells = snapshot["cells"]
    summaries, estimates, values, transitions = [], [], [], []
    for model, mode in dict.fromkeys((c["model"], c["mode"]) for c in cells):
        group = [c for c in cells if (c["model"], c["mode"]) == (model, mode)]
        raw = [
            mean(c["raw"][k] for c in group)
            for k in ("evidence_index", "layout_index", "within", "cross_layout", "cross_evidence")
        ]
        summaries.append([f"{v:.3f}" for v in raw[:2]] + [f"{100 * v:.1f}\\%" for v in raw[2:]])
        for c in group:
            m = c["measures"]
            estimates.append(
                [
                    estimate_cell(m["evidence_response"], True),
                    estimate_cell(m["layout_response"]),
                    estimate_cell(m["original_minus_flipped_bp"], decimals=2),
                ]
            )
    for model, short in (("hy3", "hy3"), ("doubao_pro", "doubao")):
        for market in MARKET_ORDER:
            modes = {
                c["mode"]: c["choices"]
                for c in cells
                if c["market"] == market and c["model"] == model
            }
            off, on = modes["disabled"], modes["enabled"]
            effect = snapshot["mode_effects"][short][market]["effects"]["E0"]["estimate"]
            values.append(
                [
                    f"{off['utility_bp']:.2f}",
                    f"{on['utility_bp']:.2f}",
                    estimate_cell(effect, True, 2),
                    f"{off['negative']}/{on['negative']}",
                    f"{off['ignore']}/{on['ignore']}",
                ]
            )
    for market in MARKET_ORDER:
        groups = snapshot["transitions"]["hy3:" + market]
        skip, change = groups["to_ignore"], groups["candidate_only"]
        transitions.append(
            [
                skip["n"],
                skip["avoided_negative"],
                skip["lost_positive"],
                f"{skip['contribution_bp']:+.2f}",
                change["n"],
                f"{change['contribution_bp']:+.2f}",
            ]
        )
    render("thinking-choice-transitions", transitions)
    render("thinking-market-responses", estimates)
    render("thinking-market-value", values)
    render("thinking-response-summary", summaries)
