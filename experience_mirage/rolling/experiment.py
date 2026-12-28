"""Run a single independent account in a fresh output directory."""

from experience_mirage.config.base import CONFIGS, OUTPUT, load_settings

from .base import run_trajectory


def account(
    model,
    market,
    method,
    feedback,
    draw,
    implementation="adapted",
    months=48,
    backend="mock",
    start=None,
    end=None,
    output=None,
    selector="authentic",
):
    config = load_settings("rolling")
    if backend == "real":
        from os import environ

        spec = config["models"][model]
        for key in ("api_key_env", "api_base_env"):
            if not environ.get(spec[key]):
                raise ValueError(f"Set {spec[key]} before starting the account.")
    if implementation == "full" and method not in ("reflexion", "finmem", "mem0"):
        raise ValueError("Full-mechanism comparisons cover Reflexion, FinMem and Mem0.")
    stages = config["method_contracts"][method]["stage_calls_after_maturity"]
    if implementation == "full":
        stages = 3 + 2 * config["rolling"]["reflection_retry_limit"] if method == "reflexion" else 5
    # A new account has no mature episode at its first decision.
    cell = dict(
        dataset=market,
        model_id=model,
        draw=draw,
        method_id=method,
        arm="memory",
        feedback_mode=feedback,
        implementation=implementation,
        rebalance_dates=months,
        stage_calls_after_maturity=stages,
        expected_stage_calls=1 + (months - 1) * stages,
    )
    if implementation == "full" and method == "finmem":
        cell["expected_stage_calls"] = 2 * months
    if selector == "budget":
        cell.update(arm="budget_matched_no_memory", retrieval_selector="none")
    else:
        cell["retrieval_selector"] = selector
    temporal = load_settings("temporal")
    if method == temporal["method"] and start == temporal["start"] and end == temporal["end"]:
        # Both feedback channels are isolated in this window. The shuffle depends on its original key.
        cell["strict_feedback_channel"] = temporal["strict_feedback_channel"]
        cell["study_protocol_id"] = temporal["shuffle_keys"][model][market]
    if start and end:
        cell.update(evaluation_start=start, evaluation_end_exclusive=end)
    destination = (
        output
        or OUTPUT
        / "rolling"
        / backend
        / model
        / market
        / method
        / implementation
        / feedback
        / selector
        / str(start or config["windows"]["evaluation_start"])
        / f"draw-{draw}"
    )
    return run_trajectory(CONFIGS / "rolling.yaml", cell, destination, backend)
