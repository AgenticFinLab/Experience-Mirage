"""Execute one intervention. Each request is opt-in and measurements are written locally."""

import argparse
import json
from itertools import islice
from pathlib import Path

from ..applicability.path import replay_path
from ..config.base import OUTPUT, load_settings
from ..llm.completion import Completion
from .trials import conditions, evaluate, inputs, settlement


def main(tasks, reasoning=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tasks, required=True)
    parser.add_argument("--model", choices=load_settings("controlled")["modes"], required=True)
    parser.add_argument("--market", choices=load_settings("rolling")["datasets"])
    parser.add_argument("--draw", type=int, choices=(1, 2))
    parser.add_argument("--condition")
    parser.add_argument("--limit", type=int, help="Number of target states to process.")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--real",
        action="store_true",
        help="Send paid requests. Otherwise only enumerate the design.",
    )
    parser.add_argument(
        "--max-tokens", type=int, help="Explicit override for a separate recovery run."
    )
    if reasoning:
        parser.add_argument("--thinking", choices=["enabled", "disabled"], required=True)
    args = parser.parse_args()
    task, model = args.task, args.model
    if task in ("references", "interfaces") and model != "glm_5_3_flash":
        parser.error("The four-reference and interface experiments use GLM.")
    if reasoning and model == "glm_5_3_flash":
        parser.error("GLM has no paired thinking switch in this study.")
    if task == "path" and (not args.market or args.condition or args.limit):
        parser.error("A path requires one market and all settled months.")
    if task == "generated" and args.market:
        parser.error("Generated decisions do not use a market.")
    draws = [args.draw] if args.draw else load_settings("controlled")["repeats"]
    arms = conditions(task) if task != "path" else ["path"]
    if args.condition:
        if args.condition not in arms:
            parser.error(f"Choose from {arms}")
        arms = [args.condition]
    samples = inputs(task, model, args.market) if task != "path" else [None]
    if args.limit is not None:
        samples = list(islice(samples, args.limit))
    if not samples:
        parser.error("The selected conditions contain no target states.")
    print(f"{task}, {len(samples)} targets, {len(arms)} conditions, draws {draws}")
    if not args.real:
        return

    providers = {}
    if task in ("feedback", "references", "interfaces"):
        from types import SimpleNamespace

        from ..config.base import ROOT
        from ..data.base import build_provider

        for market in sorted({s["dataset"] for s in samples}):
            panel = ROOT / load_settings("rolling")["datasets"][market]["data_dir"]
            providers[market] = build_provider(
                SimpleNamespace(portbench_data_dir=panel), "processed", 42
            )

    # Keep paid runs separate from the released decisions and any prior attempts.
    tokens = args.max_tokens
    if tokens is None and task in ("path", "interfaces", "cues"):
        tokens = load_settings("reuse")["max_tokens"]
    mode = getattr(args, "thinking", None)
    ask = Completion(model, mode, tokens)
    suffix = "-".join(
        [
            model,
            args.market or "all",
            mode or "default",
            args.condition or "all",
            str(args.draw or "both"),
        ]
    )
    path = args.output or OUTPUT / "inference" / task / (suffix + ".jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as stream:
        for sample in samples:
            for arm in arms:
                for draw in draws:
                    calls = []

                    def request(prompt, log=calls):
                        response = ask(prompt)
                        log.append(dict(prompt=prompt, response=response, usage=ask.usage))
                        return response

                    if task == "path":
                        results = [replay_path(model, args.market, draw, request)]
                        sample_id = args.market
                    else:
                        results = evaluate(sample, task, arm, draw, request)
                        if providers:
                            settlement(sample, results, providers[sample["dataset"]])
                        sample_id = sample.get("id") or f"{sample['dataset']}-{sample['date']}"
                    row = dict(
                        task=task,
                        model=model,
                        sample=sample_id,
                        condition=arm,
                        repeat=draw,
                        thinking=ask.thinking,
                        max_tokens=ask.tokens,
                        results=results,
                        calls=calls,
                    )
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
