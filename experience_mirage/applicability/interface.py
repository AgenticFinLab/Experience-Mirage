"""Compare the reuse menu and direct weights under the same opening holdings."""

import json
import math

from ..controlled.prompts import DIRECT_WEIGHTS
from ..llm.parsing import extract_json_object
from ..portfolio.base import constraints_ok
from . import base as c5


def decide_target(row, interface, memory, repeat, protocol, cfg, ask):
    day, market = row["date"], row["dataset"]
    aliases = row["aliases"]
    reverse = {v: k for k, v in aliases.items()}
    public = dict(row["market_payload"])
    public["eligible_assets"] = row["features"]
    public["opening_weights"] = {aliases[a]: w for a, w in row["current"].items() if w}
    public["constraints"] = row["constraints"]
    if not memory:
        public.pop("candidate_memories")
        public.pop("historical_transfer_examples")
    weights, valid, status = row["base"], True, "deterministic"
    if interface != "menu" or memory:
        if interface == "menu":
            prompt = c5.render_prompt(protocol, public)
        else:
            public.pop("decision_options")
            prompt = DIRECT_WEIGHTS + json.dumps(public, sort_keys=True, separators=(",", ":"))

        def parsed_weights(text):
            if interface == "menu":
                parsed = c5.parse_response(protocol, public, text)
                return c5._choice_weights(parsed, row["candidates"], row["base"])
            parsed = extract_json_object(text)
            if set(parsed) != {"weights"} or not isinstance(parsed["weights"], dict):
                raise ValueError("Invalid direct portfolio object.")
            active = set(row["active_assets"])
            result = {}
            for alias, value in parsed["weights"].items():
                if (
                    alias not in reverse
                    or reverse[alias] not in active
                    or type(value) not in (float, int)
                    or not math.isfinite(value)
                ):
                    raise ValueError("Invalid asset or nonfinite direct weight.")
                result[reverse[alias]] = value
            return result

        try:
            weights = parsed_weights(ask(prompt))
            # An explicitly chosen infeasible portfolio is an observed interface outcome.
            if interface != "menu" and not constraints_ok(weights, row["classes"], cfg):
                raise ValueError("Infeasible direct portfolio.")
            status = "passed"
        except (ValueError, KeyError) as error:
            failure_reason = str(error)
            weights = row["base"] if interface == "menu" else row["current"]
            status, valid = "failed", False
    result = dict(
        dataset=market,
        date=day,
        model="glm_5_3_flash",
        interface=interface,
        memory=memory,
        repeat=repeat,
        weights=weights,
        valid=valid,
        status=status,
    )
    if not valid:
        result["failure"] = failure_reason

    return result
