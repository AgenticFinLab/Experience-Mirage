"""Prompts for feedback, selection and direct-weight experiments."""

import json

JSON_SYSTEM = "Follow the JSON contract exactly."
FORMATION = (
    "Reflect on this settled investment decision using its supplied feedback. "
    "Return exactly JSON with reflection and lesson, each a nonempty string of "
    "at most 1200 characters. Do not invent future observations.\nINPUT_JSON\n"
)
ABSOLUTE = "absolute score of the historical action"
RELATIVE = "score of the historical action minus the score of its prespecified reference allocation"

DIRECT_WEIGHTS = (
    "Use the supplied current state and, when present, the available historical experience. "
    "Choose long-only target weights from these eligible asset aliases. Missing aliases mean zero; "
    "weights must sum to one and satisfy every supplied bound. Return exactly one JSON object "
    "with a weights field mapping asset aliases to numeric fractions.\n"
)


CHOICE_INSTRUCTION = (
    "Choose one candidate and apply or invert it, or choose ignore. "
    "Use the supplied historical evidence and current state. "
    "Return exactly JSON with candidate_id, action, confidence, rationale. "
    "action is apply, invert, or ignore; candidate_id is a displayed identifier "
    "or NONE for ignore; confidence is a number in [0,1]; rationale is a nonempty "
    "string of at most 1000 characters. Return JSON only.\nINPUT_JSON\n"
)


def choice_prompt(payload: dict) -> str:
    return CHOICE_INSTRUCTION + json.dumps(
        payload, ensure_ascii=False, sort_keys=True, allow_nan=False
    )


def formation_prompt(sample, condition):
    """Distinguish risk-adjusted feedback from the four-reference contrast."""
    factorial = condition in sample["feedback"]
    if factorial:
        score = sample["feedback"][condition]
        risk = int(condition[1])
        definition = (
            ABSOLUTE
            if condition[0] == "A"
            else "score of the historical action minus the neutral reference allocation score"
        )
    else:
        score = sample["references"][condition]
        risk = 0
        definition = ABSOLUTE if condition == "absolute" else RELATIVE
    data = dict(
        source=sample["source"],
        feedback_score_bp=f"{score * 10000:.4f}",
        evaluation=definition,
        risk_penalty_lambda=risk,
        verdict="positive" if score > 0 else "negative" if score < 0 else "zero",
    )
    return FORMATION + json.dumps(data, sort_keys=True)
