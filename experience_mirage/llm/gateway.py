"""Explicit OpenAI-compatible connections for completion and embedding calls."""

import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from experience_mirage.config.base import ROOT


class RouteUnavailable(RuntimeError):
    """The upstream service could not provide the required operation."""


def sdk(protocol, model, timeout=600):
    load_dotenv(ROOT / ".env")
    spec = protocol["models"][model]
    if not all(os.environ.get(spec[key]) for key in ("api_base_env", "api_key_env")):
        raise ValueError(f"Set {spec['api_base_env']} and {spec['api_key_env']} in .env.")
    return OpenAI(
        base_url=os.environ[spec["api_base_env"]],
        api_key=os.environ[spec["api_key_env"]],
        timeout=timeout,
        max_retries=0,
    )


def dispatch(client, spec, params, destination, embedding=False):
    """Keep response data local, without storing authorization headers."""
    if embedding:
        response = client.embeddings.create(**params)
        result = {"status": "returned", "vectors": [v.embedding for v in response.data]}
    else:
        response = client.chat.completions.create(**params)
        result = {"status": "returned", "text": response.choices[0].message.content}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result), encoding="utf8")
    return result
