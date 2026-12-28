"""Single-request completion interface. The experiment records parsing failures."""

from ..config.base import load_settings
from ..controlled.prompts import JSON_SYSTEM
from .gateway import sdk


class Completion:
    def __init__(self, model, thinking=None, max_tokens=None):
        settings = load_settings("rolling")
        study = load_settings("controlled")
        generation = study["generation"]
        self.model = settings["models"][model]["model"]
        self.client = sdk(settings, model, generation["timeout_seconds"])
        self.tokens = max_tokens or generation["max_tokens"]
        self.temperature = generation["temperature"]
        self.thinking = thinking or study["modes"][model]

    def __call__(self, prompt):
        options = {}
        if self.thinking is not None:
            options["extra_body"] = {"thinking": {"type": self.thinking}}
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": JSON_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            max_tokens=self.tokens,
            temperature=self.temperature,
            **options,
        )
        choice = response.choices[0]
        usage = response.usage
        self.usage = {
            "model": response.model,
            "finish_reason": choice.finish_reason,
            "tokens": usage.model_dump() if usage else None,
        }
        return choice.message.content or ""
