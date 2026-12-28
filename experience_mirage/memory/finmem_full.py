"""Use the authors' FinMem layered memory on the shared monthly financial accounts."""

import hashlib
import importlib.util
import json
import logging
import sys
import tomllib
from contextlib import chdir
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType

import numpy as np

from experience_mirage.llm.gateway import (
    ROOT,
    RouteUnavailable,
    dispatch,
    sdk,
)
from experience_mirage.llm.parsing import extract_json_object
from experience_mirage.memory.history import FinancialHistory
from experience_mirage.memory.prompts import FINMEM_WORKING_REFLECTION


class FinancialFinMem(FinancialHistory):
    """Connect the published BrainDB and working reflection to the shared portfolio actor."""

    def __init__(self, *args):
        super().__init__(*args)
        settings = self.protocol["finmem"]
        source = ROOT / settings["upstream"]
        self.author_config = tomllib.loads(
            (source / settings["config"]).read_text(encoding="utf-8")
        )
        self.top_k = self.author_config["general"]["top_k"]
        self.symbol = self.cell["dataset"]
        self.client_spec = self.protocol["models"][settings["embedding"]]
        self.embed_client = (
            sdk(self.protocol, settings["embedding"]) if self.backend == "real" else None
        )
        self.dim = self.client_spec["dimensions"] if self.backend == "real" else 32
        self.vectors = {}
        self.closed = set()
        self.calendar = {}
        self.rng = np.random.RandomState(self.cell["draw"])
        self.assets = sorted(self.market.list_assets())
        self.financial_ids = {}
        self.brain = self.load_brain(source)

    def load_brain(self, source):
        # Load only the pinned memory components. The original embedding transport is replaced by the configured embedding service.
        name = "finmem_author_core"
        package = ModuleType(name)
        package.__path__ = [str(source / "puppy")]
        sys.modules[name] = package
        binding = ModuleType(name + ".embedding")
        binding.OpenAILongerThanContextEmb = lambda **kwargs: self
        sys.modules[binding.__name__] = binding
        spec = importlib.util.spec_from_file_location(
            name + ".memorydb", source / "puppy/memorydb.py"
        )
        library = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = library
        spec.loader.exec_module(library)
        self.author_config["general"]["trading_symbol"] = self.symbol
        # The authors' factory writes a log relative to the current directory. Give each account its own log.
        (self.directory / "data/04_model_output_log").mkdir(parents=True, exist_ok=True)
        with chdir(self.directory):
            brain = library.BrainDB.from_config(self.author_config)
        # Release the file handle created by the upstream constructor on Windows.
        logger = logging.getLogger(library.__name__)
        for handler in list(logger.handlers):
            if isinstance(handler, logging.FileHandler) and Path(
                handler.baseFilename
            ).is_relative_to(self.directory.resolve()):
                logger.removeHandler(handler)
                handler.close()
        return brain

    def get_embedding_dimension(self):
        return self.dim

    def __call__(self, texts):
        # The authors' FAISS index normalizes buffers in place; do not mutate our reusable vector values.
        if isinstance(texts, str):
            texts = [texts]
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).hexdigest()
            if digest not in self.vectors:
                if self.backend == "mock":
                    vector = np.random.default_rng(int(digest[:12], 16)).normal(size=self.dim)
                else:
                    path = self.directory / "finmem-embeddings" / (digest + ".json")
                    result = dispatch(
                        self.embed_client,
                        self.client_spec,
                        dict(model=self.client_spec["model"], input=[text]),
                        path,
                        embedding=True,
                    )
                    if result["status"] != "returned":
                        raise RouteUnavailable(
                            f"FinMem embedding {result['status']}: {digest[:12]}"
                        )
                    vector = result["vectors"][0]
                vector = np.asarray(vector, dtype=np.float32)
                if (
                    vector.shape != (self.dim,)
                    or not np.isfinite(vector).all()
                    or not np.linalg.norm(vector)
                ):
                    raise ValueError("Invalid FinMem embedding.")
                self.vectors[digest] = vector / np.linalg.norm(vector)
            vectors.append(self.vectors[digest])
        return np.array(vectors, dtype=np.float32)

    def add_record(self, layer, day, text, source):
        number = self.brain.id_generator.current_id
        getattr(self.brain, "add_memory_" + layer)(self.symbol, day, text)
        self.entries[str(number)] = dict(
            id=str(number),
            intake_layer=layer,
            text=text,
            available_at=day.isoformat(),
            sources=[source],
        )

    def market_observation(self, cutoff, horizon):
        # Include only published returns through this cutoff; incomplete histories do not enter the cross-section.
        changes = []
        for asset in self.assets:
            series = self.market.get_return_series(
                asset, cutoff - timedelta(days=400), cutoff
            ).dropna()
            window = series.loc[series.index.date <= cutoff].tail(horizon)
            if len(window) == horizon:
                changes.append((float((1 + window).prod() - 1), asset))
        if not changes:
            return None
        changes.sort()
        return json.dumps(
            dict(
                as_of=cutoff.isoformat(),
                trailing_sessions=horizon,
                assets=len(changes),
                median_return=round(float(np.median([x[0] for x in changes])), 6),
                lowest=[(a, round(r, 6)) for r, a in changes[:4]],
                highest=[(a, round(r, 6)) for r, a in reversed(changes[-4:])],
            ),
            sort_keys=True,
        )

    def context(self, records, cutoff, state, weights):
        # Isolate the upstream importance sampler by trajectory and restore the runner's RNG after each month.
        previous_rng = np.random.get_state()
        np.random.set_state(self.rng.get_state())
        try:
            return self.month(records, cutoff, state, weights)
        finally:
            self.rng.set_state(np.random.get_state())
            np.random.set_state(previous_rng)

    def month(self, records, cutoff, state, weights):
        for past in records:
            identity = past["decision_id"]
            if not past["settled"] or identity in self.closed:
                continue
            if date.fromisoformat(past["maturity_date"]) > cutoff:
                raise ValueError("Future feedback reached FinMem.")
            self.closed.add(identity)
            if past["decision_valid"]:
                score = self.source_feedback(past)
                sign = int(np.sign(score))
                cited = self.financial_ids.get(past["decision_cutoff"], [])
                if sign and cited:
                    self.brain.update_access_count_with_feed_back(self.symbol, cited, sign)
                self.events.append(
                    dict(
                        operation="settle_feedback",
                        source=identity,
                        score=score,
                        credited_ids=cited,
                    )
                )
                self.add_record(
                    "short",
                    cutoff,
                    json.dumps(
                        dict(
                            action=past["action_summary"],
                            settled_feedback=round(score, 8),
                            maturity=past["maturity_date"],
                        ),
                        sort_keys=True,
                    ),
                    identity,
                )
                past["memory_formed"] = True

        # Prices are the common information source. Match short, intermediate and long publication cadences on the decision calendar.
        for layer, horizon, period in (
            ("short", 21, (cutoff.year, cutoff.month)),
            ("mid", 63, (cutoff.year, (cutoff.month - 1) // 3)),
            ("long", 252, cutoff.year),
        ):
            if self.calendar.get(layer) != period:
                observation = self.market_observation(cutoff, horizon)
                if observation is not None:
                    self.add_record(layer, cutoff, observation, "market:" + cutoff.isoformat())
                    self.calendar[layer] = period
        query = json.dumps(dict(state=state, holdings=weights), sort_keys=True)
        selected = []
        for layer in ("short", "mid", "long", "reflection"):
            texts, ids = getattr(self.brain, "query_" + layer)(query, self.top_k, self.symbol)
            selected.extend(
                dict(layer=layer, id=int(i), text=text) for text, i in zip(texts, ids, strict=True)
            )
        visible = {r["id"] for r in selected}
        if self.backend == "mock":
            reply = dict(
                summary_reason="Consider observed price trends and settled experiences.",
                memory_ids=sorted(visible)[:2],
            )
        else:
            prompt = FINMEM_WORKING_REFLECTION + json.dumps(
                dict(state=state, holdings=weights, evidence=selected), sort_keys=True
            )
            reply = extract_json_object(
                self.client.complete(prompt, role="finmem_working_reflection")
            )
        reason, cited = reply.get("summary_reason"), reply.get("memory_ids")
        if (
            not isinstance(reason, str)
            or not reason.strip()
            or not isinstance(cited, list)
            or any(type(i) is not int or i not in visible for i in cited)
        ):
            raise ValueError(
                "Working reflection must cite visible FinMem layers and give a reason."
            )
        cited = list(dict.fromkeys(cited))
        self.financial_ids[cutoff.isoformat()] = cited
        self.add_record("reflection", cutoff, reason, "decision-context:" + cutoff.isoformat())
        self.brain.step()
        ids = [str(i) for i in cited]
        self.events.append(
            dict(
                operation="working_reflection",
                cutoff=cutoff.isoformat(),
                retrieved={r["id"]: r["layer"] for r in selected},
                cited=cited,
            )
        )
        audit = dict(
            selected_memory_ids=ids,
            source_ids={i: self.entries[i]["sources"] for i in ids},
            selected_available_at={i: self.entries[i]["available_at"] for i in ids},
            selector="authentic",
        )
        return json.dumps(
            dict(working_reflection=reason, cited_records=[self.entries[i] for i in ids]),
            sort_keys=True,
        ), audit
