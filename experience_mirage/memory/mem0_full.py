"""Use Mem0's pinned base extraction, update and vector-search implementation on financial messages."""

from __future__ import annotations

import hashlib
import json
import os
import re
from types import SimpleNamespace

import numpy as np

from experience_mirage.llm.gateway import (
    RouteUnavailable,
    dispatch,
    sdk,
)
from experience_mirage.llm.parsing import extract_json_object
from experience_mirage.memory.history import FinancialHistory
from experience_mirage.memory.prompts import MEM0_SUMMARY


class FinancialMem0(FinancialHistory):
    def __init__(self, *args):
        super().__init__(*args)
        # Disable upstream telemetry and keep upstream configuration under this experiment.
        os.environ["MEM0_TELEMETRY"] = "false"
        os.environ["MEM0_DIR"] = str(self.directory / "mem0-settings")
        from importlib.metadata import distribution

        from mem0.configs.prompts import FACT_RETRIEVAL_PROMPT
        from mem0.memory.main import Memory
        from mem0.memory.storage import SQLiteManager
        from mem0.vector_stores.qdrant import Qdrant
        from qdrant_client import QdrantClient

        if distribution("mem0ai").version != self.protocol["rolling"]["mem0_release"]:
            raise ValueError("Mem0 package differs from the declared release.")
        self.dim = (
            self.protocol["models"]["embedding"]["dimensions"] if self.backend == "real" else 32
        )
        self.chat_sdk = (
            sdk(self.protocol, self.cell["model_id"], timeout=600)
            if self.backend == "real"
            else None
        )
        self.embed_sdk = sdk(self.protocol, "embedding") if self.backend == "real" else None
        self.messages, self.summary = [], ""
        self.extraction_template = FACT_RETRIEVAL_PROMPT
        self.message_count = self.protocol["rolling"]["recent_messages"]
        self.neighbors = self.protocol["rolling"]["memory_neighbors"]
        self.ids, self.operations = {}, []
        self.request_sequence = 0
        self.upstream_failure = None
        self.config = SimpleNamespace(embedding_dims=self.dim)

        # Bind the actual release's core operations to isolated local Qdrant and SQLite stores.
        self.engine = Memory.__new__(Memory)
        self.engine.config = SimpleNamespace(
            custom_fact_extraction_prompt=None,
            custom_update_memory_prompt=None,
            graph_store=SimpleNamespace(config=None),
        )
        self.engine.enable_graph = False
        self.engine.api_version = "v1.1"
        self.engine.collection_name = "financial_episodes"
        store = Qdrant(
            collection_name="financial_episodes",
            embedding_model_dims=self.dim,
            client=QdrantClient(":memory:"),
        )
        self.engine.vector_store = store
        self.engine.db = SQLiteManager(":memory:")
        self.engine.llm = self
        self.engine.embedding_model = self
        native_search = store.search

        # The paper specifies ten update candidates; the packaged base method internally passes five.
        def search(query, vectors, limit, filters=None):
            return native_search(
                query=query, vectors=vectors, limit=self.neighbors, filters=filters
            )

        store.search = search

    def model_call(self, messages, purpose):
        self.request_sequence += 1
        if self.backend == "mock":
            if purpose == "summary":
                return json.dumps({"summary": "Settled financial history was observed."})
            if purpose == "facts":
                return json.dumps({"facts": [f"Trading feedback from {self.source_id}."]})
            return json.dumps(
                {"memory": [{"event": "ADD", "text": f"Trading feedback from {self.source_id}."}]}
            )
        spec = self.protocol["models"][self.cell["model_id"]]
        params = dict(
            model=spec["model"],
            messages=messages,
            temperature=self.client.settings.temperature,
            max_tokens=self.client.settings.max_tokens,
            response_format={"type": "json_object"},
        )
        filename = self.directory / "mem0_chat" / f"{self.request_sequence:05d}-{purpose}.json"
        saved = dispatch(self.chat_sdk, spec, params, filename)
        if saved["status"] != "returned":
            raise RouteUnavailable(
                f"Mem0 {purpose}: {saved['status']}, HTTP {saved.get('http_status')}."
            )
        return saved["text"]

    def generate_response(self, messages, response_format=None):
        """Supply the pinned SDK with a validated model response and retain proposed operations."""
        extraction = messages[0]["role"] == "system"
        try:
            raw = self.model_call(messages, "facts" if extraction else "operations")
            body = extract_json_object(raw)
            key = "facts" if extraction else "memory"
            if not isinstance(body.get(key), list):
                raise ValueError(f"Mem0 did not return {key}.")
            if not extraction:
                self.operations = body[key]
            return json.dumps(body, ensure_ascii=False)
        except (ValueError, RouteUnavailable, FileExistsError) as error:
            # Upstream logs some errors and returns no actions; surface those errors to the financial runner.
            self.upstream_failure = error
            raise

    def embed(self, text, memory_action=None):
        if self.backend == "mock":
            vector = (
                np.frombuffer(hashlib.sha256(text.encode()).digest(), dtype=np.uint8).astype(float)
                - 127.5
            )
            return (vector / np.linalg.norm(vector)).tolist()
        spec = self.protocol["models"]["embedding"]
        binding = hashlib.sha256((spec["model"] + "\n" + text).encode()).hexdigest()
        destination = self.directory / "embeddings" / f"{binding}.json"
        saved = dispatch(
            self.embed_sdk,
            spec,
            dict(model=spec["model"], input=[text]),
            destination,
            embedding=True,
        )
        if saved["status"] != "returned":
            self.upstream_failure = RouteUnavailable(f"Mem0 embedding: {saved['status']}.")
            raise self.upstream_failure
        vector = saved["vectors"][0]
        if len(vector) != self.dim or not np.isfinite(vector).all():
            raise ValueError("Invalid embedding in the financial memory.")
        return vector

    def admit(self, source, cutoff):
        self.source_id = source["decision_id"]
        # Bind the SDK template's wall-clock date to this simulated learning cutoff.
        anchored, count = re.subn(
            r"Today's date is \d{4}-\d{2}-\d{2}",
            "Today's date is " + cutoff.isoformat(),
            self.extraction_template,
        )
        if count != 1:
            raise ValueError("Could not bind the pinned Mem0 template to its financial date.")
        self.engine.config.custom_fact_extraction_prompt = anchored
        new = [
            dict(
                role="user",
                content=json.dumps(
                    dict(
                        date=source["decision_date"],
                        state=source["state_summary"],
                        trade=source["action_summary"],
                    ),
                    sort_keys=True,
                ),
            ),
            dict(
                role="assistant",
                content=json.dumps(
                    dict(
                        maturity=source["maturity_date"],
                        feedback=self.cell["feedback_mode"],
                        score=self.source_feedback(source),
                    ),
                    sort_keys=True,
                ),
            ),
        ]
        history = [
            dict(role="system", content="Earlier settled conversation summary: " + self.summary)
        ]
        messages = history + self.messages[-self.message_count :] + new
        self.operations, self.upstream_failure = [], None
        metadata = {
            "user_id": "financial-account",
            "source_id": self.source_id,
            "available_at": cutoff.isoformat(),
        }
        applied = self.engine._add_to_vector_store(
            messages, metadata, {"user_id": "financial-account"}, infer=True
        )
        if self.upstream_failure is not None:
            raise self.upstream_failure
        proposed_changes = [
            r for r in self.operations if r.get("event") in {"ADD", "UPDATE", "DELETE"}
        ]
        if len(applied) != len(proposed_changes):
            raise ValueError("Mem0 did not apply every requested mutation.")

        # Preserve lineage across updates and deletions even if the visible fact represents multiple trades.
        for number, entry in enumerate(applied):
            key, operation = entry["id"], entry["event"]
            if operation == "ADD":
                self.ids[key] = f"{self.source_id}::fact-{number + 1}"
            stable = self.ids[key]
            sources = list(
                dict.fromkeys(self.entries.get(stable, {}).get("sources", []) + [self.source_id])
            )
            if operation == "DELETE":
                self.entries.pop(stable, None)
            else:
                self.entries[stable] = dict(
                    id=stable,
                    text=entry["memory"],
                    sources=sources,
                    available_at=cutoff.isoformat(),
                )
            self.events.append(
                dict(
                    operation=operation, id=stable, sources=sources, available_at=cutoff.isoformat()
                )
            )
        for item in self.operations:
            if item.get("event") == "NONE":
                self.events.append(
                    dict(operation="NONE", source=self.source_id, available_at=cutoff.isoformat())
                )
        self.messages.extend(new)
        summary_prompt = MEM0_SUMMARY + json.dumps(
            dict(previous_summary=self.summary, new_messages=new), sort_keys=True
        )
        summary = extract_json_object(
            self.model_call([dict(role="user", content=summary_prompt)], "summary")
        )
        if not isinstance(summary.get("summary"), str) or not summary["summary"].strip():
            raise ValueError("Empty Mem0 conversation summary.")
        self.summary = summary["summary"]

    def retrieve(self, state, weights):
        query = json.dumps(dict(state=state, opening_holdings=weights), sort_keys=True)
        hits = self.engine._search_vector_store(
            query, {"user_id": "financial-account"}, self.neighbors
        )
        return [self.entries[self.ids[hit["id"]]] for hit in hits]
