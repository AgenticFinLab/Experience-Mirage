"""Run Reflexion's evaluator, episodic reflections and historical actor trials on financial data."""

import json
from datetime import date

from experience_mirage.applicability.base import _evaluate
from experience_mirage.controlled.base import parse_memory
from experience_mirage.data.base import subsequent_returns
from experience_mirage.llm.decision import complete_and_parse_decision
from experience_mirage.llm.prompts import decision_prompt
from experience_mirage.memory.history import FinancialHistory
from experience_mirage.memory.prompts import REFLECT_RETRY
from experience_mirage.portfolio.base import eligible_assets, strict_mvo
from experience_mirage.rolling.base import _action_summary, _net_ce


class FinancialReflexion(FinancialHistory):
    def admit(self, source, cutoff):
        score = self.source_feedback(source)
        identity = source["decision_id"]
        event = dict(
            source=identity, available_at=cutoff.isoformat(), initial_score=score, trials=[]
        )
        self.events.append(event)
        if score >= 0:
            return

        # Historical actor retries start at the original cutoff, holdings and NAV on each attempt.
        start, maturity = map(
            date.fromisoformat, [source["decision_date"], source["maturity_date"]]
        )
        previous = source["previous_weights"]
        snapshot = self.builder.build(
            start,
            previous,
            source["nav_start"],
            forward_days=0,
            as_of_date=date.fromisoformat(source["decision_cutoff"]),
        )
        assets = eligible_assets(snapshot, self.cfg)
        cost = self.cfg.commission_rate + self.cfg.slippage_rate
        realized = subsequent_returns(self.market, self.market.list_assets(), start, maturity)
        action = source["action_summary"]
        for attempt in range(1, self.protocol["rolling"]["reflection_retry_limit"] + 1):
            data = dict(
                state=source["state_summary"],
                action=action,
                feedback=self.cell["feedback_mode"],
                settled_score=score,
                previous_trials=event["trials"],
            )
            reply = self.client.complete(
                REFLECT_RETRY + json.dumps(data, sort_keys=True), "historical_reflection"
            )
            reflection = parse_memory(reply)
            ref_id = f"{identity}::reflection-{attempt}"
            self.entries[ref_id] = dict(
                id=ref_id, text=reflection, sources=[identity], available_at=cutoff.isoformat()
            )
            prompt = decision_prompt(
                snapshot,
                assets,
                json.dumps(self.retrieve("", {}), sort_keys=True),
                self.cfg,
                previous,
            )
            scores, _, _, _ = complete_and_parse_decision(self.client, prompt, assets, self.cfg)
            proposal = strict_mvo(snapshot, scores, self.classes, self.cfg).weights

            # Use the same feedback channel as the realized source without altering its portfolio.
            if self.cell["feedback_mode"] == "outcome":
                score = _evaluate(previous, proposal, realized, cost)["net_return"]
            else:
                neutral = _net_ce(
                    self.market,
                    source["neutral_weights"],
                    previous,
                    start,
                    maturity,
                    self.cfg.risk_aversion,
                    cost,
                )
                score = (
                    _net_ce(
                        self.market,
                        proposal,
                        previous,
                        start,
                        maturity,
                        self.cfg.risk_aversion,
                        cost,
                    )
                    - neutral
                )
            action = _action_summary(previous, proposal)
            event["trials"].append(
                dict(
                    attempt=attempt,
                    simulated_score=score,
                    proposed_weights=proposal,
                    reflection_id=ref_id,
                    action=action,
                )
            )
            if score >= 0:
                break

    def retrieve(self, state, weights):
        """Use the latest three episodic reflections in the trading actor."""
        return list(self.entries.values())[-3:]
