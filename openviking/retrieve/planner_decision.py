# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Decision-model backend for query planning.

The decision model fills the bounded fields of a query plan — whether the message
is self-contained, which context type it targets, and its priority — without
generating query text. ``analyze`` returns ``None`` whenever it is unsure or the
message needs context, so the caller falls back to the generative planner.
"""

from __future__ import annotations

import math
from typing import List, Optional

from openviking.models.systemone_async import AsyncSystemOneClient
from openviking_cli.retrieve.types import ContextType, QueryPlan, TypedQuery
from openviking_cli.utils.config.planner_decision_config import PlannerDecisionConfig
from openviking_cli.utils.logger import get_logger

logger = get_logger(__name__)

MAX_SUMMARY_CHARS = 2000
RECENT_MESSAGES = 5

SELF_CONTAINED_QUESTION = (
    "Is messages[message_index] understandable on its own, so its wording can be used "
    "as a retrieval query as-is without earlier conversation context?"
)
CONTEXT_TYPE_CRITERIA = {
    "memory": "Stored memories or preferences of the user or team.",
    "resource": "Documents, files, or resources in the knowledge base.",
    "skill": "A skill or tool that should be invoked.",
    "none": "No targeted retrieval is needed.",
}
PRIORITY_LEVELS = [f"priority {level}" for level in range(2, 11)]


class DecisionQueryPlanner:
    """Query planner backed by a System One decision model."""

    def __init__(
        self,
        config: PlannerDecisionConfig,
        client: Optional[AsyncSystemOneClient] = None,
    ):
        self.config = config
        self.model = config.model or ""
        self.client = client or AsyncSystemOneClient(
            api_key=config.api_key or "",
            api_base=config.api_base or "",
            timeout=config.timeout_s,
        )

    async def analyze(
        self,
        *,
        compression_summary: str,
        messages: List,
        current_message: Optional[str],
        context_type: Optional[ContextType] = None,
        target_abstract: str = "",
    ) -> Optional[QueryPlan]:
        """Return a decision-derived plan, or ``None`` to use the VLM planner."""
        message = (current_message or "").strip()
        if not message:
            return None

        state = {
            "messages": [message],
            "summary": self._truncate(compression_summary),
            "recent_messages": self._recent(messages),
            "target_abstract": target_abstract,
        }
        questions: dict[str, dict] = {
            "self_contained": {
                "type": "noul",
                "instructions": {"message_index": 0, "question": SELF_CONTAINED_QUESTION},
                "criteria": {
                    "true": "It is understandable alone and needs no rewrite.",
                    "false": "It depends on earlier turns or a referent and needs context.",
                },
            },
            "priority": {
                "type": "score",
                "instructions": "How high a retrieval priority does messages[message_index] have?",
                "criteria": PRIORITY_LEVELS,
            },
        }
        if context_type is None:
            questions["context_type"] = {
                "type": "choice",
                "instructions": "Which context type should retrieval target?",
                "criteria": CONTEXT_TYPE_CRITERIA,
            }

        answers = await self.client.post(self.model, state, questions)
        if not isinstance(answers, dict):
            return None

        if not self._self_contained(answers.get("self_contained")):
            return None
        chosen = self._context_type(answers.get("context_type"), context_type)
        if chosen is None:
            return None
        priority = self._priority(answers.get("priority"))
        if priority is None:
            return None

        return QueryPlan(
            queries=[TypedQuery(query=message, context_type=chosen, intent="", priority=priority)],
            session_context=self._session_context(compression_summary, message),
            reasoning="decision_planner",
        )

    def _self_contained(self, answer: object) -> bool:
        if not isinstance(answer, dict) or answer.get("type") != "noul":
            return False
        probability = answer.get("noul")
        if not isinstance(probability, (int, float)) or isinstance(probability, bool):
            return False
        return float(probability) >= self.config.min_confidence

    def _context_type(
        self, answer: object, constrained: Optional[ContextType]
    ) -> Optional[ContextType]:
        if constrained is not None:
            return constrained
        if not isinstance(answer, dict) or answer.get("type") != "choice":
            return None
        winner = answer.get("choice")
        probabilities = answer.get("probabilities")
        if probabilities is not None and not isinstance(probabilities, dict):
            return None
        confidence = answer.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            confidence = self._max_probability(probabilities, winner)
            if confidence is None:
                return None
        confidence = float(confidence)
        if not math.isfinite(confidence) or confidence < self.config.min_confidence:
            return None
        if not isinstance(winner, str):
            return None
        if winner == "none":
            return None
        try:
            return ContextType(winner)
        except ValueError:
            return None

    @staticmethod
    def _max_probability(probabilities: object, winner: object) -> Optional[float]:
        """Confidence fallback: the chosen option must be the most probable."""
        if not isinstance(probabilities, dict) or not probabilities:
            return None
        values = list(probabilities.values())
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))
            for v in values
        ):
            return None
        if not isinstance(winner, str) or winner not in probabilities:
            return None
        chosen = float(probabilities[winner])
        if chosen < max(float(v) for v in values):
            return None
        return chosen

    @staticmethod
    def _priority(answer: object) -> Optional[int]:
        if not isinstance(answer, dict) or answer.get("type") != "score":
            return None
        # System One returns the expected 0-based level index, as a float in
        # practice; map it onto the 2..10 priority scale.
        index = answer.get("score")
        if isinstance(index, bool) or not isinstance(index, (int, float)):
            return None
        value = float(index)
        if not math.isfinite(value):
            return None
        return max(2, min(10, int(round(value)) + 2))

    @staticmethod
    def _truncate(text: str) -> str:
        text = text or ""
        return (
            text
            if len(text) <= MAX_SUMMARY_CHARS
            else text[: MAX_SUMMARY_CHARS - 15] + "\n...(truncated)"
        )

    @staticmethod
    def _recent(messages: List) -> List[str]:
        recent = []
        for message in (messages or [])[-RECENT_MESSAGES:]:
            role = getattr(message, "role", "")
            content = getattr(message, "content", "")
            if content:
                recent.append(f"[{role}]: {content}")
        return recent

    @staticmethod
    def _session_context(summary: str, current_message: str) -> str:
        parts = []
        if summary:
            parts.append(f"Session summary: {summary}")
        if current_message:
            parts.append(f"Current message: {current_message[:100]}")
        return " | ".join(parts) if parts else "No context"


def build_query_planner_decision() -> Optional[DecisionQueryPlanner]:
    """Build the configured decision planner, or ``None`` when off/unavailable."""
    from openviking_cli.utils.config import get_openviking_config

    config = getattr(get_openviking_config(), "query_planner_decision", None)
    if config is None or not config.is_available():
        return None
    try:
        return DecisionQueryPlanner(config)
    except Exception as exc:  # noqa: BLE001 - planner must never break retrieval
        logger.warning("Decision query planner unavailable: %s", type(exc).__name__)
        return None
