# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Decision-model retrieval-strategy policy layer.

For each query, ask a System One model to pick one of a few pre-calibrated
profiles (semantic / keywords, with a rerank preference). The model only
chooses a profile name; the actual settings come from configuration. Any error,
low confidence, or unconfigured fallback leaves the request unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from openviking.models.systemone_async import AsyncSystemOneClient
from openviking_cli.utils.config.strategy_decision_config import StrategyDecisionConfig
from openviking_cli.utils.logger import get_logger

logger = get_logger(__name__)

PROFILE_QUESTION = (
    "Which retrieval strategy best fits the query? Use keyword search for exact "
    "strings, identifiers, error codes, function or file names, and literal lookups. "
    "Use semantic search for conceptual, explanatory, or how-to questions and for "
    "project-specific facts. When both apply, prefer semantic search."
)
RERANK_QUESTION = (
    "Should the retrieved candidates be reranked by relevance before they are used? "
    "Reranking helps when several candidates could plausibly match and the best one "
    "should come first; it is unnecessary for exact literal lookups or a single clear hit."
)


@dataclass(frozen=True)
class StrategyChoice:
    """A chosen retrieval profile."""

    profile: str
    search_type: str
    rerank: bool
    status: str  # "ok" | "fallback"
    confidence: Optional[float] = None


class StrategyDecision:
    """Chooses a retrieval profile for a query."""

    def __init__(
        self,
        config: StrategyDecisionConfig,
        client: Optional[AsyncSystemOneClient] = None,
    ):
        self.config = config
        self.model = config.model or ""
        self.client = client or AsyncSystemOneClient(
            api_key=config.api_key or "",
            api_base=config.api_base or "",
            timeout=config.timeout_s,
        )

    async def choose(self, query: str) -> Optional[StrategyChoice]:
        """Return a profile choice, or ``None`` to leave the request unchanged."""
        if not (query or "").strip():
            return None
        profiles = self.config.profiles
        questions = {
            "profile": {
                "type": "choice",
                "instructions": PROFILE_QUESTION,
                "criteria": {
                    name: (
                        f"{profile.search_type} search"
                        + (" with reranking" if profile.rerank else " without reranking")
                        + (
                            " — exact strings, identifiers, error codes, and literal lookups"
                            if profile.search_type == "keywords"
                            else " — conceptual, explanatory, and project-specific questions"
                        )
                    )
                    for name, profile in profiles.items()
                },
            },
            "rerank": {
                "type": "noul",
                "instructions": RERANK_QUESTION,
                "criteria": {
                    "true": "Several candidates could match and the best should come first.",
                    "false": "An exact literal lookup or a single clear hit needs no rerank.",
                },
            },
        }
        try:
            answers = await self.client.post(self.model, {"query": query}, questions)
        except Exception as exc:  # noqa: BLE001 - policy layer must never break retrieval
            logger.warning("Strategy decision failed (%s)", type(exc).__name__)
            return self._fallback()
        if not isinstance(answers, dict):
            return self._fallback()

        profile_answer = answers.get("profile")
        if not isinstance(profile_answer, dict) or profile_answer.get("type") != "choice":
            return self._fallback()
        winner = profile_answer.get("choice")
        if not isinstance(winner, str) or winner not in profiles:
            return self._fallback()
        confidence = self._confidence(profile_answer, winner)
        if confidence is None or confidence < self.config.min_confidence:
            return self._fallback()

        profile = profiles[winner]
        rerank = self._rerank(answers.get("rerank"), default=profile.rerank)
        return StrategyChoice(winner, profile.search_type, rerank, "ok", confidence)

    def _fallback(self) -> Optional[StrategyChoice]:
        if self.config.fallback is None:
            return None
        profile = self.config.profiles.get(self.config.fallback)
        if profile is None:
            return None
        return StrategyChoice(self.config.fallback, profile.search_type, profile.rerank, "fallback")

    @staticmethod
    def _confidence(answer: dict, winner: str) -> Optional[float]:
        confidence = answer.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            probabilities = answer.get("probabilities")
            if not isinstance(probabilities, dict) or not probabilities:
                return None
            values = list(probabilities.values())
            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
                for v in values
            ):
                return None
            if winner not in probabilities:
                return None
            confidence = probabilities[winner]
            if float(confidence) < max(float(v) for v in values):
                return None
        value = float(confidence)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            return None
        return value

    @staticmethod
    def _rerank(answer: object, *, default: bool) -> bool:
        if not isinstance(answer, dict) or answer.get("type") != "noul":
            return default
        probability = answer.get("noul")
        if isinstance(probability, bool) or not isinstance(probability, (int, float)):
            return default
        value = float(probability)
        if not math.isfinite(value):
            return default
        return value >= 0.5
