# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Async System One client for retrieval decision gates.

Same wire protocol as the synchronous Jev clients, but non-blocking. Every call
is fail-open: transport errors, timeouts, or malformed answers return ``None``.
Connection setup is per call, so the client holds no sockets and needs no close.
"""

from __future__ import annotations

import asyncio
from typing import Dict, List, Optional

import httpx

from openviking.models.jev import normalize_systemone_url, validate_jev_probability
from openviking_cli.utils import get_logger

logger = get_logger(__name__)


class AsyncSystemOneClient:
    """Minimal async System One transport for Noul questions."""

    def __init__(
        self,
        api_key: str,
        api_base: str,
        timeout: float = 2.0,
        extra_headers: Optional[Dict[str, str]] = None,
    ):
        self.api_url = normalize_systemone_url(api_base)
        self.api_key = api_key
        self.timeout = timeout
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **dict(extra_headers or {}),
        }

    async def post(self, model: str, state: object, questions: Dict[str, dict]) -> Optional[dict]:
        """POST one System One request; return its ``answers`` or ``None``."""
        body = {"model": model, "state": state, "questions": questions}
        try:
            async with httpx.AsyncClient(headers=self._headers, timeout=self.timeout) as client:
                response = await asyncio.wait_for(
                    client.post(self.api_url, json=body), timeout=self.timeout
                )
                response.raise_for_status()
                data = response.json()
        except Exception as exc:  # noqa: BLE001 - fail-open, log the type only
            logger.warning("[SystemOneDecision] request failed: %s", type(exc).__name__)
            return None
        answers = data.get("answers") if isinstance(data, dict) else None
        return answers if isinstance(answers, dict) else None

    async def noul(
        self,
        *,
        model: str,
        state: object,
        instructions: object,
        criteria: Optional[Dict[str, str]] = None,
    ) -> Optional[float]:
        """Ask one Noul question; return the probability or ``None``."""
        question: Dict[str, object] = {"type": "noul", "instructions": instructions}
        if criteria is not None:
            question["criteria"] = criteria
        answers = await self.post(model, state, {"q": question})
        if not answers:
            return None
        answer = answers.get("q")
        if not isinstance(answer, dict) or answer.get("type") != "noul":
            return None
        try:
            return validate_jev_probability(answer.get("noul"), label="System One probability")
        except Exception:  # noqa: BLE001 - malformed answer is fail-open
            logger.warning("[SystemOneDecision] malformed noul answer")
            return None

    async def noul_many(
        self,
        *,
        model: str,
        state: object,
        questions: Dict[str, dict],
    ) -> Optional[Dict[str, float]]:
        """Ask several Noul questions in one request; return key->probability."""
        answers = await self.post(model, state, questions)
        if answers is None:
            return None
        probabilities: Dict[str, float] = {}
        for key in questions:
            answer = answers.get(key)
            if not isinstance(answer, dict) or answer.get("type") != "noul":
                logger.warning("[SystemOneDecision] missing noul answer: %s", key)
                return None
            try:
                probabilities[key] = validate_jev_probability(
                    answer.get("noul"), label="System One probability"
                )
            except Exception:  # noqa: BLE001 - one bad answer fails the batch
                logger.warning("[SystemOneDecision] malformed noul answer: %s", key)
                return None
        return probabilities


def batch_noul_questions(documents: List[str], *, template: str) -> Dict[str, dict]:
    """One isolated Noul question per document (option isolation)."""
    return {
        f"q{index}": {
            "type": "noul",
            "instructions": {
                "candidate_document": document,
                "question": template,
            },
            # The template asks "is the candidate irrelevant?", so `true` must
            # describe irrelevance, not relevance.
            "criteria": {
                "true": "Yes, the candidate is clearly unrelated to answering the query.",
                "false": "No, the candidate is related or may be relevant to the query.",
            },
        }
        for index, document in enumerate(documents)
    }
