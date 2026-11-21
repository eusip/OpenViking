# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Retrieval-strategy decision layer (stub client, no network)."""

import pytest

from openviking.retrieve.strategy_decision import StrategyChoice, StrategyDecision
from openviking_cli.utils.config.strategy_decision_config import (
    StrategyDecisionConfig,
    StrategyProfile,
)


class StubClient:
    def __init__(self, answers):
        self._answers = answers
        self.calls = []

    async def post(self, model, state, questions):
        self.calls.append({"model": model, "state": state, "questions": questions})
        return self._answers


def _config(**overrides):
    kwargs = {
        "enabled": True,
        "api_base": "http://host",
        "api_key": "key",
        "model": "m",
        "min_confidence": 0.8,
        "profiles": {
            "semantic": StrategyProfile(search_type="semantic", rerank=True),
            "keywords": StrategyProfile(search_type="keywords", rerank=False),
        },
        "fallback": "semantic",
    }
    kwargs.update(overrides)
    return StrategyDecisionConfig(**kwargs)


def _answers(**overrides):
    answers = {
        "profile": {
            "type": "choice",
            "choice": "keywords",
            "confidence": 0.91,
            "probabilities": {"keywords": 0.91, "semantic": 0.09},
        },
        "rerank": {"type": "noul", "noul": 0.2},
    }
    answers.update(overrides)
    return answers


async def _choose(client, config=None):
    decision = StrategyDecision(config or _config(), client=client)
    return await decision.choose("Find 'ECONNREFUSED' in the docs")


@pytest.mark.asyncio
async def test_choose_returns_profile_and_rerank():
    client = StubClient(_answers())
    choice = await _choose(client)
    assert choice == StrategyChoice("keywords", "keywords", False, "ok", 0.91)
    assert choice is not None and choice.confidence == 0.91
    assert client.calls[0]["state"] == {"query": "Find 'ECONNREFUSED' in the docs"}
    assert "keywords" in client.calls[0]["questions"]["profile"]["criteria"]


@pytest.mark.asyncio
async def test_rerank_decision_overrides_profile_default():
    answers = _answers(rerank={"type": "noul", "noul": 0.9})
    choice = await _choose(StubClient(answers))
    assert choice is not None
    assert choice.rerank is True


@pytest.mark.asyncio
async def test_low_confidence_uses_fallback():
    answers = _answers(profile={"type": "choice", "choice": "keywords", "confidence": 0.4})
    choice = await _choose(StubClient(answers))
    assert choice == StrategyChoice("semantic", "semantic", True, "fallback", None)


@pytest.mark.asyncio
async def test_invalid_answer_uses_fallback():
    choice = await _choose(StubClient(None))
    assert choice is not None
    assert choice.status == "fallback"


@pytest.mark.asyncio
async def test_no_fallback_returns_none():
    config = _config(fallback=None)
    assert await _choose(StubClient(None), config) is None


@pytest.mark.asyncio
async def test_unknown_profile_uses_fallback():
    answers = _answers(profile={"type": "choice", "choice": "other", "confidence": 0.99})
    choice = await _choose(StubClient(answers))
    assert choice is not None
    assert choice.status == "fallback"


@pytest.mark.asyncio
async def test_empty_query_returns_none():
    decision = StrategyDecision(_config(), client=StubClient(_answers()))
    assert await decision.choose("  ") is None


@pytest.mark.asyncio
async def test_out_of_range_confidence_uses_fallback():
    answers = _answers(profile={"type": "choice", "choice": "keywords", "confidence": 5.0})
    choice = await _choose(StubClient(answers))
    assert choice is not None
    assert choice.status == "fallback"


@pytest.mark.asyncio
async def test_confidence_absent_uses_probabilities():
    answers = _answers(
        profile={
            "type": "choice",
            "choice": "keywords",
            "probabilities": {"keywords": 0.9, "semantic": 0.1},
        }
    )
    choice = await _choose(StubClient(answers))
    assert choice is not None
    assert choice.profile == "keywords"
