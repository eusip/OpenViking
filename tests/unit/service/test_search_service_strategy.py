# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""SearchService strategy factory and list-path application."""

from types import SimpleNamespace

import pytest

from openviking.retrieve.strategy_decision import StrategyChoice
from openviking.service.search_service import SearchService
from openviking_cli.utils.config.strategy_decision_config import StrategyDecisionConfig


def _config(**overrides):
    kwargs = {
        "enabled": True,
        "api_base": "http://host",
        "api_key": "key",
        "model": "m",
        "profiles": {
            "semantic": {"search_type": "semantic", "rerank": True},
            "keywords": {"search_type": "keywords", "rerank": False},
        },
        "fallback": "semantic",
    }
    kwargs.update(overrides)
    return StrategyDecisionConfig(**kwargs)


def _service(decision):
    fs = SimpleNamespace(retrieval_config=SimpleNamespace(strategy_decision=decision))
    return SearchService(viking_fs=fs)


def test_disabled_returns_none():
    assert _service(StrategyDecisionConfig()).strategy_decision() is None


def test_enabled_builds_decision():
    decision = _service(_config()).strategy_decision()
    assert decision is not None
    assert decision.model == "m"


class FakeStrategy:
    def __init__(self, choice, respect_explicit=True, raises=False):
        self.config = SimpleNamespace(respect_explicit=respect_explicit)
        self._choice = choice
        self._raises = raises

    async def choose(self, query):
        if self._raises:
            raise RuntimeError("boom")
        return self._choice


@pytest.mark.asyncio
async def test_search_applies_profile_when_default_semantic(monkeypatch):
    calls = {"search_type": None, "keywords": 0}

    async def fake_search(**kwargs):
        calls["search_type"] = kwargs["search_type"]
        return "result"

    async def ensure_keywords(ctx):
        calls["keywords"] += 1

    fs = SimpleNamespace(search=fake_search, retrieval_config=None)
    service = SearchService(viking_fs=fs)
    service.ensure_keywords_search_supported = ensure_keywords
    service.strategy_decision = lambda: FakeStrategy(
        StrategyChoice("keywords", "keywords", False, "ok")
    )

    result = await service.search("find ECONNREFUSED", ctx=None)

    assert result == "result"
    assert calls["search_type"] == "keywords"
    assert calls["keywords"] == 1


@pytest.mark.asyncio
async def test_search_keeps_explicit_search_type():
    calls = {"search_type": None}

    async def fake_search(**kwargs):
        calls["search_type"] = kwargs["search_type"]
        return "result"

    async def ensure_keywords(ctx):
        return None

    service = SearchService(viking_fs=SimpleNamespace(search=fake_search, retrieval_config=None))
    service.ensure_keywords_search_supported = ensure_keywords
    service.strategy_decision = lambda: FakeStrategy(
        StrategyChoice("keywords", "keywords", False, "ok")
    )

    await service.search("q", ctx=None, search_type="keywords")

    assert calls["search_type"] == "keywords"


@pytest.mark.asyncio
async def test_search_respect_explicit_false_allows_override():
    calls = {"search_type": None}

    async def fake_search(**kwargs):
        calls["search_type"] = kwargs["search_type"]
        return "result"

    service = SearchService(viking_fs=SimpleNamespace(search=fake_search, retrieval_config=None))
    service.ensure_keywords_search_supported = lambda ctx: None
    service.strategy_decision = lambda: FakeStrategy(
        StrategyChoice("semantic", "semantic", True, "ok"), respect_explicit=False
    )

    await service.search("q", ctx=None, search_type="keywords")

    assert calls["search_type"] == "semantic"


@pytest.mark.asyncio
async def test_search_strategy_error_fails_open():
    calls = {"search_type": None}

    async def fake_search(**kwargs):
        calls["search_type"] = kwargs["search_type"]
        return "result"

    service = SearchService(viking_fs=SimpleNamespace(search=fake_search, retrieval_config=None))
    service.strategy_decision = lambda: FakeStrategy(None, raises=True)

    await service.search("q", ctx=None)

    assert calls["search_type"] == "semantic"
