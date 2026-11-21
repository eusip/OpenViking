# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Context-assembly integration of the strategy policy layer."""

from types import SimpleNamespace

import pytest

from openviking.retrieve.context_assembler import pipeline as pipeline_impl
from openviking.retrieve.context_assembler.params import AssembleParams
from openviking.retrieve.strategy_decision import StrategyChoice


class FakeStrategy:
    def __init__(self, choice, respect_explicit=True, raises=False):
        self.config = SimpleNamespace(respect_explicit=respect_explicit)
        self._choice = choice
        self._raises = raises

    async def choose(self, query):
        if self._raises:
            raise RuntimeError("boom")
        return self._choice


def _choice(search_type="keywords", rerank=False, status="ok", confidence=0.9):
    return StrategyChoice("keywords", search_type, rerank, status, confidence)


def _service(calls):
    async def ensure_keywords(ctx):
        calls["keywords_checked"] += 1
        return None

    return SimpleNamespace(
        search=SimpleNamespace(
            is_intent_enabled=lambda: True,
            ensure_keywords_search_supported=ensure_keywords,
        )
    )


@pytest.fixture
def patch_pipeline(monkeypatch):
    calls = {"gather": [], "keywords_checked": 0, "reranker": "unset"}

    async def fake_expand(**kwargs):
        return [kwargs["query"]], "off"

    async def fake_gather(**kwargs):
        calls["gather"].append(
            {"search_type": kwargs["search_type"], "reranker": kwargs["reranker"]}
        )
        return [], {}

    async def fake_ledger(**kwargs):
        return None

    def fake_plan(candidates, contents, **kwargs):
        return SimpleNamespace(entries=[], stats={})

    monkeypatch.setattr(pipeline_impl, "_decision_gates", lambda service: None)
    monkeypatch.setattr(pipeline_impl, "expand_queries", fake_expand)
    monkeypatch.setattr(pipeline_impl, "gather_candidates", fake_gather)
    monkeypatch.setattr(pipeline_impl.RecallLedger, "load", fake_ledger)
    monkeypatch.setattr(pipeline_impl, "plan_entries", fake_plan)
    monkeypatch.setattr(pipeline_impl, "render_context", lambda entries: "")
    monkeypatch.setattr(pipeline_impl, "needs_content", lambda *a, **k: False)
    monkeypatch.setattr(pipeline_impl, "oversized_abstract_needs_body", lambda *a, **k: False)
    return calls


async def _run(monkeypatch, service, params):
    return await pipeline_impl.assemble_context(service=service, ctx=None, params=params)


@pytest.mark.asyncio
async def test_default_semantic_is_replaced(monkeypatch, patch_pipeline):
    monkeypatch.setattr(
        pipeline_impl, "_strategy_decision", lambda service: FakeStrategy(_choice())
    )
    result = await _run(
        monkeypatch, _service(patch_pipeline), AssembleParams(query="find ECONNREFUSED")
    )
    assert patch_pipeline["keywords_checked"] == 1
    assert patch_pipeline["gather"][0]["search_type"] == "keywords"
    assert result.stats["strategy_decision"]["profile"] == "keywords"


@pytest.mark.asyncio
async def test_explicit_keywords_is_respected(monkeypatch, patch_pipeline):
    monkeypatch.setattr(
        pipeline_impl,
        "_strategy_decision",
        lambda service: FakeStrategy(_choice(search_type="semantic")),
    )
    await _run(
        monkeypatch,
        _service(patch_pipeline),
        AssembleParams(query="q", search_type="keywords"),
    )
    assert patch_pipeline["gather"][0]["search_type"] == "keywords"
    assert patch_pipeline["keywords_checked"] == 1


@pytest.mark.asyncio
async def test_respect_explicit_false_allows_override(monkeypatch, patch_pipeline):
    monkeypatch.setattr(
        pipeline_impl,
        "_strategy_decision",
        lambda service: FakeStrategy(_choice(search_type="semantic"), respect_explicit=False),
    )
    await _run(
        monkeypatch,
        _service(patch_pipeline),
        AssembleParams(query="q", search_type="keywords"),
    )
    assert patch_pipeline["gather"][0]["search_type"] == "semantic"
    assert patch_pipeline["keywords_checked"] == 0


@pytest.mark.asyncio
async def test_rerank_false_disables_configured_reranker(monkeypatch, patch_pipeline):
    monkeypatch.setattr(
        pipeline_impl, "_strategy_decision", lambda service: FakeStrategy(_choice(rerank=False))
    )
    monkeypatch.setattr(pipeline_impl, "_context_reranker", lambda service, params: object())
    await _run(monkeypatch, _service(patch_pipeline), AssembleParams(query="q"))
    assert patch_pipeline["gather"][0]["reranker"] is None


@pytest.mark.asyncio
async def test_rerank_true_keeps_configured_reranker(monkeypatch, patch_pipeline):
    reranker = object()
    monkeypatch.setattr(
        pipeline_impl, "_strategy_decision", lambda service: FakeStrategy(_choice(rerank=True))
    )
    monkeypatch.setattr(pipeline_impl, "_context_reranker", lambda service, params: reranker)
    await _run(monkeypatch, _service(patch_pipeline), AssembleParams(query="q"))
    assert patch_pipeline["gather"][0]["reranker"] is reranker


@pytest.mark.asyncio
async def test_choose_error_falls_open(monkeypatch, patch_pipeline):
    monkeypatch.setattr(
        pipeline_impl,
        "_strategy_decision",
        lambda service: FakeStrategy(None, raises=True),
    )
    result = await _run(monkeypatch, _service(patch_pipeline), AssembleParams(query="q"))
    assert patch_pipeline["gather"][0]["search_type"] == "semantic"
    assert result.stats["strategy_decision"] == {"status": "none"}


@pytest.mark.asyncio
async def test_filtered_text_query_still_uses_strategy(monkeypatch, patch_pipeline):
    monkeypatch.setattr(
        pipeline_impl, "_strategy_decision", lambda service: FakeStrategy(_choice())
    )
    await _run(
        monkeypatch,
        _service(patch_pipeline),
        AssembleParams(query="find ECONNREFUSED", filter={"context_type": "resource"}),
    )
    assert patch_pipeline["gather"][0]["search_type"] == "keywords"


@pytest.mark.asyncio
async def test_image_query_skips_strategy(monkeypatch, patch_pipeline):
    monkeypatch.setattr(
        pipeline_impl, "_strategy_decision", lambda service: FakeStrategy(_choice())
    )
    result = await _run(
        monkeypatch,
        _service(patch_pipeline),
        AssembleParams(query="q", image_url="data:image/png;base64,xxx"),
    )
    assert patch_pipeline["gather"][0]["search_type"] == "semantic"
    assert result.stats["strategy_decision"] == {"status": "none"}


@pytest.mark.asyncio
async def test_disabled_strategy_adds_no_stats(monkeypatch, patch_pipeline):
    monkeypatch.setattr(pipeline_impl, "_strategy_decision", lambda service: None)
    result = await _run(monkeypatch, _service(patch_pipeline), AssembleParams(query="q"))
    assert "strategy_decision" not in result.stats
