# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Context-assembly integration of the decision gates (monkeypatched internals)."""

from types import SimpleNamespace

import pytest

from openviking.retrieve.context_assembler import pipeline as pipeline_impl
from openviking.retrieve.context_assembler.params import AssembleParams
from openviking.retrieve.decision_gates import GateResult


class FakeGates:
    def __init__(self, *, mode="enforce", input_prob=0.0, filter_probs=(0.1, 0.95)):
        self.mode = mode
        self.config = SimpleNamespace(threshold_skip=0.85, threshold_drop=0.9)
        self._input_prob = input_prob
        self._filter_probs = None if filter_probs is None else list(filter_probs)

    def mode_for(self, slot):
        return self.mode

    async def input(self, query):
        return GateResult(self._input_prob, "ok" if self._input_prob is not None else "failed")

    async def rewrite(self, message):
        return GateResult(0.0, "ok")

    async def filter_recall(self, query, documents, uris=None):
        if self._filter_probs is None:
            return None, "failed"
        return self._filter_probs[: len(documents)], "ok"


def _candidate(uri, abstract):
    return SimpleNamespace(uri=uri, abstract=abstract, category="memory", origin="self", score=0.5)


def _service():
    return SimpleNamespace(search=SimpleNamespace(is_intent_enabled=lambda: True))


@pytest.fixture
def patch_pipeline(monkeypatch):
    calls = {
        "gather": 0,
        "planned": None,
        "candidates": [_candidate("viking://a", "alpha"), _candidate("viking://b", "beta")],
        "stats": {},
    }

    async def fake_expand(**kwargs):
        return [kwargs["query"]], "off"

    async def fake_gather(**kwargs):
        calls["gather"] += 1
        return list(calls["candidates"]), dict(calls["stats"])

    async def fake_ledger_load(**kwargs):
        return None

    def fake_plan(candidates, contents, **kwargs):
        calls["planned"] = len(candidates)
        return SimpleNamespace(entries=list(candidates), stats={})

    monkeypatch.setattr(pipeline_impl, "expand_queries", fake_expand)
    monkeypatch.setattr(pipeline_impl, "gather_candidates", fake_gather)
    monkeypatch.setattr(pipeline_impl.RecallLedger, "load", fake_ledger_load)
    monkeypatch.setattr(pipeline_impl, "plan_entries", fake_plan)
    monkeypatch.setattr(pipeline_impl, "render_context", lambda entries: "")
    monkeypatch.setattr(pipeline_impl, "needs_content", lambda *a, **k: False)
    monkeypatch.setattr(pipeline_impl, "oversized_abstract_needs_body", lambda *a, **k: False)
    return calls


@pytest.mark.asyncio
async def test_enforce_input_gate_skips_retrieval(monkeypatch, patch_pipeline):
    monkeypatch.setattr(
        pipeline_impl, "_decision_gates", lambda service: FakeGates(input_prob=0.95)
    )
    result = await pipeline_impl.assemble_context(
        service=_service(), ctx=None, params=AssembleParams(query="what is 2+2?")
    )
    assert result.entries == []
    assert result.stats["decision"]["input_gate"]["skipped"] is True
    assert patch_pipeline["gather"] == 0


@pytest.mark.asyncio
async def test_shadow_input_gate_does_not_skip(monkeypatch, patch_pipeline):
    monkeypatch.setattr(
        pipeline_impl,
        "_decision_gates",
        lambda service: FakeGates(mode="shadow", input_prob=0.95),
    )
    result = await pipeline_impl.assemble_context(
        service=_service(), ctx=None, params=AssembleParams(query="what is 2+2?")
    )
    assert len(result.entries) == 2
    assert result.stats["decision"]["input_gate"]["skipped"] is False
    assert patch_pipeline["gather"] == 1


@pytest.mark.asyncio
async def test_gate_outage_is_fail_open(monkeypatch, patch_pipeline):
    monkeypatch.setattr(
        pipeline_impl,
        "_decision_gates",
        lambda service: FakeGates(input_prob=None, filter_probs=None),
    )
    result = await pipeline_impl.assemble_context(
        service=_service(), ctx=None, params=AssembleParams(query="q")
    )
    assert len(result.entries) == 2
    assert result.stats["decision"]["input_gate"]["status"] == "failed"
    assert result.stats["decision"]["post_recall"]["status"] == "failed"


@pytest.mark.asyncio
async def test_enforce_post_recall_filter_drops_irrelevant(monkeypatch, patch_pipeline):
    monkeypatch.setattr(pipeline_impl, "_decision_gates", lambda service: FakeGates(input_prob=0.0))
    result = await pipeline_impl.assemble_context(
        service=_service(), ctx=None, params=AssembleParams(query="q")
    )
    assert patch_pipeline["planned"] == 1
    assert result.stats["decision"]["post_recall"]["dropped"] == 1


@pytest.mark.asyncio
async def test_disabled_gates_leave_stats_unchanged(monkeypatch, patch_pipeline):
    monkeypatch.setattr(pipeline_impl, "_decision_gates", lambda service: None)
    result = await pipeline_impl.assemble_context(
        service=_service(), ctx=None, params=AssembleParams(query="q")
    )
    assert len(result.entries) == 2
    assert "decision" not in result.stats


@pytest.mark.asyncio
async def test_dedup_request_bypasses_input_gate(monkeypatch, patch_pipeline):
    monkeypatch.setattr(
        pipeline_impl, "_decision_gates", lambda service: FakeGates(input_prob=0.95)
    )
    result = await pipeline_impl.assemble_context(
        service=_service(),
        ctx=None,
        params=AssembleParams(query="q", session_id="s", dedup_turns=3),
    )
    assert patch_pipeline["gather"] == 1
    assert result.stats["decision"]["input_gate"]["status"] == "bypassed"
    assert result.stats["decision"]["input_gate"]["skipped"] is False


@pytest.mark.asyncio
async def test_post_recall_skipped_when_rerank_was_used(monkeypatch, patch_pipeline):
    patch_pipeline["stats"] = {"rerank": {"used": True, "candidates": 2}}
    monkeypatch.setattr(pipeline_impl, "_decision_gates", lambda service: FakeGates(input_prob=0.0))
    result = await pipeline_impl.assemble_context(
        service=_service(), ctx=None, params=AssembleParams(query="q")
    )
    assert result.stats["decision"]["post_recall"]["status"] == "skipped_rerank"
    assert patch_pipeline["planned"] == 2


@pytest.mark.asyncio
async def test_post_recall_runs_when_rerank_fell_back(monkeypatch, patch_pipeline):
    patch_pipeline["stats"] = {"rerank": {"used": False, "candidates": 2}}
    monkeypatch.setattr(pipeline_impl, "_decision_gates", lambda service: FakeGates(input_prob=0.0))
    result = await pipeline_impl.assemble_context(
        service=_service(), ctx=None, params=AssembleParams(query="q")
    )
    assert result.stats["decision"]["post_recall"]["dropped"] == 1
    assert patch_pipeline["planned"] == 1


@pytest.mark.asyncio
async def test_post_recall_empty_abstracts_are_not_judged(monkeypatch, patch_pipeline):
    patch_pipeline["candidates"] = [_candidate("viking://a", ""), _candidate("viking://b", "  ")]
    monkeypatch.setattr(pipeline_impl, "_decision_gates", lambda service: FakeGates(input_prob=0.0))
    result = await pipeline_impl.assemble_context(
        service=_service(), ctx=None, params=AssembleParams(query="q")
    )
    assert result.stats["decision"]["post_recall"]["status"] == "skipped_empty"
    assert patch_pipeline["planned"] == 2


@pytest.mark.asyncio
async def test_post_recall_maps_indices_with_empty_abstract(monkeypatch, patch_pipeline):
    patch_pipeline["candidates"] = [
        _candidate("viking://a", "alpha"),
        _candidate("viking://b", ""),
        _candidate("viking://c", "gamma"),
    ]
    monkeypatch.setattr(
        pipeline_impl,
        "_decision_gates",
        lambda service: FakeGates(input_prob=0.0, filter_probs=(0.1, 0.95)),
    )
    result = await pipeline_impl.assemble_context(
        service=_service(), ctx=None, params=AssembleParams(query="q")
    )
    # The judged documents are a and c; c is dropped, the unjudged b is kept.
    assert patch_pipeline["planned"] == 2
    assert result.stats["decision"]["post_recall"]["dropped"] == 1


@pytest.mark.asyncio
async def test_shadow_post_recall_filter_reports_would_drop(monkeypatch, patch_pipeline):
    monkeypatch.setattr(
        pipeline_impl,
        "_decision_gates",
        lambda service: FakeGates(mode="shadow", input_prob=0.0),
    )
    result = await pipeline_impl.assemble_context(
        service=_service(), ctx=None, params=AssembleParams(query="q")
    )
    assert patch_pipeline["planned"] == 2
    assert result.stats["decision"]["post_recall"]["would_drop"] == 1
