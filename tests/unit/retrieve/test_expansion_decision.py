# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Query-expansion rewrite gate (unit, no network)."""

from types import SimpleNamespace

import pytest

from openviking.retrieve.context_assembler import expansion as expansion_impl
from openviking.retrieve.decision_gates import GateResult


class FakeSession:
    async def get_context_for_search(self, query):
        return {
            "latest_archive_overview": "earlier turns",
            "current_messages": [{"role": "user", "content": "hello"}],
        }


class FakeAnalyzer:
    calls = 0

    def __init__(self, **kwargs):
        pass

    async def analyze(self, **kwargs):
        FakeAnalyzer.calls += 1
        return SimpleNamespace(queries=[SimpleNamespace(query="planned query")])


class FakeDecision:
    def __init__(self, *, mode, probability=None, raises=False):
        self.mode = mode
        self.config = SimpleNamespace(threshold_skip=0.85)
        self._probability = probability
        self._raises = raises

    def mode_for(self, slot):
        return self.mode

    async def rewrite(self, message):
        if self._raises:
            raise RuntimeError("boom")
        return GateResult(self._probability, "ok")


@pytest.fixture(autouse=True)
def _patch_analyzer(monkeypatch):
    FakeAnalyzer.calls = 0
    monkeypatch.setattr(expansion_impl, "IntentAnalyzer", FakeAnalyzer)


@pytest.mark.asyncio
async def test_enforce_self_contained_skips_planner():
    queries, status = await expansion_impl.expand_queries(
        query="what is 2+2?",
        session=FakeSession(),
        decision=FakeDecision(mode="enforce", probability=0.95),
        planner=object(),
    )
    assert queries == ["what is 2+2?"]
    assert status == "skipped"
    assert FakeAnalyzer.calls == 0


@pytest.mark.asyncio
async def test_enforce_anaphoric_runs_planner():
    queries, status = await expansion_impl.expand_queries(
        query="and for staging?",
        session=FakeSession(),
        decision=FakeDecision(mode="enforce", probability=0.1),
        planner=object(),
    )
    assert queries == ["and for staging?", "planned query"]
    assert status == "used"
    assert FakeAnalyzer.calls == 1


@pytest.mark.asyncio
async def test_shadow_does_not_skip_planner():
    queries, status = await expansion_impl.expand_queries(
        query="what is 2+2?",
        session=FakeSession(),
        decision=FakeDecision(mode="shadow", probability=0.95),
        planner=object(),
    )
    assert status == "used"
    assert FakeAnalyzer.calls == 1


@pytest.mark.asyncio
async def test_gate_error_fails_open():
    queries, status = await expansion_impl.expand_queries(
        query="q",
        session=FakeSession(),
        decision=FakeDecision(mode="enforce", raises=True),
        planner=object(),
    )
    assert status == "used"
    assert FakeAnalyzer.calls == 1
