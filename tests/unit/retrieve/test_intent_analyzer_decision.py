# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""IntentAnalyzer decision-first integration with VLM fallback."""

import json
from types import SimpleNamespace

import pytest

from openviking.retrieve.intent_analyzer import IntentAnalyzer
from openviking_cli.retrieve.types import ContextType, QueryPlan, TypedQuery


class FakeVLM:
    model = "test-planner"

    def __init__(self):
        self.calls = 0

    async def get_completion_async(self, prompt):
        self.calls += 1
        return json.dumps(
            {
                "queries": [
                    {
                        "query": "vlm query",
                        "context_type": "resource",
                        "intent": "",
                        "priority": 3,
                    }
                ]
            }
        )


class FakeDecision:
    def __init__(self, plan=None, raises=False):
        self.plan = plan
        self.raises = raises

    async def analyze(self, **kwargs):
        if self.raises:
            raise RuntimeError("boom")
        return self.plan


def _messages():
    return [SimpleNamespace(role="user", content="earlier turn")]


def _plan():
    return QueryPlan(
        queries=[
            TypedQuery(
                query="decision query", context_type=ContextType.MEMORY, intent="", priority=4
            )
        ],
        session_context="ctx",
        reasoning="decision_planner",
    )


@pytest.mark.asyncio
async def test_decision_plan_is_returned_first():
    vlm = FakeVLM()
    analyzer = IntentAnalyzer(query_planner=vlm, decision_planner=FakeDecision(_plan()))
    plan = await analyzer.analyze(compression_summary="", messages=_messages(), current_message="q")
    assert plan.reasoning == "decision_planner"
    assert plan.queries[0].query == "decision query"
    assert vlm.calls == 0


@pytest.mark.asyncio
async def test_none_falls_back_to_vlm():
    vlm = FakeVLM()
    analyzer = IntentAnalyzer(query_planner=vlm, decision_planner=FakeDecision(None))
    plan = await analyzer.analyze(compression_summary="", messages=_messages(), current_message="q")
    assert plan.queries[0].query == "vlm query"
    assert vlm.calls == 1


@pytest.mark.asyncio
async def test_decision_error_falls_back_to_vlm():
    vlm = FakeVLM()
    analyzer = IntentAnalyzer(query_planner=vlm, decision_planner=FakeDecision(raises=True))
    plan = await analyzer.analyze(compression_summary="", messages=_messages(), current_message="q")
    assert plan.queries[0].query == "vlm query"
    assert vlm.calls == 1


@pytest.mark.asyncio
async def test_no_decision_planner_uses_vlm():
    vlm = FakeVLM()
    analyzer = IntentAnalyzer(query_planner=vlm)
    plan = await analyzer.analyze(compression_summary="", messages=_messages(), current_message="q")
    assert plan.queries[0].query == "vlm query"
