# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Decision-model query planner (stub client, no network)."""

import pytest

from openviking.retrieve.planner_decision import DecisionQueryPlanner
from openviking_cli.retrieve.types import ContextType
from openviking_cli.utils.config.planner_decision_config import PlannerDecisionConfig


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
    }
    kwargs.update(overrides)
    return PlannerDecisionConfig(**kwargs)


def _answers(**overrides):
    answers = {
        "self_contained": {"type": "noul", "noul": 0.95},
        "context_type": {
            "type": "choice",
            "choice": "memory",
            "confidence": 0.92,
            "probabilities": {"memory": 0.92, "resource": 0.05},
        },
        "priority": {"type": "score", "score": 2},
    }
    answers.update(overrides)
    return answers


async def _analyze(client, *, message="Where is the billing service?", context_type=None):
    planner = DecisionQueryPlanner(_config(), client=client)
    return await planner.analyze(
        compression_summary="summary",
        messages=[],
        current_message=message,
        context_type=context_type,
    )


@pytest.mark.asyncio
async def test_decision_plan_maps_fields():
    client = StubClient(_answers())
    plan = await _analyze(client)
    assert plan is not None
    assert len(plan.queries) == 1
    query = plan.queries[0]
    assert query.query == "Where is the billing service?"
    assert query.context_type == ContextType.MEMORY
    assert query.priority == 4  # score index 2 + 2
    assert plan.reasoning == "decision_planner"
    assert client.calls[0]["model"] == "m"


@pytest.mark.asyncio
async def test_not_self_contained_falls_back():
    plan = await _analyze(StubClient(_answers(self_contained={"type": "noul", "noul": 0.2})))
    assert plan is None


@pytest.mark.asyncio
async def test_context_type_none_falls_back():
    answers = _answers(context_type={"type": "choice", "choice": "none", "confidence": 0.95})
    assert await _analyze(StubClient(answers)) is None


@pytest.mark.asyncio
async def test_low_choice_confidence_falls_back():
    answers = _answers(context_type={"type": "choice", "choice": "memory", "confidence": 0.5})
    assert await _analyze(StubClient(answers)) is None


@pytest.mark.asyncio
async def test_constrained_context_type_skips_choice_question():
    client = StubClient(_answers())
    plan = await _analyze(client, context_type=ContextType.SKILL)
    assert plan is not None
    assert plan.queries[0].context_type == ContextType.SKILL
    assert "context_type" not in client.calls[0]["questions"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answers",
    [
        None,
        _answers(self_contained={"type": "choice"}),
        _answers(priority={"type": "noul", "noul": 0.9}),
        _answers(context_type={"type": "choice", "choice": "unknown", "confidence": 0.99}),
    ],
)
async def test_malformed_answers_fall_back(answers):
    assert await _analyze(StubClient(answers)) is None


@pytest.mark.asyncio
async def test_priority_is_clamped():
    planner = DecisionQueryPlanner(
        _config(), client=StubClient(_answers(priority={"type": "score", "score": 99}))
    )
    plan = await planner.analyze(compression_summary="", messages=[], current_message="q")
    assert plan.queries[0].priority == 10


@pytest.mark.asyncio
async def test_empty_message_falls_back():
    planner = DecisionQueryPlanner(_config(), client=StubClient(_answers()))
    assert await planner.analyze(compression_summary="", messages=[], current_message="  ") is None


@pytest.mark.asyncio
async def test_float_score_maps_to_priority():
    # The live protocol returns the expected index as a float.
    plan = await _analyze(StubClient(_answers(priority={"type": "score", "score": 1.2381})))
    assert plan is not None
    assert plan.queries[0].priority == 3


@pytest.mark.asyncio
async def test_confidence_absent_uses_probabilities():
    answers = _answers(
        context_type={
            "type": "choice",
            "choice": "memory",
            "probabilities": {"memory": 0.9, "resource": 0.1},
        }
    )
    plan = await _analyze(StubClient(answers))
    assert plan is not None
    assert plan.queries[0].context_type == ContextType.MEMORY


@pytest.mark.asyncio
async def test_confidence_absent_non_max_choice_falls_back():
    answers = _answers(
        context_type={
            "type": "choice",
            "choice": "memory",
            "probabilities": {"memory": 0.2, "resource": 0.8},
        }
    )
    assert await _analyze(StubClient(answers)) is None


@pytest.mark.asyncio
async def test_malformed_probabilities_fall_back():
    answers = _answers(context_type={"type": "choice", "choice": "memory", "probabilities": [1]})
    assert await _analyze(StubClient(answers)) is None


@pytest.mark.asyncio
async def test_min_confidence_boundary_is_inclusive():
    planner = DecisionQueryPlanner(
        _config(min_confidence=0.8),
        client=StubClient(
            _answers(
                self_contained={"type": "noul", "noul": 0.8},
                context_type={"type": "choice", "choice": "memory", "confidence": 0.8},
            )
        ),
    )
    plan = await planner.analyze(compression_summary="", messages=[], current_message="q")
    assert plan is not None


@pytest.mark.asyncio
async def test_constrained_context_type_still_requires_self_contained():
    answers = _answers(self_contained={"type": "noul", "noul": 0.2})
    assert await _analyze(StubClient(answers), context_type=ContextType.SKILL) is None


@pytest.mark.asyncio
async def test_non_finite_score_falls_back():
    assert (
        await _analyze(StubClient(_answers(priority={"type": "score", "score": float("nan")})))
        is None
    )


@pytest.mark.asyncio
async def test_unhashable_choice_falls_back():
    answers = _answers(
        context_type={"type": "choice", "choice": ["memory"], "probabilities": {"memory": 0.9}}
    )
    assert await _analyze(StubClient(answers)) is None


@pytest.mark.asyncio
async def test_non_finite_noul_falls_back():
    answers = _answers(self_contained={"type": "noul", "noul": float("nan")})
    assert await _analyze(StubClient(answers)) is None


def test_build_returns_none_when_construction_fails(monkeypatch):
    from types import SimpleNamespace

    from openviking.retrieve import planner_decision
    from openviking_cli.utils import config as config_pkg

    monkeypatch.setattr(
        config_pkg,
        "get_openviking_config",
        lambda: SimpleNamespace(query_planner_decision=_config()),
    )

    def _raise(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(planner_decision, "DecisionQueryPlanner", _raise)
    assert planner_decision.build_query_planner_decision() is None


def test_build_returns_none_when_config_absent(monkeypatch):
    from types import SimpleNamespace

    from openviking.retrieve import planner_decision
    from openviking_cli.utils import config as config_pkg

    monkeypatch.setattr(
        config_pkg,
        "get_openviking_config",
        lambda: SimpleNamespace(query_planner_decision=None),
    )
    assert planner_decision.build_query_planner_decision() is None


def test_build_returns_none_when_disabled(monkeypatch):
    from types import SimpleNamespace

    from openviking.retrieve import planner_decision
    from openviking_cli.utils import config as config_pkg

    monkeypatch.setattr(
        config_pkg,
        "get_openviking_config",
        lambda: SimpleNamespace(query_planner_decision=PlannerDecisionConfig()),
    )
    assert planner_decision.build_query_planner_decision() is None


def test_build_returns_planner_when_available(monkeypatch):
    from types import SimpleNamespace

    from openviking.retrieve import planner_decision
    from openviking_cli.utils import config as config_pkg

    monkeypatch.setattr(
        config_pkg,
        "get_openviking_config",
        lambda: SimpleNamespace(query_planner_decision=_config()),
    )
    planner = planner_decision.build_query_planner_decision()
    assert planner is not None
    assert planner.model == "m"
