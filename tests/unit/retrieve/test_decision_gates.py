# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Unit tests for the retrieval decision gates (stub client, no network)."""

import pytest

from openviking.retrieve.decision_gates import (
    DecisionGates,
    GateResult,
    input_gate,
    recall_filter,
    rewrite_gate,
)
from openviking_cli.utils.config.decision_config import DecisionConfig


class StubClient:
    def __init__(self, *, noul=None, many=None):
        self._noul = noul
        self._many = many
        self.noul_calls = []
        self.many_calls = []

    async def noul(self, **kwargs):
        self.noul_calls.append(kwargs)
        return self._noul

    async def noul_many(self, **kwargs):
        self.many_calls.append(kwargs)
        return self._many


def _config(mode="enforce", modes=None):
    return DecisionConfig(
        enabled=True,
        mode=mode,
        modes=modes or {},
        api_base="http://127.0.0.1:1",
        api_key="key",
        models={"input_gate": "m", "rewrite_gate": "m", "post_recall": "m"},
    )


@pytest.mark.asyncio
async def test_input_gate_returns_probability():
    client = StubClient(noul=0.2)
    result = await input_gate(client, "what is 2+2?", model="m")
    assert result == GateResult(0.2, "ok")
    assert client.noul_calls[0]["state"] == {"messages": ["what is 2+2?"]}
    assert client.noul_calls[0]["instructions"]["message_index"] == 0


@pytest.mark.asyncio
async def test_input_gate_failure_is_none():
    result = await input_gate(StubClient(noul=None), "q", model="m")
    assert result == GateResult(None, "failed")
    assert result.acted(0.5) is False


@pytest.mark.asyncio
async def test_rewrite_gate_returns_probability():
    result = await rewrite_gate(StubClient(noul=0.93), "continue", model="m")
    assert result.probability == 0.93
    assert result.acted(0.9) is True


@pytest.mark.asyncio
async def test_recall_filter_maps_questions_in_order():
    client = StubClient(many={"q0": 0.1, "q1": 0.95})
    probabilities, status = await recall_filter(client, "query", ["a", "b"], model="m")
    assert probabilities == [0.1, 0.95]
    assert status == "ok"
    questions = client.many_calls[0]["questions"]
    assert questions["q0"]["type"] == "noul"
    assert questions["q0"]["instructions"]["candidate_document"] == "a"


@pytest.mark.asyncio
async def test_recall_filter_includes_uri_when_given():
    client = StubClient(many={"q0": 0.5})
    await recall_filter(client, "query", ["doc"], model="m", uris=["viking://user/x/memories/a.md"])
    instructions = client.many_calls[0]["questions"]["q0"]["instructions"]
    assert instructions["candidate_uri"] == "viking://user/x/memories/a.md"


@pytest.mark.asyncio
async def test_recall_filter_empty_documents():
    probabilities, status = await recall_filter(StubClient(), "query", [], model="m")
    assert probabilities == []
    assert status == "ok"


@pytest.mark.asyncio
async def test_recall_filter_failure_is_none():
    probabilities, status = await recall_filter(StubClient(many=None), "query", ["a"], model="m")
    assert probabilities is None
    assert status == "failed"


def test_mode_for_falls_back_to_default_and_honors_override():
    cfg = _config(mode="shadow", modes={"input_gate": "enforce"})
    assert cfg.mode_for("input_gate") == "enforce"
    assert cfg.mode_for("post_recall") == "shadow"
    assert cfg.is_active() is True


def test_mode_for_all_off_is_inactive():
    cfg = _config(mode="off", modes={"input_gate": "off"})
    assert cfg.is_active() is False


@pytest.mark.asyncio
async def test_decision_gates_uses_distinct_per_slot_models():
    stub = StubClient(noul=0.1)
    config = _config()
    config.models.input_gate = "input-model"
    config.models.rewrite_gate = "rewrite-model"
    gates = DecisionGates(config, client=stub)
    await gates.input("q")
    await gates.rewrite("q")
    assert stub.noul_calls[0]["model"] == "input-model"
    assert stub.noul_calls[1]["model"] == "rewrite-model"
