# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""SearchService decision-gate factory."""

from types import SimpleNamespace

from openviking.service.search_service import SearchService
from openviking_cli.utils.config.decision_config import DecisionConfig


def _service(decision):
    fs = SimpleNamespace(retrieval_config=SimpleNamespace(decision=decision))
    return SearchService(viking_fs=fs)


def _active(**overrides):
    kwargs = {
        "enabled": True,
        "mode": "shadow",
        "api_base": "http://host",
        "api_key": "key",
        "models": {"input_gate": "m", "rewrite_gate": "m", "post_recall": "m"},
    }
    kwargs.update(overrides)
    return DecisionConfig(**kwargs)


def test_disabled_returns_none():
    assert _service(DecisionConfig()).decision_gates() is None


def test_enabled_mode_off_returns_none():
    assert _service(_active(mode="off")).decision_gates() is None


def test_enabled_shadow_builds_gates():
    gates = _service(_active()).decision_gates()
    assert gates is not None
    assert gates.mode == "shadow"


def test_unavailable_config_returns_none():
    # A config object that is not available (e.g. missing key) is ignored.
    fake = SimpleNamespace(is_available=lambda: False)
    assert _service(fake).decision_gates() is None
