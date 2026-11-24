# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Validation for the retrieval decision-gate configuration."""

import pytest

from openviking_cli.utils.config.decision_config import DecisionConfig
from openviking_cli.utils.config.open_viking_config import OpenVikingConfig


def _models():
    return {"input_gate": "m", "rewrite_gate": "m", "post_recall": "m"}


def _valid(**overrides):
    kwargs = {
        "enabled": True,
        "mode": "enforce",
        "api_base": "http://host",
        "api_key": "key",
        "models": _models(),
    }
    kwargs.update(overrides)
    return DecisionConfig(**kwargs)


def test_defaults_are_off_and_unavailable():
    config = DecisionConfig()
    assert config.enabled is False
    assert config.mode == "off"
    assert config.is_active() is False
    assert config.is_available() is False


def test_dead_knobs_are_not_configurable():
    with pytest.raises(ValueError):
        DecisionConfig(provider="custom")
    with pytest.raises(ValueError):
        DecisionConfig(fail_open=False)


def test_enabled_config_is_available():
    config = _valid(mode="shadow")
    assert config.is_active() is True
    assert config.is_available() is True


def test_enabled_with_mode_off_is_inactive_without_requiring_fields():
    config = DecisionConfig(enabled=True, mode="off")
    assert config.is_active() is False


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"api_key": None}, "requires 'api_key'"),
        ({"api_base": None}, "requires 'api_base'"),
        ({"models": {"input_gate": "m"}}, "missing required slots"),
    ],
)
def test_enabled_requires_endpoint_and_models(overrides, message):
    with pytest.raises(ValueError, match=message):
        _valid(**overrides)


def test_blank_api_base_rejected():
    with pytest.raises(ValueError, match="api_base must not be empty"):
        DecisionConfig(api_base="   ")


@pytest.mark.parametrize("field", ["threshold_skip", "threshold_drop"])
def test_threshold_validation(field):
    with pytest.raises(ValueError):
        DecisionConfig(**{field: 1.5})


def test_unknown_field_rejected():
    with pytest.raises(ValueError):
        DecisionConfig(enabled=False, unknown_field=True)


def test_openviking_config_parses_decision_block():
    config = OpenVikingConfig.from_dict(
        {
            "retrieval": {
                "decision": {
                    "enabled": True,
                    "mode": "enforce",
                    "api_base": "http://host",
                    "api_key": "key",
                    "models": _models(),
                }
            }
        }
    )
    assert config.retrieval.decision.enabled is True
    assert config.retrieval.decision.mode == "enforce"
    assert config.retrieval.decision.models.input_gate == "m"
