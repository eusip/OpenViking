# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Validation for the query-planner decision backend configuration."""

import pytest

from openviking_cli.utils.config.open_viking_config import OpenVikingConfig
from openviking_cli.utils.config.planner_decision_config import PlannerDecisionConfig


def _valid(**overrides):
    kwargs = {
        "enabled": True,
        "api_base": "http://host",
        "api_key": "key",
        "model": "m",
    }
    kwargs.update(overrides)
    return PlannerDecisionConfig(**kwargs)


def test_defaults_are_off_and_unavailable():
    config = PlannerDecisionConfig()
    assert config.enabled is False
    assert config.is_available() is False


def test_enabled_is_available():
    assert _valid().is_available() is True


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"api_base": None}, "requires 'api_base'"),
        ({"api_key": None}, "requires 'api_key'"),
        ({"model": None}, "requires 'model'"),
        ({"fallback_to_vlm": False}, "fallback_to_vlm must be true"),
    ],
)
def test_enabled_requires_endpoint_and_fallback(overrides, message):
    with pytest.raises(ValueError, match=message):
        _valid(**overrides)


def test_fallback_to_vlm_false_rejected_even_when_disabled():
    with pytest.raises(ValueError, match="fallback_to_vlm must be true"):
        PlannerDecisionConfig(enabled=False, fallback_to_vlm=False)


def test_disabled_block_may_hold_blank_placeholders():
    # A disabled block with templated/empty values must not break config load.
    config = PlannerDecisionConfig(enabled=False, api_base="", model="")
    assert config.is_available() is False


def test_blank_api_base_rejected_when_enabled():
    with pytest.raises(ValueError, match="api_base must not be empty"):
        _valid(api_base="   ")


def test_unknown_field_rejected():
    with pytest.raises(ValueError):
        PlannerDecisionConfig(unknown=True)


def test_openviking_config_parses_block():
    config = OpenVikingConfig.from_dict(
        {
            "query_planner_decision": {
                "enabled": True,
                "api_base": "http://host",
                "api_key": "key",
                "model": "m",
                "min_confidence": 0.9,
            }
        }
    )
    assert config.query_planner_decision is not None
    assert config.query_planner_decision.is_available() is True
    assert config.query_planner_decision.min_confidence == 0.9
