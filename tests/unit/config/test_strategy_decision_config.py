# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Validation for the retrieval-strategy policy configuration."""

import pytest

from openviking_cli.utils.config.open_viking_config import OpenVikingConfig
from openviking_cli.utils.config.strategy_decision_config import (
    StrategyDecisionConfig,
    StrategyProfile,
)


def _profiles():
    return {
        "semantic": {"search_type": "semantic", "rerank": True},
        "keywords": {"search_type": "keywords", "rerank": False},
    }


def _valid(**overrides):
    kwargs = {
        "enabled": True,
        "api_base": "http://host",
        "api_key": "key",
        "model": "m",
        "profiles": _profiles(),
        "fallback": "semantic",
    }
    kwargs.update(overrides)
    return StrategyDecisionConfig(**kwargs)


def test_defaults_off_and_unavailable():
    config = StrategyDecisionConfig()
    assert config.enabled is False
    assert config.is_available() is False


def test_enabled_is_available():
    config = _valid()
    assert config.is_available() is True
    assert config.profiles["keywords"].search_type == "keywords"


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"api_base": None}, "requires 'api_base'"),
        ({"api_key": None}, "requires 'api_key'"),
        ({"model": None}, "requires 'model'"),
        ({"profiles": {}}, "requires at least one profile"),
        ({"fallback": "other"}, "fallback must name a configured profile"),
    ],
)
def test_enabled_requires_endpoint_and_profiles(overrides, message):
    with pytest.raises(ValueError, match=message):
        _valid(**overrides)


def test_invalid_search_type_rejected():
    with pytest.raises(ValueError):
        StrategyProfile(search_type="vector")


def test_unknown_field_rejected():
    with pytest.raises(ValueError):
        StrategyDecisionConfig(unknown=True)


def test_openviking_config_parses_block():
    config = OpenVikingConfig.from_dict(
        {
            "retrieval": {
                "strategy_decision": {
                    "enabled": True,
                    "api_base": "http://host",
                    "api_key": "key",
                    "model": "m",
                    "profiles": _profiles(),
                    "fallback": "semantic",
                    "respect_explicit": False,
                }
            }
        }
    )
    decision = config.retrieval.strategy_decision
    assert decision.enabled is True
    assert decision.respect_explicit is False
    assert decision.profiles["semantic"].rerank is True
