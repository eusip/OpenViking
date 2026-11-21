# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Live retrieval-strategy decision against a System One endpoint (env-gated)."""

import os
from urllib.parse import urlsplit

import httpx
import pytest

from openviking.models.jev import normalize_systemone_url
from openviking.retrieve.strategy_decision import StrategyDecision
from openviking_cli.utils.config.strategy_decision_config import (
    StrategyDecisionConfig,
    StrategyProfile,
)

pytestmark = pytest.mark.integration

BASE = os.environ.get("OPENVIKING_SYSTEMONE_BASE", "").rstrip("/")
KEY = os.environ.get("OPENVIKING_SYSTEMONE_KEY", "")
MODEL = os.environ.get("OPENVIKING_SYSTEMONE_MODEL", "d3-mini-oQ8e")
ENV_SET = bool(BASE and KEY)

PROFILES = {
    "semantic": StrategyProfile(search_type="semantic", rerank=True),
    "keywords": StrategyProfile(search_type="keywords", rerank=False),
}


def _origin() -> str:
    parts = urlsplit(normalize_systemone_url(BASE))
    return f"{parts.scheme}://{parts.netloc}" if parts.netloc else BASE


@pytest.fixture(scope="session")
def systemone_ready():
    if not ENV_SET:
        pytest.skip("OPENVIKING_SYSTEMONE_BASE/KEY unset")
    try:
        resp = httpx.get(
            f"{_origin()}/v1/models",
            headers={"Authorization": f"Bearer {KEY}"},
            timeout=5.0,
        )
    except Exception as exc:  # noqa: BLE001 - surface misconfiguration
        pytest.fail(f"System One endpoint unreachable: {exc}")
    if resp.status_code != 200:
        pytest.fail(f"System One /v1/models returned {resp.status_code}")


requires_systemone = pytest.mark.usefixtures("systemone_ready")


def _decision(api_base=BASE) -> StrategyDecision:
    config = StrategyDecisionConfig(
        enabled=True,
        api_base=api_base,
        api_key=KEY or "key",
        model=MODEL,
        min_confidence=0.5,
        timeout_s=60.0,
        profiles=PROFILES,
        fallback="semantic",
    )
    return StrategyDecision(config)


@requires_systemone
@pytest.mark.asyncio
async def test_choose_returns_configured_profile():
    choice = await _decision().choose(
        "Find the exact error string 'ECONNREFUSED 127.0.0.1:5432' in the docs."
    )
    assert choice is not None
    assert choice.profile in PROFILES
    assert choice.search_type in {"semantic", "keywords"}
    assert isinstance(choice.rerank, bool)


@requires_systemone
@pytest.mark.asyncio
async def test_semantic_query_does_not_pick_keywords_with_high_confidence():
    choice = await _decision().choose(
        "What are the tradeoffs of eventual consistency in distributed systems?"
    )
    assert choice is not None
    # A confident keyword pick here would be wrong; a semantic or fallback is fine.
    if choice.status == "ok":
        assert choice.search_type == "semantic"


@pytest.mark.asyncio
async def test_outage_uses_fallback():
    choice = await _decision(api_base="http://127.0.0.1:1").choose("q")
    assert choice is not None
    assert choice.status == "fallback"
    assert choice.profile == "semantic"
