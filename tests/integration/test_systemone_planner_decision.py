# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Live decision query planner against a System One endpoint (env-gated)."""

import os
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import pytest

from openviking.models.jev import normalize_systemone_url
from openviking.retrieve.planner_decision import DecisionQueryPlanner
from openviking_cli.retrieve.types import ContextType, QueryPlan
from openviking_cli.utils.config.planner_decision_config import PlannerDecisionConfig

pytestmark = pytest.mark.integration

BASE = os.environ.get("OPENVIKING_SYSTEMONE_BASE", "").rstrip("/")
KEY = os.environ.get("OPENVIKING_SYSTEMONE_KEY", "")
MODEL = os.environ.get("OPENVIKING_SYSTEMONE_MODEL", "d3-mini-oQ8e")
ENV_SET = bool(BASE and KEY)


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


def _planner(api_base=BASE, min_confidence=0.5, api_key=None) -> DecisionQueryPlanner:
    config = PlannerDecisionConfig(
        enabled=True,
        api_base=api_base,
        api_key=api_key or KEY or "key",
        model=MODEL,
        min_confidence=min_confidence,
        timeout_s=60.0,
    )
    return DecisionQueryPlanner(config)


@requires_systemone
@pytest.mark.asyncio
async def test_self_contained_constrained_query_produces_plan():
    # A self-contained message with a constrained context type needs no Choice
    # question, so a working backend must return a plan.
    message = "Find the deployment manifest for the billing service."
    plan = await _planner().analyze(
        compression_summary="",
        messages=[],
        current_message=message,
        context_type=ContextType.RESOURCE,
    )
    assert isinstance(plan, QueryPlan)
    query = plan.queries[0]
    assert query.query == message
    assert query.context_type == ContextType.RESOURCE
    assert 2 <= query.priority <= 10
    assert plan.reasoning == "decision_planner"


@requires_systemone
@pytest.mark.asyncio
async def test_anaphoric_message_falls_back():
    plan = await _planner().analyze(
        compression_summary="",
        messages=[SimpleNamespace(role="user", content="We deployed to staging.")],
        current_message="What did I say earlier?",
    )
    assert plan is None


@pytest.mark.asyncio
async def test_outage_falls_back():
    planner = _planner(api_base="http://127.0.0.1:1", api_key="key")
    plan = await planner.analyze(
        compression_summary="",
        messages=[SimpleNamespace(role="user", content="earlier")],
        current_message="q",
    )
    assert plan is None
