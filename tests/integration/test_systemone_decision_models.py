# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Live System One decision-model integration (env-gated).

Set ``OPENVIKING_SYSTEMONE_BASE`` (e.g. a local oMLX endpoint) and
``OPENVIKING_SYSTEMONE_KEY`` to run these against a real server; optionally set
``OPENVIKING_SYSTEMONE_MODEL`` (default ``d3-mini-oQ8e``). The module skips when
the endpoint is unset, unreachable, or rejects the key.
"""

import os
from urllib.parse import urlsplit

import httpx
import pytest

from openviking.models.jev import normalize_systemone_url
from openviking.models.rerank.jev_rerank import JevRerankClient
from openviking.service.rule_jev import (
    RuleJevClient,
    RuleJevInput,
    ScenarioJevClient,
)
from openviking_cli.utils.config.jev_config import JevConfig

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
    """Skip when unconfigured; fail loudly when configured but unusable."""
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
    if resp.status_code == 401:
        pytest.fail("System One endpoint rejected OPENVIKING_SYSTEMONE_KEY")
    if resp.status_code != 200:
        pytest.fail(f"System One /v1/models returned {resp.status_code}")


requires_systemone = pytest.mark.usefixtures("systemone_ready")


def _jev_config() -> JevConfig:
    return JevConfig(provider="custom", api_key=KEY, api_base=BASE, model=MODEL)


@requires_systemone
@pytest.mark.parametrize("mode", ["noul", "choice"])
def test_rerank_orders_relevant_document_first(mode):
    client = JevRerankClient(api_key=KEY, model_name=MODEL, api_base=BASE, mode=mode, timeout=60)
    try:
        scores = client.rerank_batch(
            "how do I reset my password",
            [
                "The weather today is sunny and warm.",
                "To reset your password, open Settings > Security and click Reset.",
            ],
        )
    finally:
        client.close()

    assert scores is not None
    assert len(scores) == 2
    assert all(0.0 <= score <= 1.0 for score in scores)
    assert scores[1] > scores[0]


@requires_systemone
def test_rerank_choice_probabilities_normalized():
    client = JevRerankClient(
        api_key=KEY, model_name=MODEL, api_base=BASE, mode="choice", timeout=60
    )
    try:
        scores = client.rerank_batch(
            "deploy the service to production",
            [
                "Production deploys require approval and a green CI build.",
                "Our design system uses a 4px spacing grid.",
                "The office is closed on holidays.",
            ],
        )
    finally:
        client.close()

    assert scores is not None
    assert abs(sum(scores) - 1.0) < 0.05
    assert scores.index(max(scores)) == 0


@requires_systemone
def test_rule_judge_applies_and_exception():
    client = RuleJevClient.from_config(_jev_config())
    assert client is not None
    try:
        scores = client.judge_rules(
            "Deploy the production configuration to us-east-1.",
            [
                RuleJevInput(
                    name="Protect production configuration",
                    content="Obtain approval before changing production configuration.",
                    applies_when="The task changes production configuration.",
                    exception="The task is limited to read-only inspection.",
                )
            ],
        )
    finally:
        client.close()

    assert scores is not None
    assert scores[0].applies_when >= 0.5
    assert scores[0].exception <= 0.5


@requires_systemone
def test_scenario_judge_flags_unrelated():
    client = ScenarioJevClient.from_config(_jev_config())
    assert client is not None
    try:
        scores = client.judge_scenarios(
            "Debug the password reset flow in the login service.",
            [
                "Password reset requires email verification.",
                "Kubernetes ingress TLS renewal checklist.",
            ],
        )
    finally:
        client.close()

    assert scores is not None
    assert len(scores) == 2
    assert scores[1] > scores[0]


def test_unavailable_endpoint_fails_open():
    # A wrong port/base must return None without raising.
    client = JevRerankClient(
        api_key="key",
        model_name=MODEL,
        api_base="http://127.0.0.1:1",
        mode="noul",
        timeout=2.0,
    )
    try:
        assert client.rerank_batch("query", ["document"]) is None
    finally:
        client.close()
