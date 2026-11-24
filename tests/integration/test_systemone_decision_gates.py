# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Live retrieval decision gates against a System One endpoint (env-gated)."""

import os
from urllib.parse import urlsplit

import httpx
import pytest

from openviking.models.jev import normalize_systemone_url
from openviking.retrieve.decision_gates import DecisionGates
from openviking_cli.utils.config.decision_config import DecisionConfig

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


def _gates(mode="shadow") -> DecisionGates:
    config = DecisionConfig(
        enabled=True,
        mode=mode,
        api_base=BASE,
        api_key=KEY,
        models={"input_gate": MODEL, "rewrite_gate": MODEL, "post_recall": MODEL},
        timeout_s=60.0,
    )
    return DecisionGates(config)


@requires_systemone
@pytest.mark.asyncio
async def test_input_gate_self_contained_message():
    gates = _gates()
    result = await gates.input("What is 17 * 23?")
    assert result.probability is not None
    assert 0.0 <= result.probability <= 1.0


@requires_systemone
@pytest.mark.asyncio
async def test_rewrite_gate_anaphoric_message():
    gates = _gates()
    result = await gates.rewrite("And for staging?")
    assert result.probability is not None


@requires_systemone
@pytest.mark.asyncio
async def test_recall_filter_flags_irrelevant_candidate():
    gates = _gates()
    probabilities, status = await gates.filter_recall(
        "how do I reset my password",
        [
            "To reset your password, open Settings > Security and click Reset.",
            "The office is closed on public holidays.",
        ],
    )
    assert status == "ok"
    assert probabilities is not None
    assert probabilities[1] > probabilities[0]


@pytest.mark.asyncio
async def test_gate_outage_fails_open():
    config = DecisionConfig(
        enabled=True,
        mode="shadow",
        api_base="http://127.0.0.1:1",
        api_key="key",
        models={"input_gate": MODEL, "rewrite_gate": MODEL, "post_recall": MODEL},
        timeout_s=2.0,
    )
    gates = DecisionGates(config)
    result = await gates.input("q")
    assert result.probability is None
    assert result.status == "failed"
