# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Unit tests for the async System One client (no network)."""

from unittest.mock import patch

import httpx
import pytest

from openviking.models.systemone_async import AsyncSystemOneClient, batch_noul_questions


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("error", request=None, response=None)

    def json(self):
        return self._payload


class FakeAsyncClient:
    response = FakeResponse({"answers": {"q": {"type": "noul", "noul": 0.8}}})
    error = None
    posted = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json):
        FakeAsyncClient.posted.append({"url": url, "json": json, "headers": self.kwargs})
        if FakeAsyncClient.error is not None:
            raise FakeAsyncClient.error
        return FakeAsyncClient.response


@pytest.fixture(autouse=True)
def _reset_fakes():
    FakeAsyncClient.response = FakeResponse({"answers": {"q": {"type": "noul", "noul": 0.8}}})
    FakeAsyncClient.error = None
    FakeAsyncClient.posted = []


@patch("openviking.models.systemone_async.httpx.AsyncClient", FakeAsyncClient)
@pytest.mark.asyncio
async def test_noul_returns_probability_and_sends_key():
    client = AsyncSystemOneClient(api_key="secret", api_base="http://host/v1")
    assert client.api_url == "http://host/v1/systemone"

    probability = await client.noul(model="m", state={"message": "q"}, instructions="is it?")

    assert probability == 0.8
    post = FakeAsyncClient.posted[0]
    assert post["url"] == "http://host/v1/systemone"
    assert post["headers"]["headers"]["Authorization"] == "Bearer secret"
    assert post["json"]["questions"]["q"]["instructions"] == "is it?"


@patch("openviking.models.systemone_async.httpx.AsyncClient", FakeAsyncClient)
@pytest.mark.asyncio
async def test_noul_invalid_probability_is_none():
    FakeAsyncClient.response = FakeResponse({"answers": {"q": {"type": "noul", "noul": 1.7}}})
    client = AsyncSystemOneClient(api_key="k", api_base="http://host")
    assert await client.noul(model="m", state={}, instructions="x") is None


@patch("openviking.models.systemone_async.httpx.AsyncClient", FakeAsyncClient)
@pytest.mark.asyncio
async def test_noul_transport_error_is_none():
    FakeAsyncClient.error = RuntimeError("boom")
    client = AsyncSystemOneClient(api_key="k", api_base="http://host")
    assert await client.noul(model="m", state={}, instructions="x") is None


@patch("openviking.models.systemone_async.httpx.AsyncClient", FakeAsyncClient)
@pytest.mark.asyncio
async def test_noul_many_maps_by_key():
    FakeAsyncClient.response = FakeResponse(
        {"answers": {"q0": {"type": "noul", "noul": 0.2}, "q1": {"type": "noul", "noul": 0.9}}}
    )
    client = AsyncSystemOneClient(api_key="k", api_base="http://host")
    questions = {
        "q0": {"type": "noul", "instructions": "a"},
        "q1": {"type": "noul", "instructions": "b"},
    }
    assert await client.noul_many(model="m", state={}, questions=questions) == {
        "q0": 0.2,
        "q1": 0.9,
    }


@patch("openviking.models.systemone_async.httpx.AsyncClient", FakeAsyncClient)
@pytest.mark.asyncio
async def test_noul_many_missing_answer_is_none():
    FakeAsyncClient.response = FakeResponse({"answers": {"q0": {"type": "noul", "noul": 0.2}}})
    client = AsyncSystemOneClient(api_key="k", api_base="http://host")
    questions = {
        "q0": {"type": "noul", "instructions": "a"},
        "q1": {"type": "noul", "instructions": "b"},
    }
    assert await client.noul_many(model="m", state={}, questions=questions) is None


def test_batch_noul_questions_isolates_documents():
    questions = batch_noul_questions(["doc a", "doc b"], template="Is it irrelevant?")
    assert set(questions) == {"q0", "q1"}
    assert questions["q0"]["instructions"]["candidate_document"] == "doc a"
    assert questions["q0"]["type"] == "noul"


def test_blank_api_base_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        AsyncSystemOneClient(api_key="k", api_base="")
