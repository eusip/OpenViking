# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Shared System One primitives."""

from types import SimpleNamespace

import pytest

from openviking.models.jev import (
    DEFAULT_SYSTEM_ONE_API_BASE,
    normalize_systemone_url,
    resolve_jev_target,
)


@pytest.mark.parametrize("api_base", ["", "   ", "\n\t"])
def test_normalize_rejects_empty_base(api_base):
    with pytest.raises(ValueError, match="must not be empty"):
        normalize_systemone_url(api_base)


@pytest.mark.parametrize(
    "api_base,expected",
    [
        # Bare origin, with and without a trailing slash.
        ("http://127.0.0.1:11434", "http://127.0.0.1:11434/v1/systemone"),
        ("http://127.0.0.1:11434/", "http://127.0.0.1:11434/v1/systemone"),
        # A /v1 base must not double the segment.
        ("http://127.0.0.1:11434/v1", "http://127.0.0.1:11434/v1/systemone"),
        ("http://127.0.0.1:11434/v1/", "http://127.0.0.1:11434/v1/systemone"),
        # A full endpoint is idempotent, with or without a trailing slash.
        ("http://127.0.0.1:11434/v1/systemone", "http://127.0.0.1:11434/v1/systemone"),
        (
            "http://127.0.0.1:11434/v1/systemone/",
            "http://127.0.0.1:11434/v1/systemone",
        ),
        # Custom path and the shipped provider bases.
        (
            "https://gateway.example.com/custom-jev",
            "https://gateway.example.com/custom-jev/v1/systemone",
        ),
        (
            "https://ai-gateway.vercel.sh/typesafe",
            "https://ai-gateway.vercel.sh/typesafe/v1/systemone",
        ),
        (
            "https://ai-gateway.vercel.sh/typesafe/v1/systemone",
            "https://ai-gateway.vercel.sh/typesafe/v1/systemone",
        ),
        ("https://api.typesafe.ai", "https://api.typesafe.ai/v1/systemone"),
        (
            "https://openrouter.ai/api/v1/systemone",
            "https://openrouter.ai/api/v1/systemone",
        ),
        # Any path ending in /systemone is a complete endpoint; do not rewrite it.
        ("https://host/api/v2/systemone", "https://host/api/v2/systemone"),
        ("https://host/systemone", "https://host/systemone"),
        # A query string or fragment is preserved.
        (
            "https://host/v1/systemone?tenant=1",
            "https://host/v1/systemone?tenant=1",
        ),
        ("https://host?tenant=1", "https://host/v1/systemone?tenant=1"),
    ],
)
def test_normalize_systemone_url(api_base, expected):
    assert normalize_systemone_url(api_base) == expected


def test_normalize_is_idempotent():
    once = normalize_systemone_url("https://decision.example.com")
    assert normalize_systemone_url(once) == once


def test_resolve_jev_target_unset_base_uses_default():
    config = SimpleNamespace(api_base=None, api_url=None, model=None, extra_headers=None)
    api_url, model, headers = resolve_jev_target(config)
    assert api_url == f"{DEFAULT_SYSTEM_ONE_API_BASE}/v1/systemone"
    assert model == "jev-latest"
    assert headers == {}


def test_resolve_jev_target_explicit_empty_base_is_not_defaulted():
    # An explicit empty base must not be replaced with the default host; the
    # resolver rejects it instead of sending the key elsewhere.
    config = SimpleNamespace(api_base="", api_url=None, model=None, extra_headers=None)
    with pytest.raises(ValueError, match="must not be empty"):
        resolve_jev_target(config)


def test_resolve_jev_target_explicit_api_url_wins_unchanged():
    config = SimpleNamespace(
        api_base="https://ignored.example.com",
        api_url="https://host/custom/systemone?tenant=1",
        model=None,
        extra_headers=None,
    )
    api_url, _, _ = resolve_jev_target(config)
    assert api_url == "https://host/custom/systemone?tenant=1"
