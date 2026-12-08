# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Endpoint helpers shared by Jev configuration and clients."""

from typing import Optional
from urllib.parse import urlsplit, urlunsplit


def validate_jev_api_url(value: str) -> str:
    """Validate a complete request URL without changing its spelling."""
    try:
        url = urlsplit(value)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or any(character.isspace() for character in value)
        ):
            raise ValueError
        # Accessing port rejects malformed and out-of-range values.
        _ = url.port
    except ValueError:
        raise ValueError(
            "Jev api_url must be a complete http:// or https:// URL "
            "with a host and valid port, without whitespace"
        ) from None
    return value


def _append_systemone_path(path: str) -> str:
    """Complete a URL path with the System One endpoint, without double /v1."""
    if path.endswith("/systemone"):
        return path
    if path.endswith("/v1"):
        return f"{path}/systemone"
    return f"{path}/v1/systemone"


def resolve_jev_api_url(api_base: str, api_url: Optional[str] = None) -> str:
    """Prefer an explicit complete URL; otherwise normalize ``api_base``.

    An explicit ``api_url`` is validated and used unchanged. ``api_base`` may be
    a bare origin, a ``/v1`` base, or a complete URL; it is normalized to exactly
    one ``.../v1/systemone`` endpoint (a path already ending in ``/systemone`` is
    kept, and query strings are preserved).
    """
    if api_url is not None:
        return validate_jev_api_url(api_url)
    base = (api_base or "").strip()
    if not base:
        raise ValueError("Jev api_base must not be empty")
    base = base.rstrip("/")
    if "://" not in base:
        return _append_systemone_path(base)
    parts = urlsplit(base)
    path = _append_systemone_path(parts.path.rstrip("/"))
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))
