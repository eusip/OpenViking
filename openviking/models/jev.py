# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Shared primitives for Jev-compatible System One endpoints."""

from typing import Dict, Tuple
from urllib.parse import urlsplit, urlunsplit

MODE_NOUL = "noul"
MODE_CHOICE = "choice"
DEFAULT_SYSTEM_ONE_API_BASE = "https://api.typesafe.ai"
DEFAULT_SYSTEM_ONE_URL = f"{DEFAULT_SYSTEM_ONE_API_BASE}/v1/systemone"


def _append_systemone_path(path: str) -> str:
    """Append the missing endpoint segment to a URL path, preserving a full one.

    Any path already ending in ``/systemone`` (``/v1/systemone``,
    ``/api/v2/systemone``, ...) is a complete endpoint and is returned as-is; a
    ``/v1`` base gains ``/systemone``; anything else gains ``/v1/systemone``.
    """
    if path.endswith("/systemone"):
        return path
    if path.endswith("/v1"):
        return f"{path}/systemone"
    return f"{path}/v1/systemone"


def normalize_systemone_url(api_base: str) -> str:
    """Return the System One POST URL for a provider ``api_base``.

    Accepts a bare origin, a ``/v1`` base, or a full endpoint, and returns
    exactly one System One endpoint. A base whose path already ends in
    ``/systemone`` is treated as complete and left unchanged, so custom
    endpoints keep working; a query string or fragment is preserved.

    Raises ``ValueError`` for an empty or whitespace-only base so a missing
    endpoint never silently targets a default host.
    """
    raw = (api_base or "").strip()
    if not raw:
        raise ValueError("System One api_base must not be empty")

    if "://" not in raw:
        # Opaque base (no scheme): treat the whole string as the path.
        return _append_systemone_path(raw.rstrip("/"))

    parts = urlsplit(raw)
    path = _append_systemone_path(parts.path.rstrip("/"))
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def resolve_jev_target(config) -> Tuple[str, str, Dict[str, str]]:
    """Resolve a System One endpoint, model, and headers from supported configs."""
    if hasattr(config, "resolved_api_base"):
        return (
            config.resolved_api_base(),
            config.resolved_model(),
            config.resolved_extra_headers(),
        )

    # Distinguish an unset base (use the provider default) from an explicitly
    # empty one, which normalization rejects rather than silently redirecting to
    # the default host with the caller's key.
    api_base = config.api_base if config.api_base is not None else DEFAULT_SYSTEM_ONE_API_BASE
    default_model = "typesafe-ai/jev" if "ai-gateway.vercel.sh" in api_base else "jev-latest"
    return api_base, config.model or default_model, dict(config.extra_headers or {})


def validate_jev_probability(value: object, *, label: str = "Jev probability") -> float:
    """Validate and normalize one probability returned by System One."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"Invalid {label}: {value!r}")
    return float(value)
