# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Configuration for the retrieval-strategy decision layer.

A decision model picks a named, pre-calibrated profile (search type and a rerank
preference) per query. The model chooses only a profile name; the weights and
resource choices live in this config so behavior stays auditable. Off by default
and fail-open.
"""

from typing import Dict, Literal, Optional

from pydantic import BaseModel, Field, model_validator

# Must match the retrieval layer's supported types (openviking.core.retrieval_types).
SearchTypeName = Literal["semantic", "keywords"]


class StrategyProfile(BaseModel):
    """One pre-calibrated retrieval profile."""

    search_type: SearchTypeName = Field(description="Retrieval mode for this profile")
    rerank: bool = Field(
        default=True, description="Whether this profile prefers reranking the candidates"
    )

    model_config = {"extra": "forbid"}


class StrategyDecisionConfig(BaseModel):
    """Decision-model retrieval-strategy policy layer."""

    enabled: bool = Field(default=False, description="Master switch for the policy layer")
    api_base: Optional[str] = Field(
        default=None, description="System One base URL; normalized to .../v1/systemone"
    )
    api_key: Optional[str] = Field(default=None, description="Bearer key for the endpoint")
    model: Optional[str] = Field(default=None, description="Decision model id")
    min_confidence: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Minimum confidence for the chosen profile; below it the fallback applies",
    )
    timeout_s: float = Field(default=2.0, gt=0.0, description="Per-request timeout in seconds")
    profiles: Dict[str, StrategyProfile] = Field(
        default_factory=dict, description="Named profiles the model may choose from"
    )
    fallback: Optional[str] = Field(
        default=None, description="Profile name to use when the decision is unavailable"
    )
    respect_explicit: bool = Field(
        default=True,
        description="Only override the default 'semantic' search type; keep an explicit keywords",
    )

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def validate_strategy(self) -> "StrategyDecisionConfig":
        if self.enabled:
            if self.api_base is not None and not self.api_base.strip():
                raise ValueError("retrieval.strategy_decision.api_base must not be empty")
            if self.model is not None and not self.model.strip():
                raise ValueError("retrieval.strategy_decision.model must not be empty")
            if not self.api_base:
                raise ValueError("retrieval.strategy_decision requires 'api_base' when enabled")
            if not self.api_key:
                raise ValueError("retrieval.strategy_decision requires 'api_key' when enabled")
            if not self.model:
                raise ValueError("retrieval.strategy_decision requires 'model' when enabled")
            if not self.profiles:
                raise ValueError("retrieval.strategy_decision requires at least one profile")
            for name in self.profiles:
                if not name.strip():
                    raise ValueError("retrieval.strategy_decision profile names must not be empty")
            if self.fallback is not None and self.fallback not in self.profiles:
                raise ValueError(
                    "retrieval.strategy_decision.fallback must name a configured profile"
                )
        return self

    def is_available(self) -> bool:
        """Whether the layer has everything it needs to run."""
        return bool(
            self.enabled and self.api_base and self.api_key and self.model and self.profiles
        )
