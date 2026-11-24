# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Configuration for the query-planner decision backend.

A decision model can produce the bounded fields of a query plan (context type,
priority) without generating query text. The existing VLM planner remains the
fallback, so this is opt-in and always fail-open.
"""

from typing import Optional

from pydantic import BaseModel, Field, model_validator


class PlannerDecisionConfig(BaseModel):
    """Decision-model backend for query planning."""

    enabled: bool = Field(default=False, description="Master switch for the decision planner")
    api_base: Optional[str] = Field(
        default=None, description="System One base URL; normalized to .../v1/systemone"
    )
    api_key: Optional[str] = Field(default=None, description="Bearer key for the endpoint")
    model: Optional[str] = Field(default=None, description="Decision model id")
    fallback_to_vlm: bool = Field(
        default=True,
        description="Fall back to the generative planner when the decision layer is unsure",
    )
    min_confidence: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Minimum confidence for self-containment and context-type answers",
    )
    timeout_s: float = Field(default=2.0, gt=0.0, description="Per-request timeout in seconds")

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def validate_planner_decision(self) -> "PlannerDecisionConfig":
        # The decision layer cannot generate query text, so a fallback must
        # always be available, even on a currently-disabled block.
        if not self.fallback_to_vlm:
            raise ValueError("query_planner_decision.fallback_to_vlm must be true")
        if self.enabled:
            if self.api_base is not None and not self.api_base.strip():
                raise ValueError("query_planner_decision.api_base must not be empty")
            if self.model is not None and not self.model.strip():
                raise ValueError("query_planner_decision.model must not be empty")
            if not self.api_base:
                raise ValueError("query_planner_decision requires 'api_base' when enabled")
            if not self.api_key:
                raise ValueError("query_planner_decision requires 'api_key' when enabled")
            if not self.model:
                raise ValueError("query_planner_decision requires 'model' when enabled")
        return self

    def is_available(self) -> bool:
        """Whether the backend has everything it needs to run."""
        return bool(
            self.enabled and self.fallback_to_vlm and self.api_base and self.api_key and self.model
        )
