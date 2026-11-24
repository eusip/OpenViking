# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Configuration for retrieval decision gates (System One decision models).

Opt-in and off by default. Gates call a System One-compatible decision endpoint
(Noul questions) and never change output unless ``mode == "enforce"``; failures
are fail-open.
"""

from typing import Dict, Literal, Optional

from pydantic import BaseModel, Field, model_validator

DecisionMode = Literal["off", "shadow", "enforce"]

_SLOT_NAMES = ("input_gate", "rewrite_gate", "post_recall")


class DecisionModels(BaseModel):
    """Per-slot model ids for the retrieval gates."""

    input_gate: Optional[str] = Field(
        default=None, description="Model id for the pre-retrieval input gate"
    )
    rewrite_gate: Optional[str] = Field(
        default=None, description="Model id for the query-rewrite gate"
    )
    post_recall: Optional[str] = Field(
        default=None, description="Model id for the post-recall candidate filter"
    )

    model_config = {"extra": "forbid"}

    def resolved(self, slot: str) -> Optional[str]:
        """Return the configured model id for a slot, or None."""
        return getattr(self, slot, None)


class DecisionConfig(BaseModel):
    """Retrieval decision gates backed by a System One endpoint."""

    enabled: bool = Field(default=False, description="Master switch for the decision gates")
    mode: DecisionMode = Field(
        default="off",
        description=(
            "Default mode for every gate: 'off' disables; 'shadow' computes decisions "
            "but never changes output (for threshold calibration); 'enforce' applies them."
        ),
    )
    modes: Dict[str, DecisionMode] = Field(
        default_factory=dict,
        description=(
            "Optional per-gate overrides keyed by input_gate, rewrite_gate, post_recall. "
            "Unset gates use `mode`. Lets one gate enforce while others stay in shadow."
        ),
    )
    api_base: Optional[str] = Field(
        default=None, description="System One base URL; normalized to .../v1/systemone"
    )
    api_key: Optional[str] = Field(default=None, description="Bearer key for the endpoint")
    models: DecisionModels = Field(default_factory=DecisionModels)
    threshold_skip: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="p(skip) at or above which the input/rewrite gates skip in enforce mode",
    )
    threshold_drop: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
        description="p(irrelevant) at or above which the post-recall filter drops a candidate",
    )
    timeout_s: float = Field(default=2.0, gt=0.0, description="Per-gate request timeout in seconds")

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def validate_decision(self) -> "DecisionConfig":
        if self.api_base is not None and not self.api_base.strip():
            raise ValueError("retrieval.decision.api_base must not be empty")
        unknown = sorted(set(self.modes) - set(_SLOT_NAMES))
        if unknown:
            raise ValueError("retrieval.decision.modes has unknown gates: " + ", ".join(unknown))
        for slot in _SLOT_NAMES:
            model = self.models.resolved(slot)
            if model is not None and not model.strip():
                raise ValueError(f"retrieval.decision.models.{slot} must not be empty")
        if self.enabled and self.is_active():
            missing = [slot for slot in _SLOT_NAMES if not self.models.resolved(slot)]
            if missing:
                raise ValueError(
                    "retrieval.decision.models is missing required slots: " + ", ".join(missing)
                )
            if not self.api_base:
                raise ValueError("retrieval.decision requires 'api_base' when enabled")
            if not self.api_key:
                raise ValueError("retrieval.decision requires 'api_key' when enabled")
        return self

    def is_active(self) -> bool:
        """Whether any gate should run at all."""
        return self.enabled and any(self.mode_for(slot) != "off" for slot in _SLOT_NAMES)

    def mode_for(self, slot: str) -> DecisionMode:
        """Effective mode for one gate: its override, else the default `mode`."""
        return self.modes.get(slot, self.mode)

    def is_available(self) -> bool:
        """Whether the configured endpoint has everything the clients need."""
        return bool(
            self.is_active()
            and self.api_base
            and self.api_key
            and all(self.models.resolved(slot) for slot in _SLOT_NAMES)
        )
