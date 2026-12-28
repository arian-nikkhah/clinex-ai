"""Clinical safety boundary and non-blocking Red-Flag alert schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from clinex_ai.schemas.common import BaseSchema


class SafetyDisclaimer(BaseSchema):
    """Standard clinical boundary notice attached to triage outputs."""

    is_diagnosis: Literal[False] = False
    is_prescription: Literal[False] = False
    message_fa: str = Field(
        default=(
            "این فهرست از پزشکان بر اساس مشکل گزارش‌شده شما بیشترین همبستگی را در تخصص و "
            "سوابق نشان داده‌اند؛ لطفاً پیش از هرگونه اقدام درمانی، از انتخاب پزشک مناسب خود "
            "اطمینان حاصل کنید."
        )
    )


class RedFlagAlert(BaseSchema):
    """4-level clinical alert payload (never forces hard session lockout)."""

    triggered: bool = False
    severity: Literal["none", "soft_screening", "urgent", "emergency"] = "none"
    detected_signals: list[str] = Field(default_factory=list)
    emergency_contact_number: str = Field(default="115")
    guidance_fa: str | None = None
    blocks_user_flow: Literal[False] = False

    @model_validator(mode="after")
    def _validate_red_flag_consistency(self) -> RedFlagAlert:
        if self.severity in {"none", "soft_screening"} and self.triggered:
            raise ValueError(
                "triggered must be False when severity is 'none' or 'soft_screening'."
            )
        if self.severity in {"urgent", "emergency"} and not self.triggered:
            raise ValueError(
                "triggered must be True when severity is 'urgent' or 'emergency'."
            )
        return self
