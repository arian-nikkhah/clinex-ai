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
    """Immediate emergency alert payload (never forces hard session lockout)."""

    triggered: bool = False
    severity: Literal["none", "urgent", "emergency"] = "none"
    detected_signals: list[str] = Field(default_factory=list)
    emergency_contact_number: str = Field(default="115")
    guidance_fa: str | None = None
    blocks_user_flow: Literal[False] = False

    @model_validator(mode="after")
    def _validate_red_flag_consistency(self) -> RedFlagAlert:
        if not self.triggered and self.severity != "none":
            raise ValueError("severity must be 'none' when triggered is False.")
        if self.triggered and self.severity == "none":
            raise ValueError("severity must be 'urgent' or 'emergency' when triggered is True.")
        return self
