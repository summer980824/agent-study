from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class RiskAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    risk_level: RiskLevel = Field(
        description="Overall transaction risk level."
    )

    summary: str = Field(
        min_length=1,
        description="Brief explanation of the risk assessment."
    )

    risk_indicators: list[str] = Field(
        description="Evidence supporting the risk assessment."
    )

    requires_manual_review: bool = Field(
        description="Whether human review is required."
    )