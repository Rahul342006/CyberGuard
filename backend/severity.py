from typing import Literal

from pydantic import BaseModel, Field


SeverityLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class SeverityFactors(BaseModel):
    affected_users: int = Field(ge=1, le=5)
    data_sensitivity: int = Field(ge=1, le=5)
    system_criticality: int = Field(ge=1, le=5)
    business_impact: int = Field(ge=1, le=5)


class SeverityResult(BaseModel):
    severity_score: int
    severity_level: SeverityLevel


def calculate_severity(factors: SeverityFactors) -> SeverityResult:
    """Calculate incident severity from four validated 1–5 factors."""

    score = (
        factors.affected_users
        + factors.data_sensitivity
        + factors.system_criticality
        + factors.business_impact
    )

    if score >= 16:
        level = "CRITICAL"
    elif score >= 12:
        level = "HIGH"
    elif score >= 8:
        level = "MEDIUM"
    else:
        level = "LOW"

    return SeverityResult(
        severity_score=score,
        severity_level=level,
    )
