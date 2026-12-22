"""Pydantic schemas for candidate evaluations and the screening checkpoint."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, model_validator

FitTier = Literal["Perfect Match", "Strong Match", "Potential Match", "Weak Match"]

#: A CV must reach this score, and one of these tiers, to count as a perfect fit.
PERFECT_MIN_SCORE = 75
PERFECT_TIERS = ("Perfect Match", "Strong Match")


class CandidateEvaluation(BaseModel):
    """Evaluation of one CV against the hiring ad."""

    pdf_filename: str = Field(description="Exact CV filename as returned by list_cv_files.")
    candidate_name: str = Field(description="Full name as written in the CV, or 'Unknown'.")
    email: str | None = Field(default=None, description="Email as stated in the CV.")
    phone: str | None = Field(default=None, description="Phone number as stated in the CV.")
    location: str | None = Field(
        default=None,
        description="Current city/area/address as stated in the CV. Null if not stated.",
    )
    is_near_target_location: bool | None = Field(
        default=False,
        description=(
            "True if the stated location is in or near the target location. False otherwise, "
            "or if the location is missing or unclear. Null only if there is no target location."
        ),
    )
    match_score: int = Field(ge=0, le=100, description="Job fit against the ad, 0 to 100.")
    fit_tier: FitTier = Field(description="Overall job-fit tier, consistent with match_score.")
    is_perfect_candidate: bool = Field(
        default=False,
        description=(
            "True only when the CV strongly or perfectly matches the ad AND "
            "is_near_target_location is not false."
        ),
    )
    matched_skills: list[str] = Field(
        default_factory=list, description="Ad requirements evidenced in the CV."
    )
    missing_skills: list[str] = Field(
        default_factory=list, description="Ad requirements not evidenced in the CV."
    )
    reason: str = Field(
        description="Concise explanation grounded strictly in the CV and the hiring ad."
    )

    @model_validator(mode="after")
    def _enforce_rules(self) -> CandidateEvaluation:
        """Derive the verdict in code, so the model cannot contradict its own fields."""
        if not (self.location or "").strip():
            self.location = None
            if self.is_near_target_location:
                self.is_near_target_location = False
        self.is_perfect_candidate = (
            self.fit_tier in PERFECT_TIERS
            and self.match_score >= PERFECT_MIN_SCORE
            and self.is_near_target_location is not False
        )
        return self

    def for_target(self, target_location: str | None) -> CandidateEvaluation:
        """Re-check the verdict so that a location is required only if a target is set."""
        near = bool(self.is_near_target_location) if target_location else None
        return type(self).model_validate(self.model_dump() | {"is_near_target_location": near})


class BatchReport(BaseModel):
    """Structured response of one agent run."""

    evaluations: list[CandidateEvaluation] = Field(
        description="Exactly one evaluation per requested CV."
    )


class EvaluationRecord(BaseModel):
    """A saved evaluation, keyed by the SHA-256 of the PDF."""

    sha256: str
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    evaluation: CandidateEvaluation


class ScreeningReport(BaseModel):
    """Contents of the checkpoint JSON file."""

    ad_filename: str
    ad_sha256: str
    ad_requirements: str | None = None
    ad_location: str | None = Field(
        default=None, description="Job location in the ad; empty if none, null if not read yet."
    )
    target_location: str | None = None
    records: list[EvaluationRecord] = Field(default_factory=list)
    unreadable: dict[str, str] = Field(
        default_factory=dict, description="CVs needing manual review: filename -> why."
    )
