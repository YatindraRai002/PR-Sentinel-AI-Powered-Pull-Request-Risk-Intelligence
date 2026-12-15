from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    code: str = Field(min_length=1, max_length=200_000)
    language: str = Field(default="c", min_length=1, max_length=32)


class DiffRequest(BaseModel):
    diff: str = Field(min_length=1, max_length=1_000_000)


class FunctionPrediction(BaseModel):
    path: str
    added_lines: int
    removed_lines: int
    defect_likelihood: float | None
    band: str
    localized_lines: list[dict[str, str | int | list[str]]]


class DiffAnalysisResponse(BaseModel):
    model: str
    label_semantics: str
    warning: str
    training_metrics: dict[str, float]
    summary: dict[str, int]
    changed_files: list[FunctionPrediction]
    recommendations: list[str]
    history_id: int | None = None
