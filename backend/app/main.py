from __future__ import annotations

import hashlib
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from .diff_parser import ChangedFile, parse_unified_diff
from .features import language_for_path
from .model import CodeBertPredictor
from .schemas import DiffAnalysisResponse, DiffRequest, PredictRequest
from .storage import get_history, initialize_storage, save_analysis


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "backend" / "artifacts" / "codebert-hybrid"))
LABEL_SEMANTICS = "Uncalibrated sigmoid score for the CodeXGLUE defective-function class (1=defective)."
PREDICT_WARNING = (
    "Scores are not calibrated probabilities. Training examples are C functions; other languages and partial snippets are outside the training distribution."
)
DIFF_WARNING = (
    "The model was trained on complete C functions, not pull-request diffs. "
    "Scores for added-line snippets are out of training distribution, uncalibrated, and are not PR regression probabilities."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_storage()
    app.state.predictor = None
    app.state.model_error = None
    if MODEL_DIR.is_dir():
        try:
            app.state.predictor = CodeBertPredictor.load(MODEL_DIR)
        except (OSError, ValueError, RuntimeError) as error:
            app.state.model_error = str(error)
    yield


app = FastAPI(title="PatchScope API", version="0.2.0", lifespan=lifespan)
configured_origins = os.getenv("CORS_ORIGINS")
allowed_origins = (
    [origin.strip().rstrip("/") for origin in configured_origins.split(",") if origin.strip()]
    if configured_origins
    else [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "null",
    ]
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    predictor = request.app.state.predictor
    return {
        "status": "ok",
        "model_loaded": predictor is not None,
        "model": "microsoft/codebert-base + AST/code metrics",
        "device": str(predictor.device) if predictor else ("cuda" if torch.cuda.is_available() else "cpu"),
        "label_semantics": LABEL_SEMANTICS,
        "training_metrics": predictor.training_metrics if predictor else {},
        "model_error": request.app.state.model_error,
    }


def _get_predictor(request: Request) -> CodeBertPredictor:
    predictor = request.app.state.predictor
    if predictor is None:
        detail = "Trained model is unavailable. Run backend/train.py before calling prediction endpoints."
        if request.app.state.model_error:
            detail += f" Model loading error: {request.app.state.model_error}"
        raise HTTPException(status_code=503, detail=detail)
    return predictor


@app.post("/predict")
def predict(request: Request, payload: PredictRequest) -> dict[str, Any]:
    predictor = _get_predictor(request)
    probability = predictor.predict([(payload.code, payload.language)])[0]
    return {
        "defect_likelihood": probability,
        "band": _band(probability),
        "label_semantics": LABEL_SEMANTICS,
        "warning": PREDICT_WARNING,
        "training_metrics": predictor.training_metrics,
    }


@app.post("/analyze", response_model=DiffAnalysisResponse)
def analyze(request: Request, payload: DiffRequest) -> dict[str, Any]:
    predictor = _get_predictor(request)
    files = parse_unified_diff(payload.diff)
    if not files:
        raise HTTPException(status_code=422, detail="No changed files or + / - lines were found in the unified diff.")

    snippets = [(file.added_code, language_for_path(file.path)) for file in files if file.added]
    probabilities = iter(predictor.predict(snippets))
    changed_files = []
    recommendations: set[str] = set()
    total_added = sum(len(file.added) for file in files)
    total_removed = sum(len(file.removed) for file in files)

    for file in files:
        probability = next(probabilities) if file.added else None
        localized = _localize(file)
        for line in file.added:
            lowered = line.text.lower()
            if any(word in lowered for word in ("auth", "token", "password", "permission", "session")):
                recommendations.add("Review authentication, authorization, and credential handling.")
            if any(word in lowered for word in ("query", "select ", "insert ", "update ", "delete ", "sql")):
                recommendations.add("Review database query behavior and integration tests.")
        changed_files.append(
            {
                "path": file.path,
                "added_lines": len(file.added),
                "removed_lines": len(file.removed),
                "defect_likelihood": probability,
                "band": _band(probability) if probability is not None else "not-scored",
                "localized_lines": localized,
            }
        )

    if not recommendations:
        recommendations.add("Run focused tests for the changed functions and review their callers.")
    response: dict[str, Any] = {
        "model": "microsoft/codebert-base + AST/code metrics",
        "label_semantics": LABEL_SEMANTICS,
        "warning": DIFF_WARNING,
        "training_metrics": predictor.training_metrics,
        "summary": {
            "files_changed": len(files),
            "additions": total_added,
            "deletions": total_removed,
        },
        "changed_files": changed_files,
        "recommendations": sorted(recommendations),
    }
    digest = hashlib.sha256(payload.diff.encode("utf-8")).hexdigest()
    response["history_id"] = save_analysis(digest, response)
    return response


@app.get("/history")
def history(limit: int = Query(default=20, ge=1, le=100)) -> list[dict[str, Any]]:
    return get_history(limit)


def _band(probability: float) -> str:
    if probability >= 0.66:
        return "high"
    if probability >= 0.33:
        return "medium"
    return "low"


def _localize(file: ChangedFile) -> list[dict[str, Any]]:
    patterns = {
        "security-sensitive": ("auth", "password", "token", "permission", "credential", "session"),
        "database": ("query", "select ", "insert ", "update ", "delete ", "sql", "database"),
        "control-flow": ("if ", "for ", "while ", "switch", "catch", "return"),
    }
    results = []
    for line in file.added:
        lowered = line.text.lower()
        signals = [name for name, words in patterns.items() if any(word in lowered for word in words)]
        if signals:
            results.append({"line": line.number or 0, "text": line.text, "signals": signals})
    return results
