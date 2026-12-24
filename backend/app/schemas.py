"""Pydantic request and response schemas for NeuroLens AI API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    threshold: float = Field(default=0.55, ge=0.05, le=0.95)
    uncertainty_margin: float = Field(default=0.10, ge=0.0, le=0.25)
    model_version: str = "resnet50-baseline-v1"


class ReviewRequest(BaseModel):
    reviewer_role: str = "radiologist"
    decision: Literal["ACCEPT", "MODIFY", "REJECT"]
    edited_summary: str = ""
    override_reason: str = ""


class EvaluationRunRequest(BaseModel):
    threshold: float = Field(default=0.55, ge=0.05, le=0.95)
    split_name: str = "held_out_test"


class JudgeRequest(BaseModel):
    draft_summary: str = Field(..., min_length=1)
    evidence_json: Dict[str, Any] = Field(default_factory=dict)
    valid_evidence_ids: List[str] = Field(default_factory=list)
    provider: Literal["auto", "gemini", "offline"] = "auto"
    model: str = "gemini-2.0-flash"
    api_key: Optional[str] = None


class JudgeResponse(BaseModel):
    mode: Literal["live-gemini", "offline-deterministic"]
    model: str
    scores: Dict[str, int]
    total_score: int
    critical_fail_flags: List[str]
    passed: bool
    rationale: str
    note: Optional[str] = None


class ScanResponse(BaseModel):
    scan_id: str
    subject_id: str
    sequence_type: str
    format: str
    slice_count: int
    split_tag: str
    dataset_version: str
    status: str
    disclaimer: str = "Research prototype only — not for diagnostic use. Radiologist makes the final call."


class SlicePredictionOut(BaseModel):
    result_id: str
    slice_index: int
    raw_prob: float
    calibrated_prob: float
    rank_position: int
    flag_status: str
    uncertainty_flag: bool
    evidence_ids: List[str] = []


class ScanResultsResponse(BaseModel):
    scan_id: str
    disclaimer: str
    predictions: List[SlicePredictionOut]
    draft_summary: Optional[Dict[str, Any]] = None
