"""SQLAlchemy relational schema for NeuroLens AI (7 entities)."""

from __future__ import annotations

import datetime as dt
import os

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./data/neurolens.db")
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Scan(Base):
    __tablename__ = "scans"

    scan_id = Column(String(64), primary_key=True, index=True)
    subject_id = Column(String(64), nullable=False, index=True)
    study_uid = Column(String(128), default="")
    sequence_type = Column(String(32), default="FLAIR")
    format = Column(String(32), default="PNG")
    slice_count = Column(Integer, default=0)
    split_tag = Column(String(32), default="test")
    dataset_version = Column(String(64), default="pending-inspection")
    status = Column(String(32), default="UPLOADED")
    artifact_path = Column(Text, default="")
    uploaded_at = Column(DateTime, default=utcnow)

    predictions = relationship("SlicePrediction", back_populates="scan", cascade="all, delete-orphan")
    summaries = relationship("DraftSummary", back_populates="scan", cascade="all, delete-orphan")


class SlicePrediction(Base):
    __tablename__ = "slice_predictions"

    result_id = Column(String(64), primary_key=True, index=True)
    scan_id = Column(String(64), ForeignKey("scans.scan_id"), nullable=False, index=True)
    slice_index = Column(Integer, nullable=False)
    raw_prob = Column(Float, nullable=False)
    calibrated_prob = Column(Float, nullable=False)
    rank_position = Column(Integer, nullable=False)
    flag_status = Column(String(32), nullable=False)  # FLAGGED | NOT_FLAGGED | ABSTAIN_UNCERTAIN
    uncertainty_flag = Column(Boolean, default=False)
    model_version = Column(String(64), default="resnet50-baseline-v1")
    threshold_used = Column(Float, default=0.55)
    dataset_label = Column(Integer, nullable=True)  # optional ground truth for eval

    scan = relationship("Scan", back_populates="predictions")
    evidences = relationship("Evidence", back_populates="prediction", cascade="all, delete-orphan")
    reviews = relationship("HumanReview", back_populates="prediction", cascade="all, delete-orphan")


class Evidence(Base):
    __tablename__ = "evidences"

    evidence_id = Column(String(64), primary_key=True, index=True)
    result_id = Column(String(64), ForeignKey("slice_predictions.result_id"), nullable=False, index=True)
    method = Column(String(32), default="Grad-CAM")
    overlay_uri = Column(Text, default="")
    mask_uri = Column(Text, default="")
    bbox_json = Column(Text, default="[]")
    passport_hash = Column(String(64), default="")
    created_at = Column(DateTime, default=utcnow)

    prediction = relationship("SlicePrediction", back_populates="evidences")


class DraftSummary(Base):
    __tablename__ = "draft_summaries"

    summary_id = Column(String(64), primary_key=True, index=True)
    scan_id = Column(String(64), ForeignKey("scans.scan_id"), nullable=False, index=True)
    text_draft = Column(Text, nullable=False)
    evidence_refs = Column(Text, default="[]")
    prompt_ver = Column(String(32), default="v2.0")
    llm_model = Column(String(64), default="evidence-template-local")
    abstained = Column(Boolean, default=False)
    validation_passed = Column(Boolean, default=True)
    validation_notes = Column(Text, default="[]")
    created_at = Column(DateTime, default=utcnow)

    scan = relationship("Scan", back_populates="summaries")
    scores = relationship("SummaryScore", back_populates="summary", cascade="all, delete-orphan")


class HumanReview(Base):
    __tablename__ = "human_reviews"

    review_id = Column(String(64), primary_key=True, index=True)
    result_id = Column(String(64), ForeignKey("slice_predictions.result_id"), nullable=False, index=True)
    reviewer_role = Column(String(64), default="radiologist")
    decision = Column(String(32), nullable=False)  # ACCEPT | MODIFY | REJECT
    edited_summary = Column(Text, default="")
    override_reason = Column(Text, default="")
    reviewed_at = Column(DateTime, default=utcnow)

    prediction = relationship("SlicePrediction", back_populates="reviews")


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    eval_run_id = Column(String(64), primary_key=True, index=True)
    dataset_hash = Column(String(64), default="pending-inspection")
    model_hash = Column(String(64), default="resnet50-baseline-v1")
    split_name = Column(String(32), default="held_out_test")
    threshold = Column(Float, default=0.55)
    metrics_json = Column(Text, default="{}")
    created_at = Column(DateTime, default=utcnow)

    scores = relationship("SummaryScore", back_populates="eval_run", cascade="all, delete-orphan")


class SummaryScore(Base):
    __tablename__ = "summary_scores"

    score_id = Column(String(64), primary_key=True, index=True)
    summary_id = Column(String(64), ForeignKey("draft_summaries.summary_id"), nullable=False, index=True)
    eval_run_id = Column(String(64), ForeignKey("evaluation_runs.eval_run_id"), nullable=False, index=True)
    scorer_type = Column(String(16), nullable=False)  # LLM | HUMAN
    accuracy = Column(Integer, nullable=False)        # 0-3
    completeness = Column(Integer, nullable=False)    # 0-3
    no_invented = Column(Integer, nullable=False)     # 0-3
    clarity = Column(Integer, nullable=False)         # 0-3
    cautious_wording = Column(Integer, nullable=False)  # 0-3
    total_score = Column(Integer, nullable=False)     # 0-15
    critical_fail_flag = Column(Boolean, default=False)
    critical_fail_reasons = Column(Text, default="[]")
    created_at = Column(DateTime, default=utcnow)

    summary = relationship("DraftSummary", back_populates="scores")
    eval_run = relationship("EvaluationRun", back_populates="scores")


def init_db() -> None:
    os.makedirs("./data", exist_ok=True)
    Base.metadata.create_all(bind=engine)
