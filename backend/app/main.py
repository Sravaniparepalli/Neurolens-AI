"""FastAPI application implementing all 9 documented NeuroLens AI endpoints plus POST /api/v1/judge."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from .models import (
    DraftSummary,
    EvaluationRun,
    Evidence,
    HumanReview,
    SessionLocal,
    SlicePrediction,
    SummaryScore,
    Scan,
    init_db,
)
from .schemas import AnalyzeRequest, EvaluationRunRequest, JudgeRequest, JudgeResponse, ReviewRequest, ScanResponse
from .services import (
    build_evidence_constrained_summary,
    make_passport_hash,
    run_live_gemini_judge,
    run_offline_rubric_judge,
    validate_draft_summary,
)

ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".nii", ".gz", ".dcm", ".dicom"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
ARTIFACT_DIR = Path(os.environ.get("ARTIFACT_DIR", "./artifacts"))
DISCLAIMER = "Research prototype only — not for diagnostic use. Radiologist makes the final call."

app = FastAPI(
    title="NeuroLens AI API",
    version="1.0.0",
    description="Human-in-the-loop brain MRI review assistant (non-diagnostic research prototype).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    init_db()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "neurolens-ai", "mode": "research-prototype"}


@app.post("/api/v1/scans", response_model=ScanResponse, status_code=201)
def upload_scan(
    file: UploadFile = File(...),
    subject_id: str = Query(default="SUBJ-UNKNOWN"),
    sequence_type: str = Query(default="FLAIR"),
    split_tag: str = Query(default="test"),
    db: Session = Depends(get_db),
):
    filename = Path(file.filename or "scan.png").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported file format '{ext}'. Allowed: {sorted(ALLOWED_EXTS)}")

    scan_id = f"SCN-{uuid.uuid4().hex[:8].upper()}"
    scan_dir = ARTIFACT_DIR / scan_id
    scan_dir.mkdir(parents=True, exist_ok=True)
    dest = scan_dir / filename

    total = 0
    with dest.open("wb") as out:
        while chunk := file.file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                shutil.rmtree(scan_dir, ignore_errors=True)
                raise HTTPException(status_code=413, detail="Upload exceeds 200 MB limit.")
            out.write(chunk)

    fmt = "DICOM" if ext in {".dcm", ".dicom"} else ("NIfTI" if ext in {".nii", ".gz"} else ext.lstrip(".").upper())
    scan = Scan(
        scan_id=scan_id,
        subject_id=subject_id,
        sequence_type=sequence_type,
        format=fmt,
        slice_count=1 if fmt in {"PNG", "JPG", "JPEG"} else 0,
        split_tag=split_tag,
        dataset_version="Mars-Shot-X-Dataset (pending-inspection)",
        status="VALIDATED",
        artifact_path=str(dest),
    )
    db.add(scan)
    db.commit()
    db.refresh(scan)
    return ScanResponse(
        scan_id=scan.scan_id,
        subject_id=scan.subject_id,
        sequence_type=scan.sequence_type,
        format=scan.format,
        slice_count=scan.slice_count,
        split_tag=scan.split_tag,
        dataset_version=scan.dataset_version,
        status=scan.status,
    )


@app.get("/api/v1/scans/{scan_id}", response_model=ScanResponse)
def get_scan(scan_id: str, db: Session = Depends(get_db)):
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found")
    return ScanResponse(
        scan_id=scan.scan_id,
        subject_id=scan.subject_id,
        sequence_type=scan.sequence_type,
        format=scan.format,
        slice_count=scan.slice_count,
        split_tag=scan.split_tag,
        dataset_version=scan.dataset_version,
        status=scan.status,
    )


@app.post("/api/v1/scans/{scan_id}/analyze")
def analyze_scan(scan_id: str, body: AnalyzeRequest, db: Session = Depends(get_db)):
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found")

    # Clear prior run for idempotency
    prior_ids = [r for (r,) in db.query(SlicePrediction.result_id).filter(SlicePrediction.scan_id == scan_id)]
    db.query(Evidence).filter(Evidence.result_id.in_(prior_ids)).delete(synchronize_session=False)
    db.query(SlicePrediction).filter(SlicePrediction.scan_id == scan_id).delete()
    db.query(DraftSummary).filter(DraftSummary.scan_id == scan_id).delete()

    # Placeholder deterministic scorer until trained checkpoint is mounted from ml/train_and_explain.py
    total_slices = max(1, scan.slice_count or 1)
    scored: List[Dict[str, Any]] = []
    for i in range(1, total_slices + 1):
        # Replace with real PyTorch/MONAI forward pass + temperature calibration
        raw_prob = 0.50
        cal_prob = raw_prob
        low_margin = abs(cal_prob - body.threshold) <= body.uncertainty_margin
        if low_margin:
            status = "ABSTAIN_UNCERTAIN"
        elif cal_prob >= body.threshold:
            status = "FLAGGED"
        else:
            status = "NOT_FLAGGED"
        scored.append({"slice_index": i, "raw_prob": raw_prob, "calibrated_prob": cal_prob, "status": status, "uncertainty": low_margin})

    scored.sort(key=lambda x: x["calibrated_prob"], reverse=True)
    flagged_refs: List[Dict[str, Any]] = []
    abstained_refs: List[Dict[str, Any]] = []
    valid_eids: List[str] = []

    for rank, item in enumerate(scored, start=1):
        res_id = f"RES-{uuid.uuid4().hex[:8].upper()}"
        ev_id = f"EV-{scan_id[-4:]}-S{item['slice_index']:02d}"
        valid_eids.append(ev_id)
        pred = SlicePrediction(
            result_id=res_id,
            scan_id=scan_id,
            slice_index=item["slice_index"],
            raw_prob=item["raw_prob"],
            calibrated_prob=item["calibrated_prob"],
            rank_position=rank,
            flag_status=item["status"],
            uncertainty_flag=item["uncertainty"],
            model_version=body.model_version,
            threshold_used=body.threshold,
        )
        db.add(pred)
        passport_hash = make_passport_hash({"scan_id": scan_id, "slice": item["slice_index"], "score": item["calibrated_prob"], "model": body.model_version})
        db.add(Evidence(evidence_id=ev_id, result_id=res_id, method="Grad-CAM", passport_hash=passport_hash))

        ref_obj = {"slice_index": item["slice_index"], "calibrated_prob": item["calibrated_prob"], "evidence_id": ev_id}
        if item["status"] == "FLAGGED":
            flagged_refs.append(ref_obj)
        elif item["status"] == "ABSTAIN_UNCERTAIN":
            abstained_refs.append(ref_obj)

    summary_text, refs, abstained = build_evidence_constrained_summary(
        scan_id, scan.sequence_type, total_slices, body.threshold, flagged_refs, abstained_refs
    )
    ok, issues = validate_draft_summary(summary_text, valid_eids)
    summary_id = f"SUM-{uuid.uuid4().hex[:8].upper()}"
    db.add(DraftSummary(
        summary_id=summary_id,
        scan_id=scan_id,
        text_draft=summary_text,
        evidence_refs=json.dumps(refs),
        abstained=abstained,
        validation_passed=ok,
        validation_notes=json.dumps(issues),
    ))
    scan.status = "ANALYZED"
    db.commit()

    return {
        "scan_id": scan_id,
        "status": "ANALYZED",
        "summary_id": summary_id,
        "validation_passed": ok,
        "disclaimer": DISCLAIMER,
        "note": "Wire ml/train_and_explain.py checkpoint into analyze_scan() after running Day 1 dataset inspection.",
    }


@app.get("/api/v1/scans/{scan_id}/results")
def get_scan_results(scan_id: str, db: Session = Depends(get_db)):
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found")

    preds = db.query(SlicePrediction).filter(SlicePrediction.scan_id == scan_id).order_by(SlicePrediction.rank_position.asc()).all()
    latest_sum = db.query(DraftSummary).filter(DraftSummary.scan_id == scan_id).order_by(DraftSummary.created_at.desc()).first()

    return {
        "scan_id": scan_id,
        "disclaimer": DISCLAIMER,
        "predictions": [
            {
                "result_id": p.result_id,
                "slice_index": p.slice_index,
                "raw_prob": p.raw_prob,
                "calibrated_prob": p.calibrated_prob,
                "rank_position": p.rank_position,
                "flag_status": p.flag_status,
                "uncertainty_flag": p.uncertainty_flag,
                "evidence_ids": [e.evidence_id for e in p.evidences],
            }
            for p in preds
        ],
        "draft_summary": {
            "summary_id": latest_sum.summary_id,
            "text_draft": latest_sum.text_draft,
            "evidence_refs": json.loads(latest_sum.evidence_refs or "[]"),
            "abstained": latest_sum.abstained,
            "validation_passed": latest_sum.validation_passed,
        } if latest_sum else None,
    }


@app.get("/api/v1/scans/{scan_id}/slices/{index}")
def get_slice_detail(scan_id: str, index: int, db: Session = Depends(get_db)):
    pred = db.query(SlicePrediction).filter(SlicePrediction.scan_id == scan_id, SlicePrediction.slice_index == index).first()
    if not pred:
        raise HTTPException(status_code=404, detail="Slice prediction not found")
    neighbors = (
        db.query(SlicePrediction)
        .filter(SlicePrediction.scan_id == scan_id, SlicePrediction.slice_index.in_([index - 1, index + 1]))
        .all()
    )
    return {
        "scan_id": scan_id,
        "slice_index": index,
        "result_id": pred.result_id,
        "calibrated_prob": pred.calibrated_prob,
        "flag_status": pred.flag_status,
        "uncertainty_flag": pred.uncertainty_flag,
        "evidence": [{"evidence_id": e.evidence_id, "method": e.method, "passport_hash": e.passport_hash, "overlay_uri": e.overlay_uri} for e in pred.evidences],
        "neighbors": [{"slice_index": n.slice_index, "calibrated_prob": n.calibrated_prob, "flag_status": n.flag_status} for n in neighbors],
        "disclaimer": DISCLAIMER,
    }


@app.post("/api/v1/reviews/{result_id}", status_code=201)
def submit_review(result_id: str, body: ReviewRequest, db: Session = Depends(get_db)):
    pred = db.query(SlicePrediction).filter(SlicePrediction.result_id == result_id).first()
    if not pred:
        raise HTTPException(status_code=404, detail="SlicePrediction not found")
    review_id = f"REV-{uuid.uuid4().hex[:8].upper()}"
    rev = HumanReview(
        review_id=review_id,
        result_id=result_id,
        reviewer_role=body.reviewer_role,
        decision=body.decision,
        edited_summary=body.edited_summary,
        override_reason=body.override_reason,
    )
    db.add(rev)
    db.commit()
    return {"review_id": review_id, "result_id": result_id, "decision": body.decision, "status": "RECORDED"}


@app.get("/api/v1/evaluation/summary")
def get_eval_summary(db: Session = Depends(get_db)):
    latest = db.query(EvaluationRun).order_by(EvaluationRun.created_at.desc()).first()
    if not latest:
        return {"status": "NO_RUNS_YET", "message": "Run POST /api/v1/evaluation/run or ml/evaluate.py on held-out test split."}
    return {
        "eval_run_id": latest.eval_run_id,
        "dataset_hash": latest.dataset_hash,
        "model_hash": latest.model_hash,
        "split_name": latest.split_name,
        "threshold": latest.threshold,
        "metrics": json.loads(latest.metrics_json or "{}"),
    }


@app.get("/api/v1/evaluation/cases")
def get_eval_cases(outcome: str = Query(default="ALL"), db: Session = Depends(get_db)):
    preds = db.query(SlicePrediction).filter(SlicePrediction.dataset_label.isnot(None)).all()
    out: List[Dict[str, Any]] = []
    for p in preds:
        pred_bin = 1 if p.calibrated_prob >= p.threshold_used else 0
        tag = "TP" if p.dataset_label == 1 and pred_bin == 1 else "FP" if p.dataset_label == 0 and pred_bin == 1 else "FN" if p.dataset_label == 1 and pred_bin == 0 else "TN"
        if outcome == "ALL" or outcome.upper() == tag:
            out.append({"result_id": p.result_id, "scan_id": p.scan_id, "slice_index": p.slice_index, "label": p.dataset_label, "score": p.calibrated_prob, "outcome": tag})
    return {"count": len(out), "cases": out}


@app.post("/api/v1/evaluation/run", status_code=201)
def trigger_eval_run(body: EvaluationRunRequest, db: Session = Depends(get_db)):
    eval_id = f"EVR-{uuid.uuid4().hex[:8].upper()}"
    labeled = db.query(SlicePrediction).filter(SlicePrediction.dataset_label.isnot(None)).all()
    tp = fp = fn = tn = 0
    for p in labeled:
        pb = 1 if p.calibrated_prob >= body.threshold else 0
        if p.dataset_label == 1 and pb == 1: tp += 1
        elif p.dataset_label == 0 and pb == 1: fp += 1
        elif p.dataset_label == 1 and pb == 0: fn += 1
        else: tn += 1
    metrics = {"total": len(labeled), "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    run = EvaluationRun(eval_run_id=eval_id, split_name=body.split_name, threshold=body.threshold, metrics_json=json.dumps(metrics))
    db.add(run)
    db.commit()
    return {"eval_run_id": eval_id, "metrics": metrics}


@app.post("/api/v1/judge", response_model=JudgeResponse)
def judge_summary(body: JudgeRequest):
    """Score a draft summary via live Gemini (BYOK or GEMINI_API_KEY) with deterministic offline fallback."""
    api_key = (body.api_key or os.environ.get("GEMINI_API_KEY") or "").strip()

    if body.provider == "offline" or (body.provider == "auto" and not api_key):
        result = run_offline_rubric_judge(
            body.draft_summary,
            body.evidence_json,
            body.valid_evidence_ids,
        )
        if body.provider == "auto" and not api_key:
            result["note"] = "No API key provided; used offline deterministic rubric judge."
        return JudgeResponse(**result)

    if body.provider == "gemini" and not api_key:
        result = run_offline_rubric_judge(
            body.draft_summary,
            body.evidence_json,
            body.valid_evidence_ids,
        )
        result["note"] = "No Gemini API key provided (request body or GEMINI_API_KEY env); fell back to offline deterministic rubric."
        return JudgeResponse(**result)

    try:
        result = run_live_gemini_judge(
            body.draft_summary,
            body.evidence_json,
            api_key=api_key,
            model=body.model,
        )
        return JudgeResponse(**result)
    except Exception as exc:
        fallback = run_offline_rubric_judge(
            body.draft_summary,
            body.evidence_json,
            body.valid_evidence_ids,
        )
        fallback["note"] = f"Live Gemini call failed ({type(exc).__name__}); fell back to offline deterministic rubric."
        return JudgeResponse(**fallback)
