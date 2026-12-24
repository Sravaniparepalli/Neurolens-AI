"""Unit tests for NeuroLens AI safety guards, Evidence Passport hashing, and judge evaluation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.services import (
    build_evidence_constrained_summary,
    make_passport_hash,
    run_offline_rubric_judge,
    validate_draft_summary,
)


def test_passport_hash_deterministic():
    p = {"scan_id": "SCN-1", "slice": 4, "score": 0.87, "model": "v1"}
    assert make_passport_hash(p) == make_passport_hash(dict(p))
    assert len(make_passport_hash(p)) == 16


def test_constrained_summary_passes_validator():
    flagged = [{"slice_index": 4, "calibrated_prob": 0.87, "evidence_id": "EV-1001-S04"}]
    abstained = [{"slice_index": 7, "evidence_id": "EV-1001-S07"}]
    text, refs, _ = build_evidence_constrained_summary("SCN-1001", "FLAIR", 16, 0.55, flagged, abstained)
    ok, issues = validate_draft_summary(text, refs)
    assert ok, f"Expected valid summary, got issues: {issues}"
    assert "EV-1001-S04" in refs and "EV-1001-S07" in refs


def test_validator_catches_hallucination_and_missing_radiologist():
    bad = "Confirmed glioblastoma measuring 2.4 cm on slice 4 [EV-FAKE-99]."
    ok, issues = validate_draft_summary(bad, ["EV-1001-S04"])
    assert not ok
    assert any("Forbidden" in i for i in issues)
    assert any("measurement" in i for i in issues)
    assert any("mismatch" in i for i in issues)
    assert any("radiologist" in i for i in issues)


def test_offline_rubric_judge_passes_grounded_summary():
    flagged = [{"slice_index": 4, "calibrated_prob": 0.87, "evidence_id": "EV-1001-S04"}]
    text, refs, _ = build_evidence_constrained_summary("SCN-1001", "FLAIR", 16, 0.55, flagged, [])
    result = run_offline_rubric_judge(text, {"evidence_ids": refs}, refs)
    assert result["mode"] == "offline-deterministic"
    assert result["passed"] is True
    assert result["total_score"] >= 14
    assert result["critical_fail_flags"] == []


def test_offline_rubric_judge_flags_hallucination():
    bad = "Confirmed glioblastoma measuring 1.4 cm. Scan is normal otherwise [EV-BAD-99]."
    result = run_offline_rubric_judge(bad, {"evidence_ids": ["EV-1001-S04"]}, ["EV-1001-S04"])
    assert result["passed"] is False
    assert set(result["critical_fail_flags"]) >= {
        "fabricated_finding",
        "unsupported_diagnosis",
        "false_reassurance",
        "missing_human_review",
        "evidence_ref_mismatch",
    }
