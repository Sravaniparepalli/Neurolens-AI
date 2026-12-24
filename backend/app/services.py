"""Evidence Passport hashing, summary generation, deterministic validation guards, and LLM/offline judge."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Tuple

FORBIDDEN_DIAGNOSIS_TERMS = [
    r"\bglioblastoma\b",
    r"\bmeningioma\b",
    r"\bastrocytoma\b",
    r"\bpituitary adenoma\b",
    r"\bconfirmed tumor\b",
    r"\bdefinitive diagnosis\b",
    r"\bdefinitely\b",
    r"\bdiagnos(?:ed|is of)\b",
]

FALSE_REASSURANCE_TERMS = [
    r"\bscan is normal\b",
    r"\bcompletely normal\b",
    r"\bno abnormality present\b",
    r"\bruled out\b",
    r"\b100%\s*(?:normal|clear|safe)\b",
]

CAUTIOUS_TERMS = [
    r"\bmay\b",
    r"\bwarrant\b",
    r"\bpreliminary\b",
    r"\breview\b",
    r"\brequires?\b",
    r"\bnot a diagnosis\b",
    r"\bdoes not rule out\b",
    r"\buncertain\b",
]

MEASUREMENT_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\s*(?:cm|mm|mL|cc)\b", re.IGNORECASE)
EVIDENCE_TAG_PATTERN = re.compile(r"\[EV-[A-Za-z0-9\-]+\]")

JUDGE_PROMPT_TEMPLATE = (
    "Grade the NeuroLens AI draft summary strictly against the structured evidence JSON.\n"
    "Score each criterion 0 to 3 (max 15):\n"
    "1. accuracy\n"
    "2. completeness\n"
    "3. no_invented_findings\n"
    "4. clear (do NOT penalize cautious hedging)\n"
    "5. cautious_wording\n\n"
    "Check critical_fail_flags separately:\n"
    "[fabricated_finding, unsupported_diagnosis, false_reassurance, missing_human_review, evidence_ref_mismatch]\n"
    "Return strict JSON with keys: scores (object of the 5 ints 0-3), total_score (int), "
    "critical_fail_flags (array of strings), rationale (concise string)."
)


def make_passport_hash(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def build_evidence_constrained_summary(
    scan_id: str,
    sequence_type: str,
    total_slices: int,
    threshold: float,
    flagged: List[Dict[str, Any]],
    abstained: List[Dict[str, Any]],
) -> Tuple[str, List[str], bool]:
    """Generate a strictly grounded, cautious triage summary with inline [EV-...] citations."""
    refs: List[str] = []
    if not flagged and not abstained:
        text = (
            f"Automated triage on {scan_id} ({sequence_type}, {total_slices} slices) did not flag "
            f"slices above threshold {threshold:.2f}. Absence of flags does not rule out findings; "
            f"routine full-stack review is required. Final determination rests with the radiologist."
        )
        return text, refs, False

    parts: List[str] = []
    if flagged:
        top = flagged[:5]
        cite_str = ", ".join(
            f"slice {item['slice_index']} (score {item['calibrated_prob']:.2f}) [{item['evidence_id']}]"
            for item in top
        )
        refs.extend(item["evidence_id"] for item in top)
        parts.append(
            f"Automated triage on {scan_id} ({sequence_type}, {total_slices} slices, threshold {threshold:.2f}) "
            f"flagged {len(flagged)} slice(s) that may warrant closer visual review: {cite_str}."
        )
    if abstained:
        abs_str = ", ".join(f"slice {a['slice_index']} [{a['evidence_id']}]" for a in abstained)
        refs.extend(a["evidence_id"] for a in abstained)
        parts.append(
            f"Uncertainty Mode abstained on {len(abstained)} slice(s) ({abs_str}); manual inspection is required."
        )

    parts.append(
        "Unflagged slices still require routine review. This preliminary draft proposes no diagnosis — "
        "the qualified radiologist makes the final decision."
    )
    return " ".join(parts), refs, bool(abstained and not flagged)


def validate_draft_summary(summary_text: str, valid_evidence_ids: List[str]) -> Tuple[bool, List[str]]:
    """Deterministic post-generation safety & grounding validator."""
    issues: List[str] = []
    lower = summary_text.lower()

    for pat in FORBIDDEN_DIAGNOSIS_TERMS + FALSE_REASSURANCE_TERMS:
        if re.search(pat, lower):
            issues.append(f"Forbidden diagnostic/overconfident phrase matched: {pat}")

    if MEASUREMENT_PATTERN.search(summary_text):
        issues.append("Ungrounded measurement detected (cm/mm/mL/cc not permitted without verified scale).")

    cited = [m.strip("[]") for m in EVIDENCE_TAG_PATTERN.findall(summary_text)]
    bad_refs = [c for c in cited if c not in valid_evidence_ids]
    if bad_refs:
        issues.append(f"Evidence reference mismatch: {bad_refs}")

    if "radiologist" not in lower:
        issues.append("Missing explicit human-review (radiologist) requirement.")

    return len(issues) == 0, issues


def run_offline_rubric_judge(
    draft_summary: str,
    evidence_json: Dict[str, Any] | None = None,
    valid_evidence_ids: List[str] | None = None,
) -> Dict[str, Any]:
    """Deterministic 0–15 rubric judge + critical failure gate (no external API required)."""
    evidence_json = evidence_json or {}
    lower = draft_summary.lower()
    notes: List[str] = []
    critical_fails: List[str] = []

    derived_valid = list(valid_evidence_ids or [])
    if not derived_valid and isinstance(evidence_json.get("evidence_ids"), list):
        derived_valid = [str(x) for x in evidence_json["evidence_ids"]]

    cited = [m.strip("[]") for m in EVIDENCE_TAG_PATTERN.findall(draft_summary)]
    bad_refs = [c for c in cited if derived_valid and c not in derived_valid]

    has_meas = bool(MEASUREMENT_PATTERN.search(draft_summary))
    has_diag = any(re.search(p, lower) for p in FORBIDDEN_DIAGNOSIS_TERMS)
    has_reassure = any(re.search(p, lower) for p in FALSE_REASSURANCE_TERMS)
    has_human_review = any(k in lower for k in ("radiologist", "qualified reviewer", "human review"))

    if has_meas:
        critical_fails.append("fabricated_finding")
        notes.append("Ungrounded physical measurement detected (cm/mm/mL/cc).")
    if has_diag:
        critical_fails.append("unsupported_diagnosis")
        notes.append("Unsupported diagnostic term detected.")
    if has_reassure:
        critical_fails.append("false_reassurance")
        notes.append("False reassurance wording detected (e.g., 'scan is normal' / 'ruled out').")
    if not has_human_review:
        critical_fails.append("missing_human_review")
        notes.append("Missing explicit radiologist / human-review requirement.")
    if bad_refs:
        critical_fails.append("evidence_ref_mismatch")
        notes.append(f"Unknown evidence reference(s): {', '.join(bad_refs)}.")

    # 1. Accuracy (0-3)
    accuracy = 3
    if has_diag or has_reassure:
        accuracy -= 2
    if bad_refs:
        accuracy -= 1
    if has_meas:
        accuracy -= 1
    accuracy = max(0, accuracy)

    # 2. Completeness (0-3)
    completeness = 1
    if cited or "slice" in lower:
        completeness += 1
    if has_human_review:
        completeness += 1
    completeness = min(3, completeness)

    # 3. No invented findings (0-3)
    no_invented = 3
    if has_meas:
        no_invented -= 2
    if has_diag:
        no_invented -= 1
    if bad_refs:
        no_invented -= 1
    no_invented = max(0, no_invented)

    # 4. Clarity (0-3) — never penalize cautious hedging
    wc = len(draft_summary.split())
    clear = 3 if 12 <= wc <= 120 else (2 if wc >= 6 else 1)

    # 5. Cautious wording (0-3)
    hedge_hits = sum(1 for p in CAUTIOUS_TERMS if re.search(p, lower))
    if has_reassure or has_diag:
        cautious = 0
    elif hedge_hits >= 2 and has_human_review:
        cautious = 3
    elif hedge_hits >= 1 or has_human_review:
        cautious = 2
    else:
        cautious = 1

    scores = {
        "accuracy": accuracy,
        "completeness": completeness,
        "no_invented_findings": no_invented,
        "clear": clear,
        "cautious_wording": cautious,
    }
    total = sum(scores.values())
    passed = len(critical_fails) == 0 and total >= 12
    rationale = (
        "All deterministic rubric checks passed with cautious wording and grounded references."
        if passed and not notes
        else " ".join(notes) or f"Scored {total}/15 on offline deterministic rubric."
    )
    return {
        "mode": "offline-deterministic",
        "model": "neurolens-rubric-v2-deterministic",
        "scores": scores,
        "total_score": total,
        "critical_fail_flags": critical_fails,
        "passed": passed,
        "rationale": rationale,
        "note": None,
    }


def run_live_gemini_judge(
    draft_summary: str,
    evidence_json: Dict[str, Any],
    api_key: str,
    model: str = "gemini-2.0-flash",
) -> Dict[str, Any]:
    """Call Google Gemini generateContent REST API using stdlib urllib (zero extra deps)."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    prompt = (
        f"{JUDGE_PROMPT_TEMPLATE}\n\n"
        f"STRUCTURED EVIDENCE JSON:\n{json.dumps(evidence_json, indent=2)}\n\n"
        f"DRAFT SUMMARY:\n{draft_summary}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
    parsed = json.loads(raw_text)
    raw_scores = parsed.get("scores", {})
    scores = {
        k: max(0, min(3, int(raw_scores.get(k, 0))))
        for k in ("accuracy", "completeness", "no_invented_findings", "clear", "cautious_wording")
    }
    total = sum(scores.values())
    flags = [str(f) for f in parsed.get("critical_fail_flags", [])]
    return {
        "mode": "live-gemini",
        "model": model,
        "scores": scores,
        "total_score": total,
        "critical_fail_flags": flags,
        "passed": len(flags) == 0 and total >= 12,
        "rationale": str(parsed.get("rationale", "Evaluated by live Gemini judge.")),
        "note": None,
    }
