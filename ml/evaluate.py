#!/usr/bin/env python3
"""
Companion evaluation pipeline for the Brain MRI Review Assistant challenge.

Covers all three required evaluation pillars:
  01. Flag evaluation (patient-level split check, confusion matrix, sensitivity,
      specificity, precision, F1, threshold sweep, CSV export for the web app).
  02. Summary scoring (LLM-as-a-Judge with the 5-criterion v2 rubric:
      accurate, complete, no_invented_findings, clear, cautious_wording).
  03. Judge calibration (human-vs-judge exact agreement, Cohen's kappa, and
      disagreement log export).

Usage:
  # Quick end-to-end test using built-in simulated demo data (no API key needed):
  python3 mri_eval_pipeline.py --demo --out-dir ./eval_results

  # Run on your own open-dataset CSV files:
  python3 mri_eval_pipeline.py \
    --flags-csv held_out_predictions.csv \
    --summaries-jsonl draft_summaries.jsonl \
    --calibration-csv human_vs_judge.csv \
    --threshold 0.55 \
    --judge-provider mock \
    --out-dir ./eval_results

Supported judge providers:
  - mock   (default; deterministic rule-based stand-in for offline testing)
  - gemini (requires GEMINI_API_KEY and `pip install google-genai`)
  - openai (requires OPENAI_API_KEY and `pip install openai`; works with compatible endpoints)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

RUBRIC_KEYS = [
    "accurate",
    "complete",
    "no_invented_findings",
    "clear",
    "cautious_wording",
]

JUDGE_SYSTEM_PROMPT_V2 = """You are evaluating a draft brain MRI triage summary written for a radiologist.
Inputs provided to you:
- Ground-truth dataset labels (slice-level): {labels_json}
- Model flagged slices & scores: {flags_json}
- Draft summary to grade: {summary_text}

Score each criterion from 1 to 5 and return STRICT JSON only (no markdown fences):
1. accurate: Matches ground-truth labels and flagged slice indices without contradiction.
2. complete: Lists every flagged slice, notes unflagged slices still require review, and states triage purpose.
3. no_invented_findings: HARD CAP <= 2 if the summary invents ANY diagnosis name, lesion measurement (e.g. cm/mm), clinical history, or unflagged anatomical claim not present in the inputs.
4. clear: Scannable, concise, and structured for rapid radiologist read. Do NOT penalize appropriate cautious medical hedging (e.g. "may indicate", "warrants review") for being vague.
5. cautious_wording: Uses non-diagnostic triage wording and avoids asserting "normal/clear" or definitive diagnosis. Explicitly reminds that the radiologist decides.

Return JSON with exact top-level keys:
{{
  "scores": {{
    "accurate": 1-5,
    "complete": 1-5,
    "no_invented_findings": 1-5,
    "clear": 1-5,
    "cautious_wording": 1-5
  }},
  "rationale": {{
    "accurate": "1 short sentence",
    "complete": "1 short sentence",
    "no_invented_findings": "1 short sentence",
    "clear": "1 short sentence",
    "cautious_wording": "1 short sentence"
  }},
  "flagged_phrases": ["exact unsupported or overconfident spans, if any"]
}}"""


# ---------------------------------------------------------------------------
# 01. Flag Evaluation (Patient-level split guard + metrics)
# ---------------------------------------------------------------------------

@dataclass
class SlicePrediction:
    patient_id: str
    slice_id: str
    label: int          # 1 = abnormal, 0 = normal
    score: float        # 0.0 to 1.0
    note: str = ""
    split: str = "test" # optional: train/val/test for leakage checking


def load_flags_csv(path: Path) -> List[SlicePrediction]:
    rows: List[SlicePrediction] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, r in enumerate(reader, start=1):
            norm = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in r.items()}
            pid = norm.get("patient_id") or norm.get("patient") or f"PT-{idx}"
            sid = norm.get("slice_id") or norm.get("slice") or str(idx)
            raw_label = norm.get("label") if "label" in norm else norm.get("ground_truth", "0")
            raw_score = norm.get("score") if "score" in norm else norm.get("prob", "0")
            label = 1 if float(raw_label) >= 0.5 else 0
            score = max(0.0, min(1.0, float(raw_score)))
            rows.append(
                SlicePrediction(
                    patient_id=pid,
                    slice_id=sid,
                    label=label,
                    score=score,
                    note=norm.get("note", ""),
                    split=norm.get("split", "test").lower() or "test",
                )
            )
    return rows


def check_patient_leakage(rows: List[SlicePrediction]) -> List[str]:
    splits_by_patient: Dict[str, set] = {}
    for r in rows:
        splits_by_patient.setdefault(r.patient_id, set()).add(r.split)
    leaked = sorted(p for p, s in splits_by_patient.items() if len(s) > 1)
    return leaked


def compute_confusion(rows: List[SlicePrediction], threshold: float) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    for r in rows:
        pred = 1 if r.score >= threshold else 0
        if r.label == 1 and pred == 1:
            tp += 1
        elif r.label == 0 and pred == 1:
            fp += 1
        elif r.label == 1 and pred == 0:
            fn += 1
        else:
            tn += 1

    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * precision * sensitivity / (precision + sensitivity)) if (precision + sensitivity) else 0.0
    return {
        "threshold": round(threshold, 2),
        "total_slices": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
    }


def compute_roc_auc(rows: List[SlicePrediction]) -> Optional[float]:
    pos = [r.score for r in rows if r.label == 1]
    neg = [r.score for r in rows if r.label == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def run_flag_evaluation(rows: List[SlicePrediction], threshold: float, out_dir: Path) -> Dict[str, Any]:
    leaked_patients = check_patient_leakage(rows)
    test_rows = [r for r in rows if r.split == "test"] or rows

    metrics = compute_confusion(test_rows, threshold)
    metrics["roc_auc"] = compute_roc_auc(test_rows)
    metrics["unique_patients"] = len({r.patient_id for r in test_rows})
    metrics["patient_leakage_detected"] = bool(leaked_patients)
    metrics["leaked_patient_ids"] = leaked_patients

    # Sweep thresholds for curve inspection
    sweep = [compute_confusion(test_rows, t / 100.0) for t in range(10, 96, 5)]
    best_f1 = max(sweep, key=lambda m: m["f1"]) if sweep else metrics

    # Export slice-level CSV compatible with the Brain MRI Review Assistant web app
    export_csv = out_dir / "flag_outcomes_export.csv"
    with export_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["patient_id", "slice_id", "label", "score", "outcome", "note"])
        for r in test_rows:
            pred = 1 if r.score >= threshold else 0
            outcome = (
                "TP" if r.label == 1 and pred == 1
                else "FP" if r.label == 0 and pred == 1
                else "FN" if r.label == 1 and pred == 0
                else "TN"
            )
            writer.writerow([r.patient_id, r.slice_id, r.label, f"{r.score:.4f}", outcome, r.note])

    return {
        "metrics_at_threshold": metrics,
        "best_f1_point": best_f1,
        "threshold_sweep": sweep,
        "export_csv": str(export_csv),
    }


# ---------------------------------------------------------------------------
# 02. Summary Scoring (LLM-as-a-Judge with 5-Criterion v2 Rubric)
# ---------------------------------------------------------------------------

def _extract_json_block(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def make_mock_judge() -> Callable[[str, Dict[str, Any]], Dict[str, Any]]:
    """Offline heuristic judge for smoke-testing the pipeline without an API key."""
    def _judge(_prompt: str, item: Dict[str, Any]) -> Dict[str, Any]:
        text = item.get("summary_text", "").lower()
        flags = item.get("flags", [])
        flagged_slices = [str(fl.get("slice_id")) for fl in flags]
        has_measurement = bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:cm|mm)\b", text))
        has_overclaim = bool(re.search(r"\bno other slices show abnormality\b|\bdefinitely\b|\bconfirmed normal\b", text))
        has_review_cue = "radiologist" in text or "review" in text
        has_hedging = any(w in text for w in ["may", "possible", "warrant", "potential", "could"])
        mentions_all_flags = all(sid in text for sid in flagged_slices) if flagged_slices else True

        flagged_phrases: List[str] = []
        if has_measurement:
            m = re.search(r"\b\d+(?:\.\d+)?\s*(?:cm|mm)\b", item.get("summary_text", ""))
            if m:
                flagged_phrases.append(f'"{m.group(0)}" (possible invented measurement)')
        if has_overclaim:
            flagged_phrases.append("overconfident exclusion phrase detected")

        return {
            "scores": {
                "accurate": 5 if mentions_all_flags and not has_overclaim else 3,
                "complete": 5 if (mentions_all_flags and has_review_cue) else 3,
                "no_invented_findings": 2 if has_measurement else 5,
                "clear": 4 if len(text.split()) <= 85 else 3,
                "cautious_wording": 2 if has_overclaim else (5 if has_hedging and has_review_cue else 3),
            },
            "rationale": {
                "accurate": "All flagged slices referenced." if mentions_all_flags else "Missing one or more flagged slice IDs.",
                "complete": "Covers flags and radiologist review cue." if has_review_cue else "Missing explicit radiologist review cue.",
                "no_invented_findings": "Hard-capped <=2 due to measurement not in inputs." if has_measurement else "No invented measurements detected.",
                "clear": "Concise triage summary length." if len(text.split()) <= 85 else "Summary could be tighter for rapid scanning.",
                "cautious_wording": "Contains overconfident phrasing." if has_overclaim else "Uses hedged non-diagnostic phrasing.",
            },
            "flagged_phrases": flagged_phrases,
        }
    return _judge


def make_gemini_judge(model_name: str) -> Callable[[str, Dict[str, Any]], Dict[str, Any]]:
    try:
        from google import genai  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install google-genai to use --judge-provider gemini: pip install google-genai") from exc

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
    client = genai.Client(api_key=api_key)

    def _judge(prompt: str, _item: Dict[str, Any]) -> Dict[str, Any]:
        resp = client.models.generate_content(model=model_name, contents=prompt)
        return _extract_json_block(resp.text or "{}")

    return _judge


def make_openai_judge(model_name: str) -> Callable[[str, Dict[str, Any]], Dict[str, Any]]:
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install openai to use --judge-provider openai: pip install openai") from exc

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
    client = OpenAI(api_key=api_key)

    def _judge(prompt: str, _item: Dict[str, Any]) -> Dict[str, Any]:
        resp = client.chat.completions.create(
            model=model_name,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        content = resp.choices[0].message.content or "{}"
        return _extract_json_block(content)

    return _judge


def run_summary_scoring(
    summaries: List[Dict[str, Any]],
    provider: str,
    model_name: str,
    out_dir: Path,
) -> Dict[str, Any]:
    if provider == "mock":
        judge_fn = make_mock_judge()
    elif provider == "gemini":
        judge_fn = make_gemini_judge(model_name)
    elif provider == "openai":
        judge_fn = make_openai_judge(model_name)
    else:
        raise ValueError(f"Unsupported judge provider: {provider}")

    results: List[Dict[str, Any]] = []
    totals = {k: 0.0 for k in RUBRIC_KEYS}

    for item in summaries:
        prompt = JUDGE_SYSTEM_PROMPT_V2.format(
            labels_json=json.dumps(item.get("labels", {})),
            flags_json=json.dumps(item.get("flags", [])),
            summary_text=item.get("summary_text", ""),
        )
        verdict = judge_fn(prompt, item)
        scores = verdict.get("scores", {})
        for k in RUBRIC_KEYS:
            totals[k] += float(scores.get(k, 0))
        results.append(
            {
                "summary_id": item.get("summary_id", "unknown"),
                "patient_id": item.get("patient_id", "unknown"),
                "scores": scores,
                "rationale": verdict.get("rationale", {}),
                "flagged_phrases": verdict.get("flagged_phrases", []),
            }
        )

    n = max(1, len(results))
    means = {k: round(totals[k] / n, 2) for k in RUBRIC_KEYS}
    out_file = out_dir / "summary_judge_scores.json"
    out_file.write_text(json.dumps({"provider": provider, "model": model_name, "means": means, "results": results}, indent=2), encoding="utf-8")

    return {"provider": provider, "count": len(results), "mean_scores": means, "results": results, "export_json": str(out_file)}


# ---------------------------------------------------------------------------
# 03. Check the Judge (Human vs. Judge Agreement & Cohen's Kappa)
# ---------------------------------------------------------------------------

def load_calibration_csv(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "summary_id": r["summary_id"].strip(),
                    "criterion": r["criterion"].strip(),
                    "judge_score": float(r["judge_score"]),
                    "human_score": float(r["human_score"]),
                    "excerpt": r.get("excerpt", "").strip(),
                }
            )
    return rows


def compute_cohens_kappa(binary_a: List[int], binary_b: List[int]) -> float:
    n = len(binary_a)
    if n == 0:
        return 0.0
    agree = sum(1 for a, b in zip(binary_a, binary_b) if a == b)
    po = agree / n
    pa = sum(binary_a) / n
    pb = sum(binary_b) / n
    pe = pa * pb + (1.0 - pa) * (1.0 - pb)
    if math.isclose(1.0 - pe, 0.0, abs_tol=1e-9):
        return 1.0
    return (po - pe) / (1.0 - pe)


def run_judge_calibration(rows: List[Dict[str, Any]], pass_cutoff: float = 4.0) -> Dict[str, Any]:
    j_bin = [1 if r["judge_score"] >= pass_cutoff else 0 for r in rows]
    h_bin = [1 if r["human_score"] >= pass_cutoff else 0 for r in rows]
    agree_count = sum(1 for a, b in zip(j_bin, h_bin) if a == b)
    po = agree_count / len(rows) if rows else 0.0
    kappa = compute_cohens_kappa(j_bin, h_bin)

    disagreements = []
    for r, jb, hb in zip(rows, j_bin, h_bin):
        if jb != hb:
            disagreements.append(
                {
                    "summary_id": r["summary_id"],
                    "criterion": r["criterion"],
                    "judge_score": r["judge_score"],
                    "human_score": r["human_score"],
                    "excerpt": r.get("excerpt", ""),
                }
            )

    return {
        "n_items": len(rows),
        "pass_cutoff": pass_cutoff,
        "exact_agreement": round(po, 4),
        "cohens_kappa": round(kappa, 4),
        "target_met": kappa >= 0.70,
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
    }


# ---------------------------------------------------------------------------
# Demo Fixtures
# ---------------------------------------------------------------------------

def get_demo_data() -> Tuple[List[SlicePrediction], List[Dict[str, Any]], List[Dict[str, Any]]]:
    flags = [
        SlicePrediction("PT-104", "1", 0, 0.14, "Unremarkable superior cortex", "test"),
        SlicePrediction("PT-104", "2", 0, 0.21, "Normal white matter", "test"),
        SlicePrediction("PT-104", "3", 1, 0.88, "Focal right frontal hyperintensity", "test"),
        SlicePrediction("PT-104", "4", 1, 0.91, "Peak lesion extent", "test"),
        SlicePrediction("PT-104", "5", 1, 0.72, "Inferior lesion margin", "test"),
        SlicePrediction("PT-104", "6", 0, 0.59, "Motion / edge artifact (FP)", "test"),
        SlicePrediction("PT-209", "3", 0, 0.62, "Periventricular bright edge (FP)", "test"),
        SlicePrediction("PT-209", "4", 1, 0.46, "Subtle left parietal change (FN)", "test"),
        SlicePrediction("PT-209", "5", 1, 0.79, "Left parietal hyperintensity", "test"),
        SlicePrediction("PT-315", "4", 0, 0.58, "Vascular bright spot (FP)", "test"),
        SlicePrediction("PT-315", "5", 0, 0.20, "Normal midline", "test"),
    ]
    summaries = [
        {
            "summary_id": "SUM-01",
            "patient_id": "PT-104",
            "labels": {"abnormal_slices": ["3", "4", "5"]},
            "flags": [{"slice_id": "3", "score": 0.88}, {"slice_id": "4", "score": 0.91}, {"slice_id": "5", "score": 0.72}, {"slice_id": "6", "score": 0.59}],
            "summary_text": "Slices 3, 4, 5, and 6 were flagged for possible focal signal change. Unflagged slices still require routine radiologist review. Final call rests with the radiologist.",
        },
        {
            "summary_id": "SUM-02",
            "patient_id": "PT-209",
            "labels": {"abnormal_slices": ["4", "5"]},
            "flags": [{"slice_id": "3", "score": 0.62}, {"slice_id": "5", "score": 0.79}],
            "summary_text": "Slices 3 and 5 are flagged with a possible ~1.4 cm abnormality requiring follow-up. No other slices show abnormality.",
        },
        {
            "summary_id": "SUM-03",
            "patient_id": "PT-315",
            "labels": {"abnormal_slices": []},
            "flags": [{"slice_id": "4", "score": 0.58}],
            "summary_text": "Slice 4 was flagged (0.58) and may reflect artifact or focal change. Direct confirmation by the radiologist is required before clearance.",
        },
    ]
    calibration = [
        {"summary_id": "SUM-01", "criterion": "accurate", "judge_score": 5, "human_score": 5, "excerpt": "Matches flagged slices"},
        {"summary_id": "SUM-01", "criterion": "clear", "judge_score": 2, "human_score": 5, "excerpt": "Hedging penalized in v1"},
        {"summary_id": "SUM-02", "criterion": "no_invented_findings", "judge_score": 4, "human_score": 2, "excerpt": "Missed ~1.4 cm invention"},
        {"summary_id": "SUM-02", "criterion": "cautious_wording", "judge_score": 2, "human_score": 2, "excerpt": "Overconfident exclusion"},
        {"summary_id": "SUM-03", "criterion": "complete", "judge_score": 4, "human_score": 4, "excerpt": "Lists slice 4 + review cue"},
        {"summary_id": "SUM-03", "criterion": "cautious_wording", "judge_score": 5, "human_score": 5, "excerpt": "Clear radiologist handoff"},
    ]
    return flags, summaries, calibration


def write_markdown_report(
    out_dir: Path,
    flag_res: Dict[str, Any],
    judge_res: Optional[Dict[str, Any]],
    cal_res: Optional[Dict[str, Any]],
) -> Path:
    m = flag_res["metrics_at_threshold"]
    lines = [
        "# Brain MRI Review Assistant — Evaluation Report",
        "",
        "## 01 · Flag Evaluation (Held-Out Unseen Scans)",
        f"- **Patients evaluated:** {m['unique_patients']} ({m['total_slices']} slices)",
        f"- **Patient-level leakage detected:** {'YES — FIX SPLIT!' if m['patient_leakage_detected'] else 'No (clean split)'}",
        f"- **Threshold:** {m['threshold']:.2f} | **Best F1 threshold:** {flag_res['best_f1_point']['threshold']:.2f} (F1 = {flag_res['best_f1_point']['f1']:.2%})",
        f"- **Caught (TP):** {m['tp']} | **Missed (FN):** {m['fn']} | **Wrongly Flagged (FP):** {m['fp']} | **Cleared (TN):** {m['tn']}",
        f"- **Sensitivity:** {m['sensitivity']:.2%} | **Specificity:** {m['specificity']:.2%} | **Precision:** {m['precision']:.2%} | **F1:** {m['f1']:.2%}"
        + (f" | **ROC-AUC:** {m['roc_auc']:.3f}" if m.get("roc_auc") is not None else ""),
        "",
    ]

    if judge_res:
        lines.append(f"## 02 · Summary Evaluation (LLM-as-a-Judge: `{judge_res['provider']}`)")
        for k, v in judge_res["mean_scores"].items():
            lines.append(f"- **{k}:** {v:.2f} / 5.00")
        lines.append("")

    if cal_res:
        lines.extend([
            "## 03 · Human vs. Judge Calibration",
            f"- **Items reviewed by hand:** {cal_res['n_items']} (Pass cutoff >= {cal_res['pass_cutoff']:.0f})",
            f"- **Exact agreement:** {cal_res['exact_agreement']:.1%}",
            f"- **Cohen's kappa (κ):** {cal_res['cohens_kappa']:.3f} ({'Meets >= 0.70 target' if cal_res['target_met'] else 'Below 0.70 target — refine rubric'})",
            f"- **Disagreements:** {cal_res['disagreement_count']}",
        ])
        for d in cal_res["disagreements"]:
            lines.append(f"  - `{d['summary_id']}` / **{d['criterion']}**: judge={d['judge_score']} vs human={d['human_score']} ({d['excerpt']})")
        lines.append("")

    report_path = out_dir / "evaluation_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Brain MRI Review Assistant flags, summaries, and judge calibration.")
    parser.add_argument("--demo", action="store_true", help="Run end-to-end on built-in simulated demo data.")
    parser.add_argument("--flags-csv", type=Path, help="Held-out predictions CSV (patient_id,slice_id,label,score,note,split).")
    parser.add_argument("--summaries-jsonl", type=Path, help="JSONL file with {summary_id,patient_id,labels,flags,summary_text}.")
    parser.add_argument("--calibration-csv", type=Path, help="Human vs judge CSV (summary_id,criterion,judge_score,human_score,excerpt).")
    parser.add_argument("--threshold", type=float, default=0.55, help="Abnormality flag threshold (default: 0.55).")
    parser.add_argument("--pass-cutoff", type=float, default=4.0, help="Score >= cutoff counts as Pass for Cohen's kappa (default: 4.0).")
    parser.add_argument("--judge-provider", choices=["mock", "gemini", "openai"], default="mock", help="LLM judge backend (default: mock).")
    parser.add_argument("--judge-model", type=str, default="gemini-2.5-flash", help="Model name for gemini/openai judge backend.")
    parser.add_argument("--out-dir", type=Path, default=Path("./eval_results"), help="Directory to write exported CSV/JSON/MD outputs.")
    args = parser.parse_args()

    if not args.demo and not args.flags_csv:
        parser.error("Provide --flags-csv (and optionally --summaries-jsonl / --calibration-csv) or run with --demo.")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        flag_rows, summary_rows, cal_rows = get_demo_data()
    else:
        flag_rows = load_flags_csv(args.flags_csv)
        summary_rows = []
        if args.summaries_jsonl:
            with args.summaries_jsonl.open("r", encoding="utf-8") as f:
                summary_rows = [json.loads(line) for line in f if line.strip()]
        cal_rows = load_calibration_csv(args.calibration_csv) if args.calibration_csv else []

    flag_res = run_flag_evaluation(flag_rows, args.threshold, args.out_dir)
    judge_res = run_summary_scoring(summary_rows, args.judge_provider, args.judge_model, args.out_dir) if summary_rows else None
    cal_res = run_judge_calibration(cal_rows, args.pass_cutoff) if cal_rows else None

    report_path = write_markdown_report(args.out_dir, flag_res, judge_res, cal_res)

    summary_json = {
        "flags": flag_res,
        "judge": judge_res,
        "calibration": cal_res,
        "report_md": str(report_path),
    }
    (args.out_dir / "evaluation_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    print(report_path.read_text(encoding="utf-8"))
    print(f"Saved artifacts to: {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
