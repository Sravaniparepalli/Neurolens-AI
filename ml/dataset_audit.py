#!/usr/bin/env python3
"""Day 1 dataset inspection & strict patient-level split generator for Mars-Shot-X-Dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".nii", ".gz", ".dcm", ".dicom"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def infer_subject_id(rel_path: Path) -> str:
    """Infer patient/subject ID from folder hierarchy or filename prefix."""
    if len(rel_path.parts) >= 3:
        return rel_path.parts[-2]
    stem = rel_path.stem.split("_")[0].split("-")[0]
    return stem or rel_path.stem


def audit_dataset(data_dir: Path, out_dir: Path, seed: int = 42) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    ext_counts = Counter(p.suffix.lower() for p in files)
    class_counts = Counter(p.parent.name for p in files)

    subjects = defaultdict(list)
    dup_hashes = defaultdict(list)
    for p in files:
        rel = p.relative_to(data_dir)
        sid = infer_subject_id(rel)
        subjects[sid].append((str(rel), p.parent.name))
        if p.stat().st_size < 50 * 1024 * 1024:
            dup_hashes[sha256_file(p)].append(str(rel))

    dups = [v for v in dup_hashes.values() if len(v) > 1]

    # Strict patient-level 70/15/15 split
    subj_ids = sorted(subjects.keys())
    rng = random.Random(seed)
    rng.shuffle(subj_ids)
    n = len(subj_ids)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    split_map = {}
    for i, sid in enumerate(subj_ids):
        split_map[sid] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")

    manifest_path = out_dir / "split_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject_id", "rel_path", "folder_label", "split"])
        for sid in subj_ids:
            for rel_p, label in subjects[sid]:
                w.writerow([sid, rel_p, label, split_map[sid]])

    report = {
        "data_dir": str(data_dir),
        "total_files": len(files),
        "unique_subjects_inferred": len(subj_ids),
        "extensions": dict(ext_counts),
        "folder_label_counts": dict(class_counts),
        "duplicate_file_groups": len(dups),
        "split_subject_counts": dict(Counter(split_map.values())),
        "manifest_sha256": sha256_file(manifest_path),
        "license_file_present": any((data_dir / name).exists() for name in ("LICENSE", "LICENSE.md", "LICENSE.txt")),
    }
    (out_dir / "dataset_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./artifacts"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    audit_dataset(args.data_dir, args.out_dir, args.seed)
