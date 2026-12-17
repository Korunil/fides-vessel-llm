#!/usr/bin/env python
"""FIDES - Step 40: compare FIDES variants side by side (CPU, seconds).

Each --set is NAME=FOLDER_PATTERN, where the pattern contains {seed}; the summaries (evidence_summary.json of Step 22)
of the listed seeds are averaged. Reports accuracy, repair only, evidence route alone, tier A share and accuracies,
deletion (cited / control), sufficiency, citations (supported / hallucinated against the annotations), simulated
correction, accuracy at 80% coverage and the leakage check (cue-only classifier on teacher, teacher 0/1, distilled,
distilled 0/1 cues).

Usage (from D:\\FIDES):
  python scripts\\40_variant_table.py --out D:\\FIDES\\outputs\\variants_report.md --seeds 0 1 2 3 4 ^
      --set "FIDES=D:\\FIDES\\outputs\\seeds\\seed{seed}\\evidence_v3" ^
      --set "without DINOv2=D:\\FIDES\\outputs\\seeds\\seed{seed}\\evidence_v3_nodino"
"""
import argparse
import json
from pathlib import Path

import numpy as np


def get(j, path):
    for k in path.split("/"):
        if not isinstance(j, dict) or k not in j:
            return np.nan
        j = j[k]
    return float(j) if isinstance(j, (int, float)) and j is not None else np.nan


METRICS = [
    ("Accuracy", "op/test"), ("Repair only (same features)", "repair_only_test"), ("Evidence route alone", "cbm_only_test"),
    ("Tier A share", "op/agree_test"), ("Tier A accuracy", "tier_a_acc"), ("Tier B accuracy", "tier_b_acc"),
    ("Deletion: cited", "deletion_flip"), ("Deletion: control", "deletion_flip_control"), ("Sufficiency", "sufficiency"),
    ("Correction: before", "tti/routed_before"), ("Correction: after", "tti/routed_after"),
    ("Accuracy at 80% coverage", "abstention/acc_conf@0.8"),
    ("Leakage: cue-only on teacher", "leakage/teacher"), ("Leakage: teacher 0/1", "leakage/teacher_hard"),
    ("Leakage: cue-only on distilled", "leakage/distilled"), ("Leakage: distilled 0/1", "leakage/distilled_hard"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2", "3", "4"])
    a = ap.parse_args()
    names, data = [], []
    for s in a.set:
        nm, pat = s.split("=", 1)
        js = []
        for sd in a.seeds:
            f = Path(pat.format(seed=sd)) / "evidence_summary.json"
            if f.exists():
                js.append(json.load(open(f, encoding="utf-8")))
        names.append(f"{nm} ({len(js)})")
        data.append(js)
    L = ["# FIDES variants", "", "Mean over the splits found (number in brackets); +- SD where more than one.", "",
         "| Measure | " + " | ".join(names) + " |", "| --- " * (len(names) + 1) + "|"]
    for lab, path in METRICS:
        cells = []
        for js in data:
            v = np.array([get(j, path) for j in js])
            v = v[~np.isnan(v)]
            cells.append("-" if not len(v) else (f"{100 * v.mean():.1f}" + (f" +- {100 * v.std(ddof=1):.1f}" if len(v) > 1 else "")))
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    cit = []
    for js in data:
        P = sum(j.get("citations", {}).get("P", 0) for j in js)
        A = sum(j.get("citations", {}).get("A", 0) for j in js)
        N = sum(j.get("citations", {}).get("N", 0) for j in js)
        cit.append(f"{P / (P + A + N):.1%} / {A / (P + A + N):.1%}" if P + A + N else "-")
    L.append("| Citations supported / hallucinated (pooled) | " + " | ".join(cit) + " |")
    res = [", ".join(sorted({str(j.get('residual')) for j in js})) for js in data]
    L.append("| Residual features | " + " | ".join(res) + " |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
