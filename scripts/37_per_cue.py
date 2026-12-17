#!/usr/bin/env python
"""FIDES - Step 37: per-cue diagnostics over splits (CPU, seconds).

Reads the 'per_cue' block that Step 22 writes to evidence_summary.json (Step 22 of 5 Dec or later) and tabulates,
for each of the sixteen cues: on how many splits it was usable and citable, its annotated present/absent counts used
for calibration, its non-test and test AUROC against the annotations, and the cross-validated correlation of its
distilled head with the teacher (mean, min-max over splits). Also lists the usable and citable cues per split.

Usage (from D:\\FIDES):
  python scripts\\37_per_cue.py --out D:\\FIDES\\outputs\\per_cue ^
      --runs D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3_cues ... D:\\FIDES\\outputs\\seeds\\seed4\\evidence_v3_cues
"""
import argparse
import json
from pathlib import Path

import numpy as np


def rng(v, fmt="{:.2f}"):
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return "-"
    return (fmt.format(np.mean(v)) + (f" ({fmt.format(min(v))}–{fmt.format(max(v))})" if len(v) > 1 else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S = []
    for r in a.runs:
        j = json.load(open(Path(r) / "evidence_summary.json", encoding="utf-8"))
        if "per_cue" not in j:
            raise SystemExit(f"{r}: no per_cue block; rerun Step 22 (version of 5 Dec or later)")
        S.append((Path(r).parent.name, j))
    cues = list(S[0][1]["per_cue"])
    L = ["# Per-cue diagnostics over splits", "",
         f"Splits: {', '.join(n for n, _ in S)}. Usable: at least 5 present and 5 absent calibration annotations; "
         "citable: usable and non-test AUROC >= 0.75. AUROC against the annotations (non-test = calibration crops; "
         "test = annotated test crops); r = 5-fold block-CV correlation of the distilled head with the teacher. "
         "Values: mean (min–max) over splits.", "",
         "| Cue | Usable (splits) | Citable (splits) | Calibration P/A (seed 0) | AUROC non-test | AUROC test | Distillation r |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    rows = {}
    for q in cues:
        pc = [j["per_cue"][q] for _, j in S]
        rows[q] = {"usable": sum(p["usable"] for p in pc), "citable": sum(p["citable"] for p in pc),
                   "auroc_train": [p["auroc_train"] for p in pc], "auroc_test": [p["auroc_test"] for p in pc],
                   "r": [p["distill_r_cv"] for p in pc]}
        L.append(f"| {q} | {rows[q]['usable']}/{len(S)} | {rows[q]['citable']}/{len(S)} | {pc[0]['annotations_calibration']} | "
                 f"{rng(rows[q]['auroc_train'])} | {rng(rows[q]['auroc_test'])} | {rng(rows[q]['r'])} |")
    L += ["", "## Per split", "", "| Split | Cue layer, ridge | Usable | Citable |", "| --- | --- | --- | --- |"]
    for n, j in S:
        L.append(f"| {n} | {j['cue_layer']}, {j['ridge']} | {' '.join(j['usable'])} ({len(j['usable'])}) | "
                 f"{' '.join(j['citable'])} ({len(j['citable'])}) |")
    (out / "per_cue_report.md").write_text("\n".join(L), encoding="utf-8")
    json.dump(rows, open(out / "per_cue.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
