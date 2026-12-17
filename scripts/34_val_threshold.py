#!/usr/bin/env python
"""FIDES - Step 34: abstention threshold fixed on VALIDATION, applied to test (CPU, seconds).

For each split: the confidence threshold that keeps 80% (and 90%, 70%) of VALIDATION crops is applied unchanged
to the test crops; reports the resulting test coverage and accuracy, next to the test-quantile rule used in the paper.
Reads evidence_per_crop_extra.csv (Step 22; all crops, column 'split' = train/val/test, column 'confidence').

Usage (from D:\\FIDES):
  python scripts\\34_val_threshold.py --runs D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3 ... seed4\\evidence_v3
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def load(run):
    f = Path(run) / "evidence_per_crop_extra.csv"
    col = "confidence"
    if not f.exists():                      # older Step 22 runs: p_answer is the same quantity (3 decimals)
        f, col = Path(run) / "evidence_per_crop.csv", "p_answer"
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    out = {}
    for s in ("val", "test"):
        r = [x for x in rows if x["split"] == s]
        out[s] = (np.array([float(x[col]) for x in r]), np.array([x["label"] == x["answer"] for x in r]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--cov", nargs="*", type=float, default=[0.9, 0.8, 0.7])
    a = ap.parse_args()
    print("| split | target | test-quantile acc | val threshold | test coverage | test acc (val threshold) |")
    print("| --- | --- | --- | --- | --- | --- |")
    agg = {c: [] for c in a.cov}
    for run in a.runs:
        d = load(run)
        cv, _ = d["val"]
        ct, ok = d["test"]
        for c in a.cov:
            n = max(1, int(round(c * len(ct))))
            q_acc = ok[np.argsort(-ct, kind="mergesort")[:n]].mean()
            thr = np.quantile(cv, 1 - c)
            keep = ct >= thr
            agg[c].append((q_acc, keep.mean(), ok[keep].mean()))
            print(f"| {Path(run).parent.name} | {c:.0%} | {q_acc:.1%} | {thr:.4f} | {keep.mean():.1%} | {ok[keep].mean():.1%} |")
    for c in a.cov:
        m = np.array(agg[c])
        print(f"| mean | {c:.0%} | {m[:, 0].mean():.1%} | | {m[:, 1].mean():.1%} +- {m[:, 1].std(ddof=1):.1%} "
              f"| {m[:, 2].mean():.1%} +- {m[:, 2].std(ddof=1):.1%} |")
    print(f"\nval crops: {len(cv)}, test crops: {len(ct)} (last split)")


if __name__ == "__main__":
    main()
