#!/usr/bin/env python
"""FIDES - Step 35: confusion matrix of FIDES on the block-split test sets (CPU, seconds).

Reads evidence_per_crop.csv (Step 22) of each split; writes confusion_report.md and confusion.json:
pooled counts over the splits, row-normalised recall (mean +- SD over splits), and the most frequent confusions,
overall and separately for tier A and tier B answers.

Usage (from D:\\FIDES):
  python scripts\\35_confusion.py --out D:\\FIDES\\outputs\\confusion ^
      --runs D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3 ... D:\\FIDES\\outputs\\seeds\\seed4\\evidence_v3
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

CL = ["ore carrier", "bulk cargo carrier", "general cargo ship", "container ship", "fishing boat", "passenger ship"]
AB = ["Ore", "Bulk", "Gen. cargo", "Container", "Fishing", "Passenger"]


def confusion(rows):
    M = np.zeros((6, 6), int)
    for r in rows:
        M[CL.index(r["label"]), CL.index(r["answer"])] += 1
    return M


def table(M, title, row_pct=None, sd=None):
    L = [f"### {title}", "", "| True \\ Answer | " + " | ".join(AB) + " | n | Recall |", "| --- " * 9 + "|"]
    for i in range(6):
        n = M[i].sum()
        cells = []
        for j in range(6):
            pct = M[i, j] / n if n else np.nan
            cells.append(f"{M[i, j]} ({pct:.1%})")
        rec = f"{M[i, i] / n:.1%}" if n else "-"
        if row_pct is not None:
            rec = f"{row_pct[i]:.1%} +- {sd[i]:.1%}"
        L.append(f"| {AB[i]} | " + " | ".join(cells) + f" | {n} | {rec} |")
    L.append(f"\nAccuracy {np.trace(M) / M.sum():.1%} on {M.sum()} crop-split pairs.\n")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per, allrows = [], []
    for run in a.runs:
        rows = [r for r in csv.DictReader(open(Path(run) / "evidence_per_crop.csv", encoding="utf-8")) if r["split"] == "test"]
        allrows += rows
        per.append(confusion(rows))
    P = sum(per)
    rec = np.array([np.diag(M) / M.sum(1) for M in per])
    L = ["# FIDES confusion matrices (block-split test sets)", "",
         f"Splits: {len(per)}. Counts are crop-split pairs pooled over the splits; percentages are row shares "
         "(share of vessels of the true class given each answer). Recall column: mean +- SD over splits.", ""]
    L += table(P, "All answers", rec.mean(0), rec.std(0, ddof=1) if len(per) > 1 else np.zeros(6))
    for t in ("A", "B"):
        L += table(confusion([r for r in allrows if r["tier"] == t]), f"Tier {t} answers")
    off = [(P[i, j], CL[i], CL[j]) for i in range(6) for j in range(6) if i != j]
    off.sort(reverse=True)
    err = P.sum() - np.trace(P)
    L += ["### Most frequent confusions (pooled)", "", "| True | Answer | Count | Share of all errors | Share of true class |",
          "| --- | --- | --- | --- | --- |"]
    for c, t, p in off[:10]:
        L.append(f"| {t} | {p} | {c} | {c / err:.1%} | {c / P[CL.index(t)].sum():.1%} |")
    cargo = [0, 1, 2, 3]
    within = sum(P[i, j] for i in cargo for j in cargo if i != j)
    L += ["", f"Errors among the four cargo classes (ore, bulk, general cargo, container): {within} of {err} "
              f"({within / err:.1%}); errors involving fishing or passenger vessels: {err - within} ({(err - within) / err:.1%}).", ""]
    (out / "confusion_report.md").write_text("\n".join(L), encoding="utf-8")
    json.dump({"classes": CL, "pooled": P.tolist(), "per_split": [M.tolist() for M in per],
               "recall_mean": rec.mean(0).tolist(), "recall_sd": rec.std(0, ddof=1).tolist() if len(per) > 1 else None},
              open(out / "confusion.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
