"""Macro-F1 of FIDES and of the evidence route alone on the five block-split test sets.

Usage (from D:\\FIDES):  python scripts\\macro_f1.py
Reads <root>\\seed{0..4}\\evidence_v3\\evidence_per_crop.csv (columns crop_id, split, label, answer,
evidence_route). Reports mean +- SD over splits (population SD, as in Table 10) and per-class F1 for FIDES.
"""
import argparse
import csv
from pathlib import Path
from statistics import mean, pstdev


def f1_per_class(y, p, classes):
    out = {}
    for c in classes:
        tp = sum(a == c and b == c for a, b in zip(y, p))
        fp = sum(a != c and b == c for a, b in zip(y, p))
        fn = sum(a == c and b != c for a, b in zip(y, p))
        out[c] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\FIDES\outputs\seeds")
    ap.add_argument("--run", default="evidence_v3")
    a = ap.parse_args()
    res = {"FIDES": [], "Evidence route alone": []}
    per_class, per_recall = {}, {}
    for s in range(5):
        f = Path(a.root, f"seed{s}", a.run, "evidence_per_crop.csv")
        with open(f, encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r.get("split", "test") == "test"]
        y = [r["label"] for r in rows]
        classes = sorted(set(y))
        for name, col in (("FIDES", "answer"), ("Evidence route alone", "evidence_route")):
            p = [r[col] for r in rows]
            pc = f1_per_class(y, p, classes)
            res[name].append(mean(pc.values()))
            if name == "FIDES":
                for c, v in pc.items():
                    per_class.setdefault(c, []).append(v)
                    n_c = sum(a_ == c for a_ in y)
                    tp = sum(a_ == c and b_ == c for a_, b_ in zip(y, p))
                    per_recall.setdefault(c, []).append(tp / n_c if n_c else 0.0)
        acc = mean(a_ == b_ for a_, b_ in zip(y, [r["answer"] for r in rows]))
        print(f"seed{s}: n={len(rows)}  FIDES acc {100 * acc:.1f}  macro-F1 {100 * res['FIDES'][-1]:.1f}  "
              f"evidence route macro-F1 {100 * res['Evidence route alone'][-1]:.1f}")
    print()
    for name, v in res.items():
        print(f"{name}: macro-F1 {100 * mean(v):.1f} +- {100 * pstdev(v):.1f}")
    from statistics import stdev
    print("\nFIDES per class over splits: recall and F1, mean +- population SD | +- sample SD")
    print("(recall should reproduce Table H.2; use the SD convention that matches it)")
    for c in sorted(per_class):
        r, f = per_recall[c], per_class[c]
        print(f"  {c:20s} recall {100 * mean(r):.1f} +- {100 * pstdev(r):.1f} | {100 * stdev(r):.1f}"
              f"   F1 {100 * mean(f):.1f} +- {100 * pstdev(f):.1f} | {100 * stdev(f):.1f}")


if __name__ == "__main__":
    main()
