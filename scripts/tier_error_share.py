#!/usr/bin/env python3
"""Share of all errors that fall in tier B (FIDES), counted directly from per-vessel output files.

Usage (Windows cmd, from any folder):
    python tier_error_share.py --label "Block splits" D:\\FIDES\\...\\seed0\\evidence_per_crop.csv D:\\FIDES\\...\\seed1\\evidence_per_crop.csv ...
    python tier_error_share.py --label "Unseen campaigns" <the per-vessel files of the campaign runs>
    python tier_error_share.py --label "Unseen cameras"   <the per-vessel files of the four LOCO folds>

Each file needs one row per test vessel with a correctness column (1/0 or True/False) and a tier column
(A/B, or 1/0 meaning tier A yes/no). Column names are detected; override with --correct / --tier.
Files are pooled (every vessel counts once per file), and per-file results are printed as well.
"""
import argparse
import sys

import pandas as pd

CORRECT_NAMES = ["correct", "is_correct", "hit", "right"]
TIER_NAMES = ["tier", "tier_label", "tierA", "tier_a", "is_tier_a", "evidence_agrees"]


def pick(cols, wanted, given, what):
    if given:
        if given not in cols:
            sys.exit(f"Column '{given}' not found; columns are: {list(cols)}")
        return given
    for name in wanted:
        if name in cols:
            return name
    sys.exit(f"No {what} column found; columns are: {list(cols)}. Pass --{what} <name>.")


def to_tier_a(series):
    s = series.astype(str).str.strip().str.upper()
    if set(s.unique()) <= {"A", "B"}:
        return s.eq("A")
    return s.isin(["1", "TRUE", "1.0"])


def summarise(df, name):
    n = len(df)
    a = df[df.tier_a]
    b = df[~df.tier_a]
    err_a = int((~a.ok).sum())
    err_b = int((~b.ok).sum())
    err = err_a + err_b
    print(f"{name}: n={n}  accuracy={df.ok.mean()*100:.1f}%  "
          f"tier A share={len(a)/n*100:.1f}%  acc A={a.ok.mean()*100:.1f}%  acc B={b.ok.mean()*100:.1f}%  "
          f"errors={err} (A {err_a}, B {err_b})  share of errors in tier B={err_b/err*100:.1f}%")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--label", default="Pooled")
    p.add_argument("--correct")
    p.add_argument("--tier")
    p.add_argument("--split", default="test", help="keep rows with this value in the 'split' column ('all' keeps every row)")
    args = p.parse_args()

    frames = []
    for f in args.files:
        d = pd.read_csv(f)
        if "split" in d.columns:
            print(f"  {f}: split values {d['split'].value_counts().to_dict()}; tier values "
                  f"{d[args.tier or 'tier'].value_counts().to_dict() if (args.tier or 'tier') in d.columns else 'n/a'}")
            if args.split != "all":
                d = d[d["split"].astype(str) == args.split]
                if d.empty:
                    sys.exit(f"No rows with split == '{args.split}' in {f}; pass --split <value> or --split all.")
        t = pick(d.columns, TIER_NAMES, args.tier, "tier")
        if args.correct is None and not any(n in d.columns for n in CORRECT_NAMES) \
                and {"label", "answer"} <= set(d.columns):
            ok = d["label"].astype(str).str.strip() == d["answer"].astype(str).str.strip()
        else:
            c = pick(d.columns, CORRECT_NAMES, args.correct, "correct")
            ok = d[c].astype(str).str.strip().str.upper().isin(["1", "TRUE", "1.0"])
        d = pd.DataFrame({"ok": ok.values, "tier_a": to_tier_a(d[t]).values})
        summarise(d, f"  {f}")
        frames.append(d)
    summarise(pd.concat(frames, ignore_index=True), args.label)


if __name__ == "__main__":
    main()
