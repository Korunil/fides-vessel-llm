#!/usr/bin/env python
"""
FIDES - Step 50: do tier B flags find errors that confidence alone would not? (CPU, numpy; no refitting)
======================================================================================================
For each set of runs (block splits, unseen campaigns, unseen cameras; FIDES or any Step 22 run), from
evidence_per_crop_extra.csv (test rows): the tier B answers (the visual residual overruled the evidence route) against
the same number of lowest-confidence answers of the same run (a confidence flag at matched coverage).

Reported, pooled over the runs of a set: share of answers flagged; share of all errors inside the flag; error rate
inside the flag; overlap of the two flags; errors caught by either flag (union) and only by tier B. 95% intervals by
block bootstrap (capture blocks of groups.csv, resampled within each run; flags held fixed).

Usage (from D:\\FIDES):
  python scripts\\50_flags_vs_confidence.py --out D:\\FIDES\\outputs\\audit ^
      --set "FIDES, block splits=D:\\FIDES\\outputs\\seeds\\seed*\\evidence_v3" ^
      --set "FIDES, unseen campaigns=D:\\FIDES\\outputs\\campaign\\hold_*" ^
      --leak D:\\FIDES\\outputs\\leakage --groups D:\\FIDES\\data\\splits_F_t60\\groups.csv
"""
import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", required=True, help='"Label=glob of run folders"')
    ap.add_argument("--leak", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    img_of = {r["crop_id"]: r["img_id"] for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8"))}
    blk = {r["img_id"]: r.get("sequence", r["img_id"]) for r in csv.DictReader(open(a.groups, encoding="utf-8"))}

    def stats(err, B, Lc):
        ne = err.sum()
        U = B | Lc
        return {"n": int(len(err)), "acc": 1 - err.mean(), "B_share": B.mean(), "L_share": Lc.mean(),
                "err_in_B": err[B].sum() / ne if ne else np.nan, "err_in_L": err[Lc].sum() / ne if ne else np.nan,
                "rate_B": err[B].mean() if B.any() else np.nan, "rate_L": err[Lc].mean() if Lc.any() else np.nan,
                "rate_A": err[~B].mean() if (~B).any() else np.nan,
                "overlap": (B & Lc).sum() / B.sum() if B.any() else np.nan, "U_share": U.mean(),
                "err_in_U": err[U].sum() / ne if ne else np.nan,
                "err_only_B": (err & B & ~Lc).sum() / ne if ne else np.nan,
                "err_only_L": (err & Lc & ~B).sum() / ne if ne else np.nan}

    res, L = {}, ["# Step 50 - tier B flags against a confidence flag of the same size", "",
                  "Confidence flag: in each run, the lowest-confidence answers, as many as that run's tier B answers. "
                  "Shares of errors are of all errors of the set; intervals: block bootstrap, flags fixed.", ""]
    hdr = ("| Set | runs | answers | accuracy | flagged | errors in tier B | errors in confidence flag | difference "
           "(confidence - tier B) | error rate: tier B / confidence flag / tier A | overlap | errors in either | "
           "errors only tier B / only confidence |")
    L += [hdr, "| " + " | ".join(["---"] * 12) + " |"]
    for s in a.set:
        label, pat = s.split("=", 1)
        runs = sorted(d for d in glob.glob(pat) if Path(d, "evidence_per_crop_extra.csv").exists())
        if not runs:
            print(f"{label}: no runs match {pat}")
            continue
        per = []
        for d in runs:
            rows = [r for r in csv.DictReader(open(Path(d, "evidence_per_crop_extra.csv"), encoding="utf-8"))
                    if r["split"] == "test"]
            err = np.array([r["answer"] != r["label"] for r in rows])
            conf = np.array([float(r["confidence"]) for r in rows])
            B = np.array([r["tier"] == "B" for r in rows])
            Lc = np.zeros(len(rows), bool)
            Lc[np.argsort(conf, kind="stable")[: B.sum()]] = True
            b = np.array([str(blk.get(img_of.get(r["crop_id"], ""), img_of.get(r["crop_id"], r["crop_id"]))) for r in rows])
            per.append((err, B, Lc, {x: np.where(b == x)[0] for x in np.unique(b)}))
        cat = lambda k: np.concatenate([p[k] for p in per])
        st = stats(cat(0), cat(1), cat(2))
        bt = {k: [] for k in ("err_in_B", "err_in_L", "diff", "err_in_U")}
        for _ in range(a.boot):
            parts = []
            for err, B, Lc, ix in per:
                keys = list(ix)
                rows = np.concatenate([ix[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
                parts.append((err[rows], B[rows], Lc[rows]))
            e_, B_, L_ = (np.concatenate([p[k] for p in parts]) for k in range(3))
            s_ = stats(e_, B_, L_)
            bt["err_in_B"].append(s_["err_in_B"])
            bt["err_in_L"].append(s_["err_in_L"])
            bt["diff"].append(s_["err_in_L"] - s_["err_in_B"])
            bt["err_in_U"].append(s_["err_in_U"])
        ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in bt.items()}
        st["ci"] = ci
        st["runs"] = [str(d) for d in runs]
        res[label] = st
        p = lambda x: f"{100 * x:.1f}%"
        c = lambda k: f" ({100 * ci[k][0]:.1f}-{100 * ci[k][1]:.1f})"
        L.append(f"| {label} | {len(runs)} | {st['n']} | {p(st['acc'])} | {p(st['B_share'])} | {p(st['err_in_B'])}{c('err_in_B')} | "
                 f"{p(st['err_in_L'])}{c('err_in_L')} | {100 * (st['err_in_L'] - st['err_in_B']):+.1f} points "
                 f"({100 * ci['diff'][0]:+.1f} to {100 * ci['diff'][1]:+.1f}) | {p(st['rate_B'])} / {p(st['rate_L'])} / "
                 f"{p(st['rate_A'])} | {p(st['overlap'])} | {p(st['err_in_U'])} at {p(st['U_share'])} flagged | "
                 f"{p(st['err_only_B'])} / {p(st['err_only_L'])} |")
    L += ["", "Reading: if the confidence flag holds clearly more errors at the same coverage, tier B is not the better "
              "deferral flag on its own; its value is then the reason it gives (the evidence route was overruled) and "
              "the errors it adds to a confidence flag (errors only tier B)."]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "flags_vs_confidence.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "flags_vs_confidence.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
