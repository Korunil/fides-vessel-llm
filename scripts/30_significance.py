#!/usr/bin/env python
"""
FIDES - Step 30: confidence intervals and paired tests for the headline results (CPU only, numpy)
==================================================================================================
Reads, for each clean split (seed), Step 22's evidence_per_crop.csv + evidence_per_crop_extra.csv (paired per-crop
outcomes), and optionally Step 28's conditions.csv. Test crops only.

Uncertainty: block bootstrap. Test crops are resampled by capture block (the 'sequence' of groups.csv), never as single
crops, because crops of one block are not independent. Per split: 95 % percentile interval from --boot replicates.
Pooled over splits: in each replicate every split is resampled independently and the statistic is averaged over
splits; the interval of that average is reported. The splits share images (each image is in the test half of some
seeds), so the pooled interval is an approximation; the per-split intervals and the sign over splits are the
conservative reading.

Paired tests (per split): exact McNemar for FIDES vs repair only, and for accuracy before vs after operator
correction (annotated test crops).

Statistics
  acc                 FIDES accuracy
  repair - FIDES   accuracy cost of routing the answer through evidence
  tier A - tier B     accuracy where the evidence decides vs where the residual overrules it
  deletion            share of answers changed by flipping the cited cues minus the matched control
  ablation            same with mean ablation
  correction gain     accuracy after replacing cue predictions by annotations minus before (annotated test crops)
  acc @ 80 % cov.     accuracy on the 80 % most confident answers;  AURC
  occluded - not      class-standardised accuracy difference, crops >= 10 % covered by another box minus not (needs
                      --conditions); low contrast likewise (crop SD < 25)

Usage (from D:\\FIDES):
  python scripts\\30_significance.py --runs D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3 ... seed4\\evidence_v3 ^
      --groups D:\\FIDES\\data\\splits_F_t60\\groups.csv --conditions D:\\FIDES\\outputs\\conditions\\conditions.csv ^
      --out D:\\FIDES\\outputs\\significance
Outputs: significance_report.md, significance_summary.json
"""
import argparse
import csv
import json
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def aurc(conf, ok):
    o = ok[np.argsort(-conf)].astype(float)
    return float(np.mean(1 - np.cumsum(o) / np.arange(1, len(o) + 1)))


def acc_at(conf, ok, cov):
    k = max(1, int(round(cov * len(ok))))
    return float(ok[np.argsort(-conf)[:k]].mean())


def load_run(d, blocks, cond):
    d = Path(d)
    main = {r["crop_id"]: r for r in csv.DictReader(open(d / "evidence_per_crop.csv", encoding="utf-8")) if r["split"] == "test"}
    ex = [r for r in csv.DictReader(open(d / "evidence_per_crop_extra.csv", encoding="utf-8")) if r["split"] == "test"]
    if len(ex) != len(main):
        raise SystemExit(f"{d}: per-crop files disagree ({len(ex)} vs {len(main)} test rows)")
    R = {}
    R["id"] = np.array([r["crop_id"] for r in ex])
    img = [c.rsplit("_", 1)[0] for c in R["id"]]
    R["blk"] = np.array([str(blocks.get(i, i)) for i in img])
    lab = np.array([r["label"] for r in ex])
    R["lab"] = lab
    R["ok"] = np.array([r["answer"] == r["label"] for r in ex])
    R["ok_rep"] = np.array([r["repair_answer"] == r["label"] for r in ex])
    R["conf"] = np.array([float(r["confidence"]) for r in ex])
    R["A"] = np.array([r["tier"] == "A" for r in ex])
    nan = float("nan")
    f = lambda v: float(v) if v != "" else nan
    R["del"], R["del_c"] = np.array([f(r["del_changed"]) for r in ex]), np.array([f(r["del_ctl"]) for r in ex])
    R["abl"], R["abl_c"] = np.array([f(r["abl_changed"]) for r in ex]), np.array([f(r["abl_ctl"]) for r in ex])
    R["tti"] = np.array([r["tti_answer"] != "" for r in ex])
    R["ok_tti"] = np.array([r["tti_answer"] == r["label"] for r in ex])
    if cond:
        R["occ"] = np.array([float(cond[c]["overlap"]) >= 0.10 if c in cond else False for c in R["id"]])
        R["lowc"] = np.array([float(cond[c]["contrast"]) < 25 if c in cond else False for c in R["id"]])
        R["has_c"] = np.array([c in cond for c in R["id"]])
    return R


def std_diff(ok, lab, flag, valid):
    """class-standardised accuracy difference flag minus not-flag, weighted by the flagged count per class"""
    num, w = 0.0, 0
    for c in np.unique(lab):
        m1, m0 = valid & (lab == c) & flag, valid & (lab == c) & ~flag
        if m1.sum() >= 5 and m0.sum() >= 5:
            num += m1.sum() * (ok[m1].mean() - ok[m0].mean())
            w += m1.sum()
    return num / w if w else float("nan")


def stats(R, rows, has_cond):
    g = {k: v[rows] for k, v in R.items()}
    ok, A = g["ok"], g["A"]
    s = {"acc": ok.mean(), "repair - FIDES": g["ok_rep"].mean() - ok.mean(),
         "tier A - tier B": (ok[A].mean() if A.any() else np.nan) - (ok[~A].mean() if (~A).any() else np.nan),
         "tier A share": A.mean()}
    m = ~np.isnan(g["del"])
    s["deletion: cited - control"] = (np.nanmean(g["del"][m]) - np.nanmean(g["del_c"][m])) if m.any() else np.nan
    m = ~np.isnan(g["abl"])
    s["ablation: cited - control"] = (np.nanmean(g["abl"][m]) - np.nanmean(g["abl_c"][m])) if m.any() else np.nan
    t = g["tti"]
    s["correction gain"] = (g["ok_tti"][t].mean() - ok[t].mean()) if t.any() else np.nan
    s["acc @ 80% coverage"] = acc_at(g["conf"], ok, 0.8)
    s["AURC"] = aurc(g["conf"], ok)
    if has_cond:
        s["occluded - not occluded (within class)"] = std_diff(ok, g["lab"], g["occ"], g["has_c"])
        s["low contrast - not (within class)"] = std_diff(ok, g["lab"], g["lowc"], g["has_c"])
    return s


def boot_rows(R, rng):
    ub = np.unique(R["blk"])
    idx = defaultdict(list)
    for i, b in enumerate(R["blk"]):
        idx[b].append(i)
    pick = rng.choice(ub, len(ub), replace=True)
    return np.concatenate([idx[b] for b in pick])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="Step 22 output folders, one per clean split")
    ap.add_argument("--groups", required=True)
    ap.add_argument("--conditions", help="Step 28 conditions.csv (optional)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    blocks = {r["img_id"]: r.get("sequence", r["img_id"]) for r in csv.DictReader(open(a.groups, encoding="utf-8"))}
    cond = {}
    if a.conditions and Path(a.conditions).exists():
        cond = {r["crop_id"]: r for r in csv.DictReader(open(a.conditions, encoding="utf-8"))}
    runs = [load_run(d, blocks, cond) for d in a.runs]
    names = [Path(d).parent.name or Path(d).name for d in a.runs]
    has_cond = bool(cond)
    point = [stats(R, np.arange(len(R["ok"])), has_cond) for R in runs]
    keys = list(point[0])
    rng = np.random.default_rng(0)
    B = np.full((a.boot, len(runs), len(keys)), np.nan)
    for b in range(a.boot):
        for r, R in enumerate(runs):
            s = stats(R, boot_rows(R, rng), has_cond)
            B[b, r] = [s[k] for k in keys]
        if (b + 1) % 500 == 0:
            print(f"  bootstrap {b + 1}/{a.boot}")
    ci = lambda x: (float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)))
    pooled = {k: {"mean": float(np.nanmean([p[k] for p in point])), "ci": ci(np.nanmean(B[:, :, j], 1)),
                  "per_split": [float(p[k]) for p in point], "per_split_ci": [ci(B[:, r, j]) for r in range(len(runs))]}
              for j, k in enumerate(keys)}

    tests = []
    for nm, R in zip(names, runs):
        b_ = int((R["ok"] & ~R["ok_rep"]).sum()); c_ = int((~R["ok"] & R["ok_rep"]).sum())
        t = R["tti"]
        b2 = int((R["ok_tti"] & ~R["ok"] & t).sum()); c2 = int((~R["ok_tti"] & R["ok"] & t).sum())
        tests.append({"split": nm, "n_test": int(len(R["ok"])), "n_blocks": int(len(np.unique(R["blk"]))),
                      "fides_only_right": b_, "repair_only_right": c_, "p_vs_repair": mcnemar(b_, c_),
                      "n_annotated": int(t.sum()), "fixed_by_correction": b2, "broken_by_correction": c2,
                      "p_correction": mcnemar(b2, c2)})

    pct = lambda v: "-" if v != v else f"{100 * v:.1f}"
    is_rate = lambda k: k != "AURC"
    show = lambda v, k: pct(v) if is_rate(k) else f"{v:.3f}"
    L = ["# Confidence intervals and paired tests", "",
         f"{len(runs)} clean splits ({', '.join(names)}); test crops only; block bootstrap by capture block, {a.boot} replicates. "
         "Rates and differences in percentage points; AURC as a fraction. Pooled = mean over splits with the interval "
         "of that mean (splits share images, so read it together with the per-split intervals).", "",
         "| Statistic | pooled mean | pooled 95% CI | per split (95% CI) | sign over splits |", "| --- | --- | --- | --- | --- |"]
    for k in keys:
        p = pooled[k]
        per = "; ".join(f"{show(v, k)} ({show(c[0], k)} to {show(c[1], k)})" for v, c in zip(p["per_split"], p["per_split_ci"]))
        sg = f"{sum(v > 0 for v in p['per_split'])}+ / {sum(v < 0 for v in p['per_split'])}-"
        L.append(f"| {k} | {show(p['mean'], k)} | {show(p['ci'][0], k)} to {show(p['ci'][1], k)} | {per} | {sg} |")
    L += ["", "## Paired tests per split (exact McNemar)", "",
          "| Split | test crops | blocks | FIDES vs repair only: only FIDES right / only repair right, p | "
          "annotated | correction: fixed / broken, p |", "| --- | --- | --- | --- | --- | --- |"]
    for t in tests:
        L.append(f"| {t['split']} | {t['n_test']} | {t['n_blocks']} | {t['fides_only_right']} / {t['repair_only_right']}, "
                 f"p = {t['p_vs_repair']:.2g} | {t['n_annotated']} | {t['fixed_by_correction']} / {t['broken_by_correction']}, "
                 f"p = {t['p_correction']:.2g} |")
    L += ["", "McNemar treats crops as independent, which overstates certainty for crops of one block; the block-bootstrap "
          "intervals above are the primary measure of uncertainty."]
    (out / "significance_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "significance_summary.json").write_text(json.dumps({"pooled": pooled, "tests": tests, "boot": a.boot}, indent=1),
                                                   encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
