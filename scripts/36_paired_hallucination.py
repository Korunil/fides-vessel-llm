#!/usr/bin/env python
"""FIDES - Step 36: hallucinated citations of free-text answers and of FIDES on the SAME annotated test crops
(CPU, seconds).

The test300 annotation batch was drawn from the crops scored by the zero-shot free-text run of Step 05 (seed 0),
so both the free-text answers and FIDES (seed-0 run of Step 22) have citations on exactly these crops.
A citation is supported (annotated P), hallucinated (A) or undecidable (N), as in Steps 14 and 22 (option
--h2-judgeable: free-text H2 counts as supported when freeboard is judgeable, as in Step 06).

Reports, on the common crops: citation-level rates for both; per-crop paired comparison of the hallucinated share
(exact sign test) and of 'at least one hallucinated citation' (exact McNemar); block-bootstrap 95% percentile CIs
(resampling capture blocks). The same is repeated without H2.

Usage (from D:\\FIDES):
  python scripts\\36_paired_hallucination.py --out D:\\FIDES\\outputs\\paired_hallucination ^
      --zs D:\\FIDES\\outputs\\expert_prompt\\cue_none_Qwen3-VL-2B-Instruct.jsonl ^
      --per-crop D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3\\evidence_per_crop.csv ^
      --ann D:\\FIDES\\annotations\\test300 --groups D:\\FIDES\\data\\splits_F_t60\\groups.csv
"""
import argparse
import csv
import importlib.util
import json
from math import comb
from pathlib import Path

import numpy as np


def load05(scripts):
    spec = importlib.util.spec_from_file_location("zs05", Path(scripts) / "05_zeroshot_vlm.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def binom_two_sided(k, n):
    if n == 0:
        return float("nan")
    p = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--zs", required=True, help="free-text answers with cited features (Step 14 'none' or Step 05 cue JSONL)")
    ap.add_argument("--per-crop", required=True, help="Step-22 evidence_per_crop.csv of the same split (seed 0)")
    ap.add_argument("--ann", required=True, help="test300 annotation folder (key.csv + cues_filled.csv)")
    ap.add_argument("--groups", required=True)
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--h2-judgeable", action="store_true",
                    help="count a free-text H2 citation as supported whenever freeboard is judgeable (Step 06 rule); "
                         "default: as annotated, as in Step 14")
    a = ap.parse_args()
    Z = load05(a.scripts)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    items, ann = Z.read_ann_folder(a.ann)
    cues16 = list(Z.VERIFY_Q)
    annotated = {it["crop_id"] for it in items if any(ann.get((it["crop_id"], c)) in ("P", "A") for c in cues16)}
    zs = {}
    for l in open(a.zs, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            r.update(Z.parse("cue", r.get("raw", "")))
            zs[r["crop_id"]] = [c for c in Z.cue_ids(r.get("cues", [])) if c in cues16]
    fd = {r["crop_id"]: (r["cited"].split() if r["cited"] else [])
          for r in csv.DictReader(open(a.per_crop, encoding="utf-8")) if r["split"] == "test"}
    block = {r["img_id"]: r["sequence"] for r in csv.DictReader(open(a.groups, encoding="utf-8"))}
    common = sorted(c for c in annotated if c in zs and c in fd)

    def score(cid, cites, freetext, drop_h2):
        res = []
        for c in cites:
            if drop_h2 and c == "H2":
                continue
            v = ann.get((cid, c))
            if v is None:                                    # cue not annotated on this crop: not counted
                continue
            if freetext and c == "H2" and a.h2_judgeable:
                v = "P" if v in ("P", "A") else "N"
            res.append(v)
        return res

    L = ["# Hallucinated citations on the same annotated test crops (seed 0)", "",
         f"Annotated test crops: {len(annotated)}; with a free-text answer and a FIDES answer: **{len(common)}**.",
         "Hallucinated = cited cue annotated absent (A); shares are of all citations of annotated cues (P, A, N).", ""]
    res_json = {"n_common_crops": len(common)}
    rng = np.random.default_rng(0)
    for drop_h2 in (False, True):
        Sz = {c: score(c, zs[c], True, drop_h2) for c in common}
        Sf = {c: score(c, fd[c], False, drop_h2) for c in common}
        def rate(S, crops):
            n = sum(len(S[c]) for c in crops)
            return (sum(v == "A" for c in crops for v in S[c]) / n if n else float("nan")), n
        rz, nz = rate(Sz, common)
        rf, nf = rate(Sf, common)
        both = [c for c in common if Sz[c] and Sf[c]]
        hz = np.array([np.mean([v == "A" for v in Sz[c]]) for c in both])
        hf = np.array([np.mean([v == "A" for v in Sf[c]]) for c in both])
        d = hz - hf
        pos, neg = int((d > 0).sum()), int((d < 0).sum())
        az = np.array([any(v == "A" for v in Sz[c]) for c in both])
        af = np.array([any(v == "A" for v in Sf[c]) for c in both])
        b01, b10 = int((az & ~af).sum()), int((~az & af).sum())
        # block bootstrap over capture blocks of the common crops
        blk = np.array([block.get(c.rsplit("_", 1)[0], c) for c in common])
        ub = np.unique(blk)
        idx = {b: np.where(blk == b)[0] for b in ub}
        diffs, dpair = [], []
        bothset = set(both)
        for _ in range(a.boot):
            pick = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
            cr = [common[i] for i in pick]
            z_, _ = rate(Sz, cr)
            f_, _ = rate(Sf, cr)
            diffs.append(z_ - f_)
            dd = [np.mean([v == "A" for v in Sz[c]]) - np.mean([v == "A" for v in Sf[c]]) for c in cr if c in bothset]
            dpair.append(np.mean(dd) if dd else np.nan)
        ci = lambda x: (float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)))
        tag = "without H2" if drop_h2 else "all cues"
        c1, c2 = ci(diffs), ci(dpair)
        L += [f"## {tag}", "",
              "| | Free text (zero-shot) | FIDES |", "| --- | --- | --- |",
              f"| Citations of annotated cues | {nz} | {nf} |",
              f"| Hallucinated (A) | {rz:.1%} | {rf:.1%} |",
              "", f"- Difference in citation-level rate: {100 * (rz - rf):.1f} points (block-bootstrap 95% CI "
                  f"{100 * c1[0]:.1f} to {100 * c1[1]:.1f}).",
              f"- Paired per crop ({len(both)} crops where both cite at least one annotated cue): mean hallucinated share "
              f"{hz.mean():.1%} (free text) vs {hf.mean():.1%} (FIDES); difference {100 * d.mean():.1f} points "
              f"(CI {100 * c2[0]:.1f} to {100 * c2[1]:.1f}); free text higher on {pos} crops, FIDES higher on {neg}, "
              f"exact sign test p = {binom_two_sided(min(pos, neg), pos + neg):.2g}.",
              f"- At least one hallucinated citation: free text {az.mean():.1%}, FIDES {af.mean():.1%}; "
              f"only free text {b01}, only FIDES {b10}, exact McNemar p = {binom_two_sided(min(b01, b10), b01 + b10):.2g}.", ""]
        res_json[tag] = {"citations": [nz, nf], "hallucinated": [rz, rf], "diff_ci": c1, "paired_n": len(both),
                         "paired_mean": [float(hz.mean()), float(hf.mean())], "paired_ci": c2, "sign": [pos, neg],
                         "sign_p": binom_two_sided(min(pos, neg), pos + neg), "mcnemar": [b01, b10],
                         "mcnemar_p": binom_two_sided(min(b01, b10), b01 + b10)}
    (out / "paired_hallucination_report.md").write_text("\n".join(L), encoding="utf-8")
    json.dump(res_json, open(out / "paired_hallucination.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
