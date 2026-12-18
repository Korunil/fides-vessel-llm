#!/usr/bin/env python
"""
FIDES - Step 46: which vessels an operator reviews, and wrong operator edits (CPU, numpy; no refitting)
=========================================================================================================
Uses the decision records of Step 22 (--dump-decision) and recomputes Eq. (6) on the annotated test vessels with the
residual held fixed, as Step 42 does. Instead of reviewing every annotated vessel, the operator reviews only:

  all          every annotated test vessel                                   (the protocol of the paper)
  tierB        tier B answers only (the evidence route was overruled)
  lowconf      answers below the confidence threshold that answers 80% of all test vessels of the split
  tierB+low    either of the two
Each policy with two kinds of edit: 'full' (every decidable cue set to its annotation, P -> 1, A -> 0, N kept) and
'misread' (only cues read on the wrong side of 0.5 are changed).

Wrong edits: under 'full' edits on all reviewed vessels, each decidable cue is set to the OPPOSITE of its annotation
with probability p (p = 0.05, 0.10, 0.15, 0.20; 200 random draws per p, fixed seed), as an operator who misjudges a
share of the cues.

Citations: share of cited cues annotated present / absent / not visible on the annotated test vessels, also with
absent counted among decidable citations only, A / (P + A).

--ann replaces the annotations stored in the decision record by hand annotations (needed for the annotation-free
variant, whose record holds teacher answers); only test vessels of the split are used.

Usage (from D:\\FIDES):
  python scripts\\46_selective_correction.py --out D:\\FIDES\\outputs\\selective ^
      --set "FIDES=D:\\FIDES\\outputs\\seeds\\seed{seed}\\evidence_v3" ^
      --set "SigLIP cues=D:\\FIDES\\outputs\\seeds\\seed{seed}\\siglip_cbm"
  (add --ann D:\\FIDES\\annotations\\pilot ... test300 to score a variant against hand annotations)
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

POLICIES = ("all", "tierB", "lowconf", "tierB+low")
NOISE = (0.05, 0.10, 0.15, 0.20)


def read05(scripts):
    spec = importlib.util.spec_from_file_location("zs05", Path(scripts) / "05_zeroshot_vlm.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def softmax(F):
    e = np.exp(F - F.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def one_run(run, hand, draws, seed):
    run = Path(run)
    d = np.load(run / "decision_dump.npz", allow_pickle=True)
    usable = [str(u) for u in d["usable"]]
    P, mu, sd = d["P"].astype(float), d["mu_p"].astype(float), d["sd_p"].astype(float)
    Wc, bE, R, y = d["Wc"].astype(float), d["bE"].astype(float), d["R"].astype(float), d["y"]
    hard = bool(d["hard"])
    inp = (lambda Pm: (np.round(Pm) - mu) / sd) if hard else (lambda Pm: (Pm - mu) / sd)
    E = inp(P) @ Wc + bE
    if not np.allclose(E, d["E"], atol=1e-6):
        raise SystemExit(f"{run}: evidence logits do not reproduce from the record")
    F = E + R
    pred, conf = F.argmax(1), softmax(F).max(1)
    tierB = E.argmax(1) != pred
    ids = [str(c) for c in d["ids"]]
    pos = {c: i for i, c in enumerate(ids)}
    test = {r["crop_id"] for r in csv.DictReader(open(run / "evidence_per_crop.csv", encoding="utf-8"))
            if r["split"] == "test"}
    te = np.array([c in test for c in ids])
    tau = np.quantile(conf[te], 0.20)                                   # answers 80% of the split's test vessels
    status = {}                                                          # (row, cue index) -> P / A / N
    if hand is None:
        src = zip(d["ann_crop"], d["ann_cue"], d["ann_val"])
    else:
        src = ((c, q, v) for (c, q), v in hand.items())
    for c, q, v in src:
        c, q, v = str(c), str(q), str(v)
        if c in pos and te[pos[c]] and q in usable and v in ("P", "A", "N"):
            status[(pos[c], usable.index(q))] = v
    if hand is None:
        rows = np.asarray(d["ti_te"], int)                              # the annotated test vessels of Step 22
    else:
        rows = np.array(sorted({i for i, _ in status if any(status.get((i, j)) in ("P", "A") for j in range(len(usable)))}))
    dec = {i: {j: (1.0 if status[(i, j)] == "P" else 0.0) for j in range(len(usable))
               if status.get((i, j)) in ("P", "A")} for i in rows}

    def after(i, edits):
        Pm = P[i].copy()
        for j, v in edits.items():
            Pm[j] = v
        return (inp(Pm[None, :])[0] @ Wc + bE + R[i]).argmax()

    res = {"run": str(run), "vessels": int(len(rows)), "before_%": 100 * float((pred[rows] == y[rows]).mean()),
           "tierB_%": 100 * float(tierB[rows].mean()), "lowconf_%": 100 * float((conf[rows] < tau).mean())}
    sel = {"all": np.ones(len(rows), bool), "tierB": tierB[rows], "lowconf": conf[rows] < tau}
    sel["tierB+low"] = sel["tierB"] | sel["lowconf"]
    for pol in POLICIES:
        for kind in ("full", "misread"):
            ok, ned = [], []
            for r_, i in enumerate(rows):
                if not sel[pol][r_]:
                    ok.append(pred[i] == y[i])
                    ned.append(0)
                    continue
                e = dec[i] if kind == "full" else {j: v for j, v in dec[i].items() if (v == 1.0) != (P[i, j] >= 0.5)}
                ok.append(after(i, e) == y[i])
                ned.append(len(e))
            ok = np.array(ok)
            res[f"{pol}_{kind}_reviewed_%"] = 100 * float(sel[pol].mean())
            res[f"{pol}_{kind}_after_%"] = 100 * float(ok.mean())
            res[f"{pol}_{kind}_fixed"] = int((ok & (pred[rows] != y[rows])).sum())
            res[f"{pol}_{kind}_broken"] = int((~ok & (pred[rows] == y[rows])).sum())
            res[f"{pol}_{kind}_edits_per_reviewed"] = float(np.sum(ned) / max(1, sel[pol].sum()))
    sj = run / "evidence_summary.json"
    if hand is None and sj.exists():
        t = json.loads(sj.read_text(encoding="utf-8")).get("tti", {})
        if "routed_after" in t and abs(100 * t["routed_after"] - res["all_full_after_%"]) > 1e-6:
            print(f"  WARNING {run}: 'all/full' ({res['all_full_after_%']:.2f}) differs from evidence_summary.json "
                  f"({100 * t['routed_after']:.2f})")
    rng = np.random.default_rng(seed)
    for p in NOISE:
        accs = []
        for _ in range(draws):
            ok = 0
            for i in rows:
                e = {j: (1.0 - v if rng.random() < p else v) for j, v in dec[i].items()}
                ok += after(i, e) == y[i]
            accs.append(100 * ok / len(rows))
        res[f"noise{p:.2f}_after_%"] = float(np.mean(accs))
        res[f"noise{p:.2f}_p05_%"] = float(np.percentile(accs, 5))
    cnt = {"P": 0, "A": 0, "N": 0}
    for i in rows:
        for q in str(d["cites"][i]).split():
            v = status.get((i, usable.index(q))) if q in usable else None
            if v:
                cnt[v] += 1
    n = sum(cnt.values())
    res.update({"cit_P": cnt["P"], "cit_A": cnt["A"], "cit_N": cnt["N"],
                "absent_all_%": 100 * cnt["A"] / n if n else np.nan,
                "absent_decidable_%": 100 * cnt["A"] / (cnt["P"] + cnt["A"]) if cnt["P"] + cnt["A"] else np.nan,
                "not_visible_%": 100 * cnt["N"] / n if n else np.nan})
    return res


def msd(v):
    v = np.array(v, float)
    return f"{v.mean():.1f} ± {v.std(ddof=1):.1f}" if len(v) > 1 else f"{v.mean():.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", required=True, help='"Label=path with {seed}"')
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2", "3", "4"])
    ap.add_argument("--ann", nargs="*", default=None, help="hand annotation folders (replace the stored annotations)")
    ap.add_argument("--ann-for", nargs="*", default=None, help="labels that use --ann (default: all)")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--draws", type=int, default=200)
    a = ap.parse_args()
    hand = None
    if a.ann:
        Z = read05(a.scripts)
        hand = {}
        for f in a.ann:
            hand.update(Z.read_ann_folder(f)[1])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = ["# Step 46 - selective review, wrong edits and citation shares (annotated test vessels; residual held fixed)", "",
         "Pooled over the runs of each variant (vessel-runs), with mean ± SD over runs in brackets where useful.", ""]
    allrows = []
    for s in a.set:
        label, pat = s.split("=", 1)
        use_hand = hand if (hand is not None and (a.ann_for is None or label in a.ann_for)) else None
        rs = []
        for k in a.seeds:
            run = Path(pat.replace("{seed}", k))
            if not (run / "decision_dump.npz").exists():
                print(f"  skip {run}: no decision_dump.npz")
                continue
            r = one_run(run, use_hand, a.draws, int(k) if k.isdigit() else 0)
            r["label"] = label
            rs.append(r)
            print(f"  {label} {run.name}: {r['vessels']} vessels, before {r['before_%']:.1f}%, "
                  f"all/full {r['all_full_after_%']:.1f}%")
        if not rs:
            continue
        allrows += rs
        n = np.array([r["vessels"] for r in rs], float)
        pool = lambda key: float(np.sum([r[key] * r["vessels"] for r in rs]) / n.sum())
        L += [f"## {label} ({len(rs)} runs, {int(n.sum())} annotated test vessel-runs"
              f"{'; scored against hand annotations' if use_hand is not None else ''})", "",
              f"Before correction: {pool('before_%'):.1f}% ({msd([r['before_%'] for r in rs])}). "
              f"Tier B answers: {pool('tierB_%'):.1f}% of these vessels; below the 80%-coverage threshold: "
              f"{pool('lowconf_%'):.1f}%.", "",
              "| Vessels reviewed | edit | share reviewed | accuracy after | gain (points) | errors fixed / correct "
              "answers broken | cues edited per reviewed vessel | gain per 100 reviewed vessels |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        b = pool("before_%")
        for pol in POLICIES:
            for kind in ("full", "misread"):
                sh = pool(f"{pol}_{kind}_reviewed_%")
                aft = pool(f"{pol}_{kind}_after_%")
                fx = sum(r[f"{pol}_{kind}_fixed"] for r in rs)
                br = sum(r[f"{pol}_{kind}_broken"] for r in rs)
                ed = np.sum([r[f"{pol}_{kind}_edits_per_reviewed"] * r[f"{pol}_{kind}_reviewed_%"] * r["vessels"]
                             for r in rs]) / max(1e-9, np.sum([r[f"{pol}_{kind}_reviewed_%"] * r["vessels"] for r in rs]))
                L.append(f"| {pol} | {kind} | {sh:.1f}% | {aft:.1f}% | {aft - b:+.1f} | {fx} / {br} | {ed:.1f} | "
                         f"{100 * (aft - b) / sh if sh else float('nan'):.1f} |")
        L += ["", "Wrong edits (all vessels reviewed, full edits; each decidable cue set to the opposite of its "
                  f"annotation with probability p; mean of {a.draws} draws, 5th percentile in brackets):", "",
              "| p | accuracy after | gain (points) |", "| --- | --- | --- |",
              f"| 0 | {pool('all_full_after_%'):.1f}% | {pool('all_full_after_%') - b:+.1f} |"]
        for p in NOISE:
            L.append(f"| {p:.2f} | {pool(f'noise{p:.2f}_after_%'):.1f}% ({pool(f'noise{p:.2f}_p05_%'):.1f}%) | "
                     f"{pool(f'noise{p:.2f}_after_%') - b:+.1f} |")
        cP, cA, cN = (sum(r[f"cit_{x}"] for r in rs) for x in "PAN")
        tot = cP + cA + cN
        L += ["", f"Citations on these vessels: {tot}; supported {100 * cP / tot:.1f}%, absent {100 * cA / tot:.1f}%, "
                  f"not visible {100 * cN / tot:.1f}%; absent among decidable citations, A / (P + A): "
                  f"{100 * cA / (cP + cA):.1f}%.", ""]
    (out / "selective_correction.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(out / "selective_correction.csv", "w", newline="", encoding="utf-8") as fh:
        keys = list(dict.fromkeys(k for r in allrows for k in r))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(allrows)
    print("\n".join(L))
    print(f"\nwrote {out / 'selective_correction.md'} and .csv")


if __name__ == "__main__":
    main()
