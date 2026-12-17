#!/usr/bin/env python
"""
FIDES - Step 42: citation-sign audit and operator-correction variants (CPU only, numpy; no refitting)
===================================================================================================

sign        Checks every citation against Eq. (7): a cited cue must be present (c >= 0.5), read above its training
            mean (c~_j = (c_j - mu_j) / sigma_j > 0) and have a route weight favouring the answer over the runner-up,
            so the expected count of citations below the training mean is zero. Needs only evidence_per_crop.csv
            (cue values, 2 decimals) and cue_heads.npz (mu_p) of each run; values within 0.005 of mu_j are reported
            as "undecided at 2 decimals". Also reports citations per vessel by tier and vessels with no citation.
            With --ann, the annotation status (P/A/N) of the citations on annotated test vessels.

correction  Needs decision_dump.npz (Step 22 run with --dump-decision). On the annotated test vessels it recomputes
            the simulated operator correction and compares:
              full        every annotated usable cue replaced (P -> 1, A -> 0; N kept)   [the protocol of the paper]
              misread     only cues on the wrong side of 0.5 replaced (P read < 0.5 -> 1; A read >= 0.5 -> 0)
              cited       only the (at most three) cited cues, where annotated
              budget-k    at most k misread cues per vessel (k = 1, 2, 3): cited ones first, then the others in order
                          of their absolute contribution to the margin between the answer and the runner-up
            For each: accuracy after correction, cues replaced per vessel, tier B share after correction, and how
            often the (fixed) residual overrules a corrected evidence route that is right (and the reverse).
            "Route after edit" = evidence route alone on edited vessels.
            Sanity check: 'full' must reproduce the run's own tti routed_after (evidence_summary.json).

Usage (from D:\\FIDES):
  python scripts\\42_citation_correction_audit.py sign --ann D:\\FIDES\\annotations\\test300
  python scripts\\42_citation_correction_audit.py correction --runs D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3_dump ...
Outputs in --out: audit42_<mode>.md and audit42_<mode>.csv
"""
import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_RUNS = [rf"D:\FIDES\outputs\seeds\seed{s}\evidence_v3" for s in range(5)]


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_ann(folders, scripts):
    if not folders:
        return {}
    Z5 = load_mod(Path(scripts) / "05_zeroshot_vlm.py", "zs05")
    ann = {}
    for d in folders:
        ann.update(Z5.read_ann_folder(d)[1])
    return ann


def msd(v):
    v = np.array([x for x in v if x == x], float)
    if not len(v):
        return "-"
    return f"{v.mean():.1f}" if len(v) == 1 else f"{v.mean():.1f} ± {v.std(ddof=1):.1f}"


# ---------------------------------------------------------------------------------------------------- sign
def sign_run(run, ann, tol):
    run = Path(run)
    hz = np.load(run / "cue_heads.npz", allow_pickle=True)
    usable = [str(u) for u in hz["usable"]]
    mu = dict(zip(usable, np.asarray(hz["mu_p"], float)))
    rows = [r for r in csv.DictReader(open(run / "evidence_per_crop.csv", encoding="utf-8")) if r["split"] == "test"]
    st = Counter()
    per_cue = Counter()
    per_cue_all = Counter()
    ncit = {"A": [], "B": []}
    status = {"below": Counter(), "other": Counter()}
    for r in rows:
        cited = r["cited"].split()
        ncit[r["tier"]].append(len(cited))
        any_below = False
        for q in cited:
            c, m = float(r[q]), mu[q]
            per_cue_all[q] += 1
            if abs(c - m) <= tol:
                st["undecided"] += 1
                kind = None
            elif c < m:
                st["below"] += 1
                per_cue[q] += 1
                any_below = True
                kind = "below"
            else:
                st["above"] += 1
                kind = "other"
            if kind and (r["crop_id"], q) in ann:
                status[kind][ann[(r["crop_id"], q)]] += 1
        st["vessels_with_below"] += any_below
    n_cit = st["below"] + st["above"] + st["undecided"]
    res = {"run": str(run), "test_vessels": len(rows), "citations": n_cit,
           "below_mean": st["below"], "below_share_%": 100 * st["below"] / n_cit if n_cit else np.nan,
           "undecided_2dp": st["undecided"],
           "vessels_with_below_%": 100 * st["vessels_with_below"] / len(rows) if rows else np.nan,
           "tierA_vessels": len(ncit["A"]), "tierB_vessels": len(ncit["B"]),
           "tierA_cites_per_vessel": float(np.mean(ncit["A"])) if ncit["A"] else np.nan,
           "tierB_cites_per_vessel": float(np.mean(ncit["B"])) if ncit["B"] else np.nan,
           "tierA_no_citation_%": 100 * np.mean([n == 0 for n in ncit["A"]]) if ncit["A"] else np.nan,
           "tierB_no_citation_%": 100 * np.mean([n == 0 for n in ncit["B"]]) if ncit["B"] else np.nan}
    for k in ("below", "other"):
        n = sum(status[k][v] for v in "PAN")
        res[f"{k}_annotated"] = n
        res[f"{k}_supported_%"] = 100 * status[k]["P"] / n if n else np.nan
        res[f"{k}_absent_%"] = 100 * status[k]["A"] / n if n else np.nan
    cue_tab = {q: (per_cue[q], per_cue_all[q], mu[q]) for q in usable if per_cue_all[q]}
    return res, cue_tab


def do_sign(a):
    ann = read_ann(a.ann, a.scripts)
    out_rows, L = [], ["# Step 42 - citation-sign audit (Eq. 7)", "",
                       "A *below-mean* citation is a cited present cue (c >= 0.5) whose value is below its training mean "
                       "(c~ < 0); it is cited because its weight favours the runner-up, i.e. it supports the answer by being "
                       f"weaker than usual. Values within {a.tol} of the mean cannot be decided at 2 decimals.", ""]
    cues_all = {}
    for run in a.runs:
        if not (Path(run) / "cue_heads.npz").exists():
            print(f"  skip {run}: no cue_heads.npz")
            continue
        res, cue_tab = sign_run(run, ann, a.tol)
        out_rows.append(res)
        for q, (b, n, m) in cue_tab.items():
            t = cues_all.setdefault(q, [0, 0, []])
            t[0] += b
            t[1] += n
            t[2].append(m)
    if not out_rows:
        raise SystemExit("no runs with cue_heads.npz")
    keys = list(out_rows[0])
    L += ["| " + " | ".join(keys) + " |", "|" + " --- |" * len(keys)]
    for r in out_rows:
        L.append("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r.values()) + " |")
    tot_b = sum(r["below_mean"] for r in out_rows)
    tot_c = sum(r["citations"] for r in out_rows)
    L += ["", f"**Pooled over {len(out_rows)} runs:** {tot_b} of {tot_c} citations below the training mean "
              f"({100 * tot_b / tot_c:.1f}%); per run {msd([r['below_share_%'] for r in out_rows])}%; "
              f"undecided at 2 decimals {sum(r['undecided_2dp'] for r in out_rows)}.",
          f"Vessels with at least one below-mean citation: {msd([r['vessels_with_below_%'] for r in out_rows])}% per run.",
          f"Citations per vessel: tier A {msd([r['tierA_cites_per_vessel'] for r in out_rows])}, "
          f"tier B {msd([r['tierB_cites_per_vessel'] for r in out_rows])}; no citation: tier A "
          f"{msd([r['tierA_no_citation_%'] for r in out_rows])}%, tier B {msd([r['tierB_no_citation_%'] for r in out_rows])}%."]
    if ann:
        L.append(f"Annotated test vessels: below-mean citations supported {msd([r['below_supported_%'] for r in out_rows])}% / "
                 f"absent {msd([r['below_absent_%'] for r in out_rows])}% (n = {sum(r['below_annotated'] for r in out_rows)}); "
                 f"other citations supported {msd([r['other_supported_%'] for r in out_rows])}% / "
                 f"absent {msd([r['other_absent_%'] for r in out_rows])}% (n = {sum(r['other_annotated'] for r in out_rows)}).")
    L += ["", "| Cue | below-mean citations | all citations | share | training mean of c (per run) |", "| --- | --- | --- | --- | --- |"]
    for q, (b, n, ms) in sorted(cues_all.items(), key=lambda t: -t[1][0]):
        L.append(f"| {q} | {b} | {n} | {100 * b / n:.1f}% | {min(ms):.2f}-{max(ms):.2f} |")
    write(a, "sign", L, out_rows)


# ---------------------------------------------------------------------------------------------------- correction
def corr_run(run):
    run = Path(run)
    d = np.load(run / "decision_dump.npz", allow_pickle=True)
    usable = [str(u) for u in d["usable"]]
    P, mu, sd = d["P"].astype(float), d["mu_p"].astype(float), d["sd_p"].astype(float)
    Wc, bE, R, y = d["Wc"].astype(float), d["bE"].astype(float), d["R"].astype(float), d["y"]
    hard = bool(d["hard"])
    inp = (lambda Pm: (np.round(Pm) - mu) / sd) if hard else (lambda Pm: (Pm - mu) / sd)
    E = inp(P) @ Wc + bE
    if not np.allclose(E, d["E"], atol=1e-6):
        raise SystemExit(f"{run}: evidence logits do not reproduce from the dump")
    F = E + R
    pred = F.argmax(1)
    k2 = np.argsort(-F, 1)[:, 1]
    ids = [str(c) for c in d["ids"]]
    pos = {c: i for i, c in enumerate(ids)}
    ann = {}
    for c, q, v in zip(d["ann_crop"], d["ann_cue"], d["ann_val"]):
        if str(q) in usable and str(v) in ("P", "A") and str(c) in pos:
            ann.setdefault(pos[str(c)], {})[usable.index(str(q))] = 1.0 if str(v) == "P" else 0.0
    rows = np.asarray(d["ti_te"], int)
    cites = [str(s).split() for s in d["cites"]]
    Z = inp(P)
    contrib = np.abs(Z * (Wc[:, pred].T - Wc[:, k2].T))                 # |c~_j (W_E[k*, j] - W_E[k2, j])|

    def edits(i, variant, k=None):
        a_ = ann.get(i, {})
        mis = [j for j, v in a_.items() if (v == 1.0) != (P[i, j] >= 0.5)]
        if variant == "full":
            return dict(a_)
        if variant == "misread":
            return {j: a_[j] for j in mis}
        if variant == "cited":
            return {usable.index(q): a_[usable.index(q)] for q in cites[i] if usable.index(q) in a_}
        if variant == "budget":
            cj = [usable.index(q) for q in cites[i]]
            order = [j for j in cj if j in mis] + sorted([j for j in mis if j not in cj], key=lambda j: -contrib[i, j])
            return {j: a_[j] for j in order[:k]}
        raise ValueError(variant)

    before_ok = (pred[rows] == y[rows])
    res = {"run": str(run), "annotated_test_vessels": len(rows), "before_%": 100 * before_ok.mean()}
    nmis = np.array([sum((v == 1.0) != (P[i, j] >= 0.5) for j, v in ann.get(i, {}).items()) for i in rows])
    res["vessels_with_misread_%"] = 100 * float((nmis > 0).mean())
    res["misread_per_vessel"] = float(nmis.mean())
    variants = [("full", None), ("misread", None), ("cited", None), ("budget", 1), ("budget", 2), ("budget", 3)]
    for v, k in variants:
        name = v if k is None else f"budget{k}"
        Fi, Ei, ned = np.zeros((len(rows), F.shape[1])), np.zeros((len(rows), F.shape[1])), np.zeros(len(rows))
        for r_, i in enumerate(rows):
            e = edits(i, v, k)
            Pm = P[i].copy()
            for j, val in e.items():
                Pm[j] = val
            Ei[r_] = inp(Pm[None, :])[0] @ Wc + bE
            Fi[r_] = Ei[r_] + R[i]
            ned[r_] = len(e)
        ok = Fi.argmax(1) == y[rows]
        eok = Ei.argmax(1) == y[rows]
        tierB = Ei.argmax(1) != Fi.argmax(1)
        route_after = np.where(ned > 0, Ei.argmax(1), Fi.argmax(1)) == y[rows]
        res[f"{name}_after_%"] = 100 * ok.mean()
        res[f"{name}_cues_edited"] = float(ned.mean())
        res[f"{name}_tierB_after_%"] = 100 * tierB.mean()
        res[f"{name}_residual_overrules_right_route_%"] = 100 * float((eok & ~ok).mean())
        res[f"{name}_residual_rescues_wrong_route_%"] = 100 * float((~eok & ok).mean())
        res[f"{name}_route_after_edit_%"] = 100 * route_after.mean()
        if name == "full":
            m0 = nmis == 0                                           # vessels where every cue already sat on the right side
            res["full_no_misread_vessels"] = int(m0.sum())
            res["full_no_misread_before_%"] = 100 * float(before_ok[m0].mean()) if m0.any() else np.nan
            res["full_no_misread_after_%"] = 100 * float(ok[m0].mean()) if m0.any() else np.nan
    sj = run / "evidence_summary.json"
    if sj.exists():
        t = json.loads(sj.read_text(encoding="utf-8")).get("tti", {})
        if "routed_after" in t:
            res["reported_after_%"] = 100 * t["routed_after"]
            if abs(res["reported_after_%"] - res["full_after_%"]) > 1e-6:
                print(f"  WARNING {run}: 'full' ({res['full_after_%']:.2f}) differs from evidence_summary.json "
                      f"({res['reported_after_%']:.2f})")
    return res


def do_correction(a):
    out_rows = []
    for run in a.runs:
        if not (Path(run) / "decision_dump.npz").exists():
            print(f"  skip {run}: no decision_dump.npz (rerun Step 22 with --dump-decision)")
            continue
        out_rows.append(corr_run(run))
    if not out_rows:
        raise SystemExit("no runs with decision_dump.npz")
    L = ["# Step 42 - operator-correction variants (annotated test vessels; residual held fixed as in Eq. 6)", "",
         "full = protocol of the paper; misread = only cues on the wrong side of 0.5; cited = only cited cues; "
         "budget-k = at most k misread cues (cited first, then by margin contribution). "
         "'route after edit' = evidence route alone on edited vessels (sensitivity only). Mean ± SD over runs.", "",
         f"Vessels with at least one misread cue: {msd([r['vessels_with_misread_%'] for r in out_rows])}%; "
         f"misread cues per vessel {msd([r['misread_per_vessel'] for r in out_rows])}.", "",
         "| Variant | accuracy after | cues edited / vessel | tier B after | residual overrules a right route | "
         "residual rescues a wrong route | route after edit |", "| --- | --- | --- | --- | --- | --- | --- |",
         f"| before correction | {msd([r['before_%'] for r in out_rows])} | 0 | | | | |"]
    for name in ("full", "misread", "cited", "budget1", "budget2", "budget3"):
        g = lambda k: msd([r[f"{name}_{k}"] for r in out_rows])
        L.append(f"| {name} | {g('after_%')} | {msd([r[f'{name}_cues_edited'] for r in out_rows])} | {g('tierB_after_%')} | "
                 f"{g('residual_overrules_right_route_%')} | {g('residual_rescues_wrong_route_%')} | {g('route_after_edit_%')} |")
    L += ["", f"Vessels with no misread cue (full correction only snaps cues to 0/1): "
              f"{sum(r['full_no_misread_vessels'] for r in out_rows)} vessel-runs; accuracy "
              f"{msd([r['full_no_misread_before_%'] for r in out_rows])} -> {msd([r['full_no_misread_after_%'] for r in out_rows])}."]
    if all("reported_after_%" in r for r in out_rows):
        ok = all(abs(r["reported_after_%"] - r["full_after_%"]) < 1e-6 for r in out_rows)
        L.append(f"Sanity check against evidence_summary.json: {'reproduced on every run' if ok else 'MISMATCH - see console'}.")
    write(a, "correction", L, out_rows)


def write(a, mode, L, rows):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"audit42_{mode}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(out / f"audit42_{mode}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(L))
    print(f"\nwrote {out / f'audit42_{mode}.md'} and .csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("sign", "correction"))
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="Step-22 output folders (one per split)")
    ap.add_argument("--ann", nargs="*", default=[], help="sign: test annotation folder(s), e.g. D:\\FIDES\\annotations\\test300")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--tol", type=float, default=0.005, help="sign: values this close to the mean are undecided (2-decimal CSV)")
    ap.add_argument("--out", default=r"D:\FIDES\outputs\audit42")
    a = ap.parse_args()
    do_sign(a) if a.mode == "sign" else do_correction(a)
