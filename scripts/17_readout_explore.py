#!/usr/bin/env python
"""
FIDES - Step 17: exploring the readout repair (CPU only; needs Step 16 extract + Step 11 features)
=================================================================================================
  A  learning curve   how many labelled images per class does the repair need? (5 draws per size)
  B  rank             repair limited to r directions (r = 1, 2, 3, 5, full); what do the top directions track?
                      (correlation of each direction with the model's own label-free cue answers)
  C  interpretable    repair built from the model's verified yes/no cue answers instead of hidden states:
                      answer = model's own class scores + sum of named cue contributions. Cited cues (present,
                      positive contribution) are checked against test300, as in Step 10.
  D  export           repair weights for the in-generation check (Step 18)
Fitting on TRAIN, every choice on VAL (A, B, D) or 5-fold block CV on training crops (C), scores on TEST.

Usage (from D:\\FIDES):
  python scripts\\17_readout_explore.py --out D:\\FIDES\\outputs\\readout_qwen3vl2b\\explore ^
      --readout D:\\FIDES\\outputs\\readout_qwen3vl2b --layers D:\\FIDES\\outputs\\layers_qwen3vl2b ^
      --verify D:\\FIDES\\outputs\\zeroshot\\verify_Qwen3-VL-2B-Instruct.jsonl ^
      --train-ann D:\\FIDES\\annotations\\pilot D:\\FIDES\\annotations\\pilot2 D:\\FIDES\\annotations\\train360 D:\\FIDES\\annotations\\val360
"""
import argparse
import csv
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--readout", required=True, help="Step-16 output folder")
    ap.add_argument("--layers", required=True, help="Step-11 output folder")
    ap.add_argument("--verify", required=True)
    ap.add_argument("--train-ann", nargs="+", required=True)
    ap.add_argument("--test-ann", nargs="*", default=[r"D:\FIDES\annotations\test300"])
    ap.add_argument("--key", help="hidden feature for the repair (default: best on val among last_* and img_*)")
    ap.add_argument("--sizes", nargs="*", type=int, default=[5, 10, 25, 50, 100, 200])
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--cite-min-auroc", type=float, default=0.75)
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--groups", help="default <split>/../../groups.csv")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Z = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    R = load(Path(a.scripts) / "16_readout.py", "ro16")
    T = load(Path(a.scripts) / "10_cue_bottleneck.py", "cbm10")
    CL, K = Z.CLASSES, len(Z.CLASSES)

    # ---- Step-16 class scores ----
    meta = json.loads((Path(a.readout) / "meta.json").read_text(encoding="utf-8"))
    owner = np.array(meta["owner"])
    parts = [np.load(f) for f in sorted((Path(a.readout) / "chunks").glob("chunk_*.npz"))]
    ids = np.concatenate([p["crop_id"] for p in parts])
    LP = np.concatenate([p["cand_lp"] for p in parts]).astype(np.float64)
    OFF = np.stack([np.logaddexp.reduce(LP[:, owner == k], axis=1) for k in range(K)], 1)
    crops = {r["crop_id"]: r for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8"))}
    split = {}
    for s in ("train", "val", "test"):
        for i in Path(a.split, f"{s}.txt").read_text().split():
            split[i] = s
    sp = np.array([split.get(crops[c]["img_id"], "") for c in ids])
    y = np.array([CL.index(crops[c]["cls"]) for c in ids])
    tr, va, te = sp == "train", sp == "val", sp == "test"
    sample = {r["crop_id"] for r in Z.load_items(a)}
    s600 = np.array([c in sample for c in ids]) & te
    gpath = Path(a.groups) if a.groups else Path(a.split).parents[1] / "groups.csv"
    blk = {r["img_id"]: r["sequence"] for r in csv.DictReader(open(gpath, encoding="utf-8"))} if gpath.exists() else {}

    def weights(mask):
        cnt = np.maximum(np.bincount(y[mask], minlength=K), 1).astype(float)
        w = (cnt.sum() / (K * cnt))[y]
        return w / w[mask].sum()

    # ---- hidden features ----
    lay = [np.load(f) for f in sorted(Path(a.layers, "chunks").glob("chunk_*.npz"))]
    pos = {c: i for i, c in enumerate(np.concatenate([p["crop_id"] for p in lay]))}
    order = np.array([pos[c] for c in ids])
    stats = {}

    def feat(k):
        X = np.concatenate([p[k] for p in lay]).astype(np.float64)[order]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        X = (X - mu) / sd
        nrm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
        stats[k] = (mu, sd)
        return X / nrm

    def fit_val(F, mask, l2s=(1e-4, 1e-3, 1e-2)):
        best = None
        for l2 in l2s:
            f = R.fit_linear(F[mask], OFF[mask], y[mask], K, l2, weights(mask)[mask])
            acc = (f(F[va], OFF[va]).argmax(1) == y[va]).mean()
            if best is None or acc > best[0]:
                best = (acc, l2, f)
        return best

    keys = [a.key] if a.key else [k for k in lay[0].files if k != "crop_id"]
    best = None
    for k in keys:
        X = feat(k)
        acc, l2, f = fit_val(X, tr)
        if best is None or acc > best[0]:
            best = (acc, k, l2, f, X)
    _, key, l2, f5, X = best
    print(f"repair feature {key} (val {best[0]:.1%}), l2 {l2}")
    acc = lambda pred, m: (pred[m] == y[m]).mean()
    L = ["# Exploring the readout repair", "", f"Repair feature **{key}** (chosen on val), l2 {l2}. "
         f"Full-train repair: test {acc(f5(X, OFF).argmax(1), te):.1%}, 600-crop {acc(f5(X, OFF).argmax(1), s600):.1%}.", ""]

    # ---- A: learning curve ----
    rng = np.random.default_rng(0)
    idx_tr = {k: np.where(tr & (y == k))[0] for k in range(K)}
    L += ["## A. Learning curve: labelled training images per class (mean ± SD over draws; test accuracy)", "",
          "| Images per class | bias + scale (12 params) | readout repair | linear probe only |", "| --- | --- | --- | --- |"]
    E0 = np.zeros((len(ids), 0))
    curve = []
    for n in a.sizes + [0]:
        res = {"bs": [], "rep": [], "probe": []}
        for d in range(a.draws if n else 1):
            if n:
                sel = np.concatenate([rng.choice(idx_tr[k], min(n, len(idx_tr[k])), replace=False) for k in range(K)])
            else:
                sel = np.where(tr)[0]
            m = np.zeros(len(ids), bool)
            m[sel] = True
            fb = R.fit_linear(E0[m], OFF[m], y[m], K, 0.0, weights(m)[m], scale=True)
            res["bs"].append(acc(fb(E0, OFF).argmax(1), te))
            res["rep"].append(acc(fit_val(X, m)[2](X, OFF).argmax(1), te))
            fp = R.fit_linear(X[m], np.zeros_like(OFF[m]), y[m], K, l2, weights(m)[m])
            res["probe"].append(acc(fp(X, np.zeros_like(OFF)).argmax(1), te))
        lab = "all" if not n else str(n)
        ms = lambda v: f"{np.mean(v):.1%} ± {np.std(v):.1%}" if len(v) > 1 else f"{v[0]:.1%}"
        L.append(f"| {lab} | {ms(res['bs'])} | {ms(res['rep'])} | {ms(res['probe'])} |")
        curve.append((lab, np.mean(res["bs"]), np.mean(res["rep"]), np.mean(res["probe"])))
        print(f"  n={lab}: repair {np.mean(res['rep']):.1%}")

    # ---- cue answers (for B interpretation and C) ----
    P = defaultdict(dict)
    for l in open(a.verify, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            P[r["crop_id"]][r["cue"]] = float(r["p_yes"])
    ALL = list(Z.VERIFY_Q)
    has = np.array([all(q in P.get(c, {}) for q in ALL) for c in ids])
    logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    C = np.array([[logit(P[c][q]) if has[i] else 0.0 for q in ALL] for i, c in enumerate(ids)])

    # ---- B: rank-limited repair ----
    W = f5.W
    U, Sv, Vt = np.linalg.svd(W, full_matrices=False)
    L += ["", "## B. Repair limited to r directions (directions = top singular vectors of the full repair)", "",
          "| Directions r | Test accuracy | 600-crop |", "| --- | --- | --- |"]
    for r in (1, 2, 3, 5):
        Fr = X @ U[:, :r]
        _, _, fr = fit_val(Fr, tr, (0.0, 1e-3))
        L.append(f"| {r} | {acc(fr(Fr, OFF).argmax(1), te):.1%} | {acc(fr(Fr, OFF).argmax(1), s600):.1%} |")
    L.append(f"| full ({W.shape[0]}) | {acc(f5(X, OFF).argmax(1), te):.1%} | {acc(f5(X, OFF).argmax(1), s600):.1%} |")
    L += ["", "What the top directions track (Pearson r with the model's own label-free cue logits, crops with cue answers; "
              "and which classes the direction pushes up / down):", ""]
    for j in range(3):
        proj = X[has] @ U[:, j]
        cors = [(q, float(np.corrcoef(proj, C[has, i])[0, 1])) for i, q in enumerate(ALL)]
        cors.sort(key=lambda t: -abs(t[1]))
        push = Vt[j] * Sv[j]
        L.append(f"- direction {j + 1}: " + ", ".join(f"{q} {c:+.2f}" for q, c in cors[:5]) +
                 f"; raises {CL[int(push.argmax())]}, lowers {CL[int(push.argmin())]}")

    # ---- C: interpretable repair from verified cue answers ----
    ann = {}
    for d in a.train_ann:
        if Path(d).exists():
            ann.update(Z.read_ann_folder(d)[1])
    is_test = lambda c: c in crops and split.get(crops[c]["img_id"]) == "test"
    ann = {k_: v for k_, v in ann.items() if not is_test(k_[0])}
    calib, auc, usable = {}, {}, []
    for q in ALL:
        pos_ = [logit(P[c][q]) for (c, qq), v in ann.items() if qq == q and v == "P" and q in P.get(c, {})]
        neg_ = [logit(P[c][q]) for (c, qq), v in ann.items() if qq == q and v == "A" and q in P.get(c, {})]
        auc[q] = Z.auroc(pos_, neg_) if pos_ and neg_ else float("nan")
        if len(pos_) >= 5 and len(neg_) >= 5:
            usable.append(q)
            calib[q] = T.platt(np.array(pos_ + neg_), np.array([1] * len(pos_) + [0] * len(neg_)), False)
    qi = [ALL.index(q) for q in usable]
    trc, tec = tr & has, s600 & has
    Cu = C[:, qi]
    mu_c, sd_c = Cu[trc].mean(0), Cu[trc].std(0) + 1e-6
    Cz = (Cu - mu_c) / sd_c
    btr = [blk.get(crops[c]["img_id"], crops[c]["img_id"]) for c in ids[trc]]
    folds = T.block_folds(btr, 5)
    tri = np.where(trc)[0]

    def cv_fit(F, off, l2s=(1e-3, 1e-2, 1e-1)):
        bestc = None
        for l2_ in l2s:
            pred = np.zeros(len(tri), int)
            for fo in range(5):
                m = np.zeros(len(ids), bool)
                m[tri[folds != fo]] = True
                f_ = R.fit_linear(F[m], off[m], y[m], K, l2_, weights(m)[m])
                pred[folds == fo] = f_(F[tri[folds == fo]], off[tri[folds == fo]]).argmax(1)
            sc = T.macro_f1(y[tri], pred, K)
            if bestc is None or sc > bestc[0]:
                bestc = (sc, l2_)
        m = np.zeros(len(ids), bool)
        m[tri] = True
        return R.fit_linear(F[m], off[m], y[m], K, bestc[1], weights(m)[m]), bestc[1]

    zeros = np.zeros_like(OFF)
    f_cbm, l2a = cv_fit(Cz, zeros)
    f_cue, l2b = cv_fit(Cz, OFF)
    fb_all = R.fit_linear(E0[tr], OFF[tr], y[tr], K, 0.0, weights(tr)[tr], scale=True)
    p_cue = f_cue(Cz, OFF).argmax(1)
    L += ["", "## C. Interpretable repair: model's own class scores + named, verified cue contributions", "",
          f"Trained on {trc.sum()} training crops with cue answers ({len(usable)} cues: {', '.join(usable)}); "
          f"l2 by 5-fold block CV: CBM {l2a}, cue repair {l2b}. Scored on the {tec.sum()} test-sample crops.", "",
          "| System | Accuracy | Macro-F1 |", "| --- | --- | --- |"]
    for name, pred in (("G2 model's forced choice", OFF.argmax(1)), ("G4 bias + scale", fb_all(E0, OFF).argmax(1)),
                       ("CBM (cues only, no model scores)", f_cbm(Cz, zeros).argmax(1)),
                       ("**cue repair: model scores + cue contributions**", p_cue),
                       ("hidden-state repair (G5)", f5(X, OFF).argmax(1))):
        L.append(f"| {name} | {acc(pred, tec):.1%} | {T.macro_f1(y[tec], pred[tec], K):.3f} |")
    Wc = f_cue.W
    L += ["", "Cue contributions learned on top of the model's own scores (+ raises the class):", "",
          "| Class | strongest + | strongest - |", "| --- | --- | --- |"]
    for k in range(K):
        o = np.argsort(-Wc[:, k])
        L.append(f"| {CL[k]} | " + ", ".join(f"{usable[j]} ({Wc[j, k]:+.2f})" for j in o[:4]) + " | " +
                 ", ".join(f"{usable[j]} ({Wc[j, k]:+.2f})" for j in o[::-1][:3]) + " |")
    test_ann = {}
    for d in a.test_ann:
        if Path(d).exists():
            test_ann.update({k_: v for k_, v in Z.read_ann_folder(d)[1].items() if is_test(k_[0])})
    citable = [j for j, q in enumerate(usable) if calib[q][0] > 0 and auc[q] >= a.cite_min_auroc]
    present = lambda c, q: 1 / (1 + np.exp(-(calib[q][0] * logit(P[c][q]) + calib[q][1])))
    tot, n_ann, empty = Counter(), 0, 0
    exm = []
    for i in np.where(tec)[0]:
        c, k = ids[i], p_cue[i]
        contrib = Cz[i] * Wc[:, k]
        cite = [usable[j] for j in np.argsort(-contrib) if j in citable and contrib[j] > 0 and Wc[j, k] > 0
                and present(c, usable[j]) >= 0.5][:3]
        if any((c, q) in test_ann for q in usable):
            n_ann += 1
            empty += not cite
            for q in cite:
                if test_ann.get((c, q)):
                    tot[test_ann[(c, q)]] += 1
        if len(exm) < 8 and cite:
            exm.append(f"- {c}: said **{CL[k]}** (truth {CL[y[i]]}); model's own preference "
                       f"{CL[int(OFF[i].argmax())]}; evidence: " + ", ".join(f"{q} ({Z.VERIFY_Q[q].split('?')[0].lower()})"
                                                                             for q in cite))
    n = sum(tot.values())
    if n:
        L += ["", f"Cited cues on {n_ann} annotated test crops: {n} ({n / n_ann:.2f} per crop); supported {tot['P'] / n:.0%}, "
                  f"hallucinated {tot['A'] / n:.0%}, not verifiable {tot['N'] / n:.0%}; crops citing nothing {empty}.", "",
              "Examples:"] + exm

    # ---- D: export for in-generation check ----
    mu, sd = stats[key]
    np.savez(out / "repair.npz", key=key, layer=int(key.split("L")[1]), pool=key.split("_")[0], W=f5.W, b=f5.b,
             mu=mu, sd=sd, token_ids=np.array(meta["token_ids"]), owner=owner, K=K)
    L += ["", f"Exported repair weights for Step 18: {out / 'repair.npz'}"]
    (out / "explore_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        xs = [c[0] for c in curve]
        for j, lab in ((1, "bias + scale (12 params)"), (2, "readout repair"), (3, "linear probe only")):
            ax.plot(xs, [c[j] for c in curve], marker="o", label=lab)
        ax.set_xlabel("Labelled training images per class")
        ax.set_ylabel("Test accuracy")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(out / "learning_curve.png", dpi=200)
    except Exception as e:
        print(f"  figure skipped: {e}")


if __name__ == "__main__":
    main()
