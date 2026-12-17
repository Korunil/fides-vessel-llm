#!/usr/bin/env python
"""
FIDES - Step 10: decision layer on label-free cue answers (concept bottleneck) and fusion (CPU only)
====================================================================================================

Input: one model's Step-05 verify JSONL (P(yes) for the 16 cues per crop), run on a training
sample and on the test sample. The VLM never names a class here; the class is decided by a small,
readable model trained on TRAINING crops with the official SeaShips labels only.

Models compared on the same test crops:
  probe       frozen DINOv2 probe (Steps 02/08)
  CBM         multinomial logistic regression on the 16 cue logits ("concept bottleneck")
  CBM+probe   the same regression on cue logits + the probe's log-probabilities (stacking;
              the probe inputs for training crops are out-of-fold, see below)
  product     probe log-prob + w * CBM log-prob (late fusion, one weight w)

No choice is made on test. Regularisation and w are chosen by 5-fold cross-validation over
temporal blocks of the training crops (groups.csv), so crops of one capture period never sit on
both sides of a fold. For stacking, the probe is re-trained without each fold (same procedure and
weight decay as Step 02) to give out-of-fold probe inputs.

Explanations and their faithfulness:
  each cue's P(yes) is calibrated against the annotated TRAINING crops (pilots, train360), never
  test; cues with fewer than --min-ann present or absent training annotations are not used at all.
  A test answer cites the cues judged present (calibrated P >= 0.5) that have a positive weight for
  its predicted class, largest contribution first (at most 3). On the annotated test crops
  (test300) every citation is checked against the annotation: supported (P), hallucinated (A),
  not verifiable (N) - the same measure as for the fine-tuned VLM.

Outputs (in --out): cbm_report.md, cbm_per_crop.csv, cbm_risk_coverage.png
Usage (from D:\\FIDES):
  python scripts\\10_cue_bottleneck.py --out D:\\FIDES\\outputs\\cbm_qwen3vl2b ^
      --verify D:\\FIDES\\outputs\\zeroshot\\verify_Qwen3-VL-2B-Instruct.jsonl
Pure numpy (+ matplotlib for the figure, optional). No torch.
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


# ----------------------------------------------------------------------------- small numpy models
def softmax_reg(X, y, k, l2, w=None, iters=600, lr=0.05):
    """Class-weighted multinomial logistic regression, full-batch Adam. X already standardised."""
    n, d = X.shape
    counts = np.maximum(np.bincount(y, minlength=k), 1).astype(float)
    sw = (counts.sum() / (k * counts))[y] if w is None else w
    sw = sw / sw.sum()
    Y = np.eye(k)[y]
    W, b = np.zeros((d, k)), np.zeros(k)
    m = [np.zeros_like(W), np.zeros_like(b)]
    v = [np.zeros_like(W), np.zeros_like(b)]
    for t in range(1, iters + 1):
        Z = X @ W + b
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) * sw[:, None]
        grads = [X.T @ G + l2 * W, G.sum(0)]
        for j, (p, g) in enumerate(((W, grads[0]), (b, grads[1]))):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            p -= lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def predict_proba(X, W, b):
    Z = X @ W + b
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def macro_f1(y, p, k):
    out = []
    for c in range(k):
        tp = ((p == c) & (y == c)).sum()
        fp = ((p == c) & (y != c)).sum()
        fn = ((p != c) & (y == c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(out))


def block_folds(blocks, k=5, seed=0):
    """Assign blocks to k folds, balancing crop counts (largest blocks first)."""
    cnt = Counter(blocks)
    order = sorted(cnt, key=lambda b: (-cnt[b], b))
    rng = np.random.default_rng(seed)
    fold_of, size = {}, np.zeros(k)
    for b in order:
        f = int(np.argmin(size + rng.random(k) * 1e-6))
        fold_of[b] = f
        size[f] += cnt[b]
    return np.array([fold_of[b] for b in blocks])


def platt(x, t, balanced=False, iters=2000, lr=0.05):
    """1-D logistic calibration of a cue logit against annotations (P=1, A=0).
    balanced=False keeps the annotated base rate, so P(present) >= 0.5 means 'more likely present than
    not' and rare cues need stronger evidence (precision-oriented); balanced=True weighs P and A equally.
    Returns (a, b): calibrated P(present) = sigmoid(a*x + b)."""
    if balanced:
        w = np.where(t == 1, 0.5 / max(1, t.sum()), 0.5 / max(1, (1 - t).sum()))
    else:
        w = np.full(len(t), 1.0 / len(t))
    A, Bc = 1.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A * x + Bc)))
        g = (p - t) * w
        A -= lr * (g * x).sum() * 10
        Bc -= lr * g.sum() * 10
    return A, Bc


def youden(pos, neg):
    best = (-1, 0.5)
    for t in sorted(set(pos) | set(neg)):
        j = np.mean(np.array(pos) >= t) + np.mean(np.array(neg) < t) - 1
        if j > best[0]:
            best = (j, t)
    return best[1]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", required=True, help="Step-05 verify JSONL (train sample + test sample)")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--train-ann", nargs="*", default=[r"D:\FIDES\annotations\pilot", r"D:\FIDES\annotations\pilot2",
                                                       r"D:\FIDES\annotations\train360"],
                    help="annotated TRAINING folders: cue thresholds come from these only")
    ap.add_argument("--test-ann", nargs="*", default=[r"D:\FIDES\annotations\test300"],
                    help="annotation folders for evaluation; only crops in the current TEST split are used")
    ap.add_argument("--groups", help="groups.csv with temporal blocks (default: <split>/../../groups.csv)")
    ap.add_argument("--per-class", type=int, default=100, help="test sample per class (as Step 05)")
    ap.add_argument("--seed", type=int, default=0, help="test sample seed (as Step 05)")
    ap.add_argument("--probe-seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--cite-max", type=int, default=3)
    ap.add_argument("--cite-min-auroc", type=float, default=0.75,
                    help="a cue is citable only if its detection AUROC on the TRAINING annotations reaches this")
    ap.add_argument("--calib", choices=("prior", "balanced"), default="prior",
                    help="cue calibration: keep the annotated base rate (precision-oriented) or balance P and A")
    ap.add_argument("--min-ann", type=int, default=5,
                    help="a cue is used only with at least this many present AND absent training annotations")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Z = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    B = load(Path(a.scripts) / "08_compare_baseline.py", "cmp08")
    ALL_CUES = list(Z.VERIFY_Q)
    CL = Z.CLASSES
    K = len(CL)

    # ---- crops, splits, blocks ----
    crops = list(csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")))
    row = {r["crop_id"]: i for i, r in enumerate(crops)}
    split = {}
    for s in ("train", "val", "test"):
        for i in Path(a.split, f"{s}.txt").read_text().split():
            split[i] = s
    gpath = Path(a.groups) if a.groups else Path(a.split).parents[1] / "groups.csv"
    blk = {r["img_id"]: r["sequence"] for r in csv.DictReader(open(gpath, encoding="utf-8"))} if gpath.exists() else {}

    # ---- cue answers ----
    P = defaultdict(dict)
    for l in open(a.verify, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            P[r["crop_id"]][r["cue"]] = float(r["p_yes"])
    full = [c for c, d in P.items() if all(q in d for q in ALL_CUES) and c in row]
    tr = sorted(c for c in full if split.get(crops[row[c]]["img_id"]) == "train")
    sample = {r["crop_id"] for r in Z.load_items(a)}            # the Step-05 test sample of this split
    te = sorted(c for c in full if split.get(crops[row[c]]["img_id"]) == "test" and c in sample)
    print(f"crops with all 16 answers: train {len(tr)}, test {len(te)}")
    if len(tr) < 60 or not te:
        raise SystemExit("Need the verify run on a training sample and on the test sample (see 05 --verify-items).")
    # ---- training annotations: which cues can be used, and per-cue calibration ----
    train_ann = {}
    for d in a.train_ann:
        if Path(d).exists():
            train_ann.update(Z.read_ann_folder(d)[1])
    is_test = lambda c: c in row and split.get(crops[row[c]]["img_id"]) == "test"
    train_ann = {k: v for k, v in train_ann.items() if not is_test(k[0])}      # never calibrate on test crops
    n_tr_ann = len({c for c, _ in train_ann})
    logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    calib, usable, cue_note, auc_tr = {}, [], {}, {}
    for q in ALL_CUES:
        pos = [logit(P[c][q]) for (c, qq), v in train_ann.items() if qq == q and v == "P" and q in P.get(c, {})]
        neg = [logit(P[c][q]) for (c, qq), v in train_ann.items() if qq == q and v == "A" and q in P.get(c, {})]
        cue_note[q] = f"{len(pos)}P/{len(neg)}A"
        auc_tr[q] = Z.auroc(pos, neg) if pos and neg else float("nan")
        if len(pos) >= a.min_ann and len(neg) >= a.min_ann:
            usable.append(q)
            calib[q] = platt(np.array(pos + neg), np.array([1] * len(pos) + [0] * len(neg)), a.calib == "balanced")
    print(f"annotated training crops with answers: {n_tr_ann}; usable cues ({len(usable)}): {' '.join(usable)}")
    dropped = [q for q in ALL_CUES if q not in usable]
    CUES = usable
    cls_of = lambda c: CL.index(crops[row[c]]["cls"])
    ytr, yte = np.array([cls_of(c) for c in tr]), np.array([cls_of(c) for c in te])
    Xc_tr = np.array([[logit(P[c][q]) for q in CUES] for c in tr])
    Xc_te = np.array([[logit(P[c][q]) for q in CUES] for c in te])
    mu, sd = Xc_tr.mean(0), Xc_tr.std(0) + 1e-6
    Xc_tr, Xc_te = (Xc_tr - mu) / sd, (Xc_te - mu) / sd
    btr = [blk.get(crops[row[c]]["img_id"], crops[row[c]]["img_id"]) for c in tr]
    folds = block_folds(btr, a.folds)
    print(f"training blocks: {len(set(btr))}; fold sizes {np.bincount(folds).tolist()}")

    # ---- probe: full-train fit for test, out-of-fold fits for training crops ----
    E = np.load(Path(a.leak, "crop_embeddings.npy")).astype(np.float32)
    classes02 = sorted({r["cls"] for r in crops})                    # Step-02 class order
    y02 = np.array([classes02.index(r["cls"]) for r in crops])
    perm = [classes02.index(c) for c in CL]                          # to this script's order
    split_of = np.array([split.get(r["img_id"], "") for r in crops])
    print("probe (full training split) ...")
    Pp, wd = B.probe_proba(E, y02, split_of, len(classes02), a.probe_seed)
    Pp_te = Pp[[row[c] for c in te]][:, perm]
    oof = np.zeros((len(tr), K))
    tr_rows = np.array([row[c] for c in tr])
    train_blocks = np.array([blk.get(r["img_id"], r["img_id"]) for r in crops])
    fold_of_block = dict(zip(btr, folds))
    for f in range(a.folds):
        print(f"probe out-of-fold {f + 1}/{a.folds} ...")
        held = {b for b, ff in fold_of_block.items() if ff == f}
        so = split_of.copy()
        so[(split_of == "train") & np.isin(train_blocks, list(held))] = "heldout"
        Pf, _ = B.probe_proba(E, y02, so, len(classes02), a.probe_seed)
        idx = np.where(folds == f)[0]
        oof[idx] = Pf[tr_rows[idx]][:, perm]
    lp = lambda p: np.log(np.clip(p, 1e-6, 1))
    Xs_tr = np.hstack([Xc_tr, lp(oof)])
    Xs_te = np.hstack([Xc_te, lp(Pp_te)])

    # ---- block-CV for regularisation and fusion weight ----
    grid = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1)

    def cv(X, l2):
        pred = np.zeros((len(tr), K))
        for f in range(a.folds):
            m = folds != f
            W, b = softmax_reg(X[m], ytr[m], K, l2)
            pred[~m] = predict_proba(X[~m], W, b)
        return pred

    cvs = {}
    for name, X in (("CBM", Xc_tr), ("CBM+probe", Xs_tr)):
        scores = {l2: cv(X, l2) for l2 in grid}
        best = max(grid, key=lambda l2: macro_f1(ytr, scores[l2].argmax(1), K))
        cvs[name] = (best, scores[best])
        print(f"  {name}: l2 {best}, CV macro-F1 {macro_f1(ytr, scores[best].argmax(1), K):.3f}")
    cbm_oof = cvs["CBM"][1]
    ws = np.linspace(0, 3, 31)
    w_best = max(ws, key=lambda w: macro_f1(ytr, (lp(oof) + w * lp(cbm_oof)).argmax(1), K))
    print(f"  product: w {w_best:.1f}")

    W_cbm, b_cbm = softmax_reg(Xc_tr, ytr, K, cvs["CBM"][0])
    W_st, b_st = softmax_reg(Xs_tr, ytr, K, cvs["CBM+probe"][0])
    probs = {"probe": Pp_te, "CBM (cues only)": predict_proba(Xc_te, W_cbm, b_cbm),
             "CBM+probe (stacked)": predict_proba(Xs_te, W_st, b_st)}
    pr = np.exp(lp(Pp_te) + w_best * lp(probs["CBM (cues only)"]))
    probs[f"product (w = {w_best:.1f})"] = pr / pr.sum(1, keepdims=True)

    # ---- bootstrap over test blocks ----
    bte = [blk.get(crops[row[c]]["img_id"], crops[row[c]]["img_id"]) for c in te]
    ub = sorted(set(bte))
    mem = defaultdict(list)
    for i, b_ in enumerate(bte):
        mem[b_].append(i)
    rng = np.random.default_rng(0)
    samples = [np.concatenate([mem[b_] for b_ in rng.choice(ub, len(ub))]) for _ in range(a.boot)]

    L = ["# Concept-bottleneck decision layer on label-free cue answers", "",
         f"Cue answers: {a.verify}", f"Training crops: {len(tr)} ({len(set(btr))} blocks, {a.folds}-fold block CV); "
         f"test crops: {len(te)} ({len(ub)} blocks).",
         f"Chosen on training CV only: CBM l2 {cvs['CBM'][0]}, stacked l2 {cvs['CBM+probe'][0]}, "
         f"product weight w {w_best:.1f}; probe weight decay {wd}.",
         f"Cues used ({len(CUES)}): those with >= {a.min_ann} present and >= {a.min_ann} absent annotations on "
         f"{n_tr_ann} annotated TRAINING crops. Not used: " +
         (", ".join(f"{q} ({cue_note[q]})" for q in dropped) or "none") + ".", "",
         "## Test accuracy", "", "| Model | Accuracy [95% block-bootstrap CI] | Macro-F1 | AURC |", "| --- | --- | --- | --- |"]
    curves = {}
    for name, Pm in probs.items():
        pred = Pm.argmax(1)
        ok = pred == yte
        bs = [ok[s].mean() for s in samples]
        o = np.argsort(-Pm.max(1), kind="stable")
        acc_c = np.cumsum(ok[o]) / np.arange(1, len(ok) + 1)
        curves[name] = acc_c
        L.append(f"| {name} | {ok.mean():.1%} [{np.percentile(bs, 2.5):.1%}, {np.percentile(bs, 97.5):.1%}] | "
                 f"{macro_f1(yte, pred, K):.3f} | {float(np.mean(1 - acc_c)):.4f} |")
    pa = probs["probe"].argmax(1) == yte
    L.append("")
    for name, Pm in probs.items():
        if name == "probe":
            continue
        pb = Pm.argmax(1) == yte
        b_, c_ = int((pb & ~pa).sum()), int((pa & ~pb).sum())
        L.append(f"McNemar, {name} vs probe: only {name.split()[0]} right {b_}, only probe right {c_}, "
                 f"exact p = {B.mcnemar_exact(b_, c_):.2g}.")

    L += ["", "## Recall per class", "", "| Class | " + " | ".join(probs) + " |", "|" + " --- |" * (len(probs) + 1)]
    for k_, c in enumerate(CL):
        m = yte == k_
        L.append(f"| {c} | " + " | ".join(f"{(Pm.argmax(1)[m] == k_).mean():.0%}" for Pm in probs.values()) + " |")

    L += ["", "## Confusion of the CBM (cues only); rows = truth", "",
          "| truth \\ pred | " + " | ".join(c.split()[0] for c in CL) + " |", "|" + " --- |" * (K + 1)]
    pc = probs["CBM (cues only)"].argmax(1)
    for k_, c in enumerate(CL):
        L.append(f"| {c} | " + " | ".join(str(int(((yte == k_) & (pc == j)).sum())) for j in range(K)) + " |")

    L += ["", "## What the CBM learned (weights on standardised cue logits; + pushes towards the class)", "",
          "| Class | strongest + cues | strongest - cues |", "| --- | --- | --- |"]
    for k_, c in enumerate(CL):
        o = np.argsort(-W_cbm[:, k_])
        L.append(f"| {c} | " + ", ".join(f"{CUES[j]} ({W_cbm[j, k_]:+.2f})" for j in o[:4]) + " | " +
                 ", ".join(f"{CUES[j]} ({W_cbm[j, k_]:+.2f})" for j in o[::-1][:3]) + " |")

    # ---- citations: calibrated presence (from TRAINING annotations), checked on TEST annotations ----
    present = lambda c, q: 1 / (1 + np.exp(-(calib[q][0] * logit(P[c][q]) + calib[q][1])))
    thr = {q: float(1 / (1 + np.exp(calib[q][1] / calib[q][0]))) if calib[q][0] > 0 else float("nan") for q in CUES}
    test_ann = {}
    for d in a.test_ann:
        if Path(d).exists():
            test_ann.update({k: v for k, v in Z.read_ann_folder(d)[1].items() if is_test(k[0])})

    ann_te = [c for c in te if any((c, q) in test_ann for q in CUES)]

    def make_cites(min_auc):
        """Cue is citable only if its detection is informative on the TRAINING annotations (AUROC >= min_auc)."""
        ok_q = {q for q in CUES if calib[q][0] > 0 and auc_tr[q] == auc_tr[q] and auc_tr[q] >= min_auc}
        out_ = {}
        for i, c in enumerate(te):
            k_ = pc[i]
            # cited only as POSITIVE evidence: positive weight for the predicted class and judged present
            cand = [j for j in np.argsort(-(Xc_te[i] * W_cbm[:, k_]))
                    if W_cbm[j, k_] > 0 and CUES[j] in ok_q and present(c, CUES[j]) >= 0.5]
            out_[c] = [CUES[j] for j in cand[: a.cite_max]]
        return out_, ok_q

    def tally(cites):
        t = Counter()
        for c in ann_te:
            for q in cites[c]:
                v = test_ann.get((c, q))
                if v:
                    t[v] += 1
        return t

    cite, citable = make_cites(a.cite_min_auroc)
    L += ["", "## Explanations: cited cues checked against the test annotations", "",
          f"Each cue's P(yes) is calibrated against the annotated TRAINING crops (logistic fit, {a.calib}). "
          f"A cue is citable only if its detection AUROC on the TRAINING annotations is >= {a.cite_min_auroc}; "
          "it is cited when calibrated P(present) >= 0.5 and its weight for the predicted class is positive "
          f"(at most {a.cite_max}, largest contribution first). Threshold = the raw P(yes) where calibrated P = 0.5. "
          "Non-citable cues still enter the decision layer.", "",
          "| Cue | Non-test AUROC | Citable | Threshold (training annotations) | Cited | Supported (P) | Hallucinated (A) | "
          "Not verifiable (N) | Balanced acc. on test300 at threshold |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for q in CUES:
        vals = [test_ann.get((c, q)) for c in ann_te if q in cite[c]]
        cnt = Counter(v for v in vals if v)
        n = sum(cnt.values())
        pos = [P[c][q] for c in ann_te if test_ann.get((c, q)) == "P"]
        neg = [P[c][q] for c in ann_te if test_ann.get((c, q)) == "A"]
        ba = (0.5 * (np.mean([present(c, q) >= 0.5 for c in ann_te if test_ann.get((c, q)) == "P"]) +
                     np.mean([present(c, q) < 0.5 for c in ann_te if test_ann.get((c, q)) == "A"]))) if pos and neg else None
        f = lambda v: f"{cnt[v] / n:.0%}" if n else "-"
        L.append(f"| {q} | {auc_tr[q]:.2f} | {'yes' if q in citable else 'no'} | {thr[q]:.3f} ({cue_note[q]}) | {n} | "
                 f"{f('P')} | {f('A')} | {f('N')} | {'-' if ba is None else f'{ba:.2f}'} |")
    tot = tally(cite)
    n = sum(tot.values())
    if n:
        L += ["", f"All citations on {len(ann_te)} annotated test crops: {n} ({n / max(1, len(ann_te)):.2f} per crop); "
                  f"supported {tot['P'] / n:.0%}, hallucinated {tot['A'] / n:.0%}, not verifiable {tot['N'] / n:.0%} "
                  f"(unsupported = hallucinated + not verifiable = {(tot['A'] + tot['N']) / n:.0%})."]
        L.append("Crops citing nothing: " + str(sum(1 for c in ann_te if not cite[c])) + ".")
    L += ["", "## Sensitivity: citability cut-off (non-test AUROC)", "",
          "| Cut-off | Citable cues | Citations per crop | Supported | Hallucinated | Unsupported | Crops citing nothing |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for m in (0.0, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9):
        cc, okq = make_cites(m)
        t = tally(cc)
        nn = sum(t.values())
        if nn:
            L.append(f"| {m:.2f} | {len(okq)} | {nn / len(ann_te):.2f} | {t['P'] / nn:.0%} | {t['A'] / nn:.0%} | "
                     f"{(t['A'] + t['N']) / nn:.0%} | {sum(1 for c in ann_te if not cc[c])} |")

    (out / "cbm_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    summ = {"split": str(a.split), "n_test": len(te), "n_train": len(tr),
            "systems": {n_: {"acc": float((Pm.argmax(1) == yte).mean()), "f1": macro_f1(yte, Pm.argmax(1), K)}
                        for n_, Pm in probs.items()}}
    nn_ = sum(tot.values())
    if nn_:
        summ["citations"] = {"n_crops": len(ann_te), "per_crop": nn_ / len(ann_te), "supported": tot["P"] / nn_,
                             "hallucinated": tot["A"] / nn_, "not_verifiable": tot["N"] / nn_}
    (out / "cbm_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    with open(out / "cbm_per_crop.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["crop_id", "truth"] + [f"pred_{n_.split()[0]}" for n_ in probs] + ["cbm_conf", "cited"] + CUES)
        for i, c in enumerate(te):
            w.writerow([c, CL[yte[i]]] + [CL[Pm[i].argmax()] for Pm in probs.values()] +
                       [f"{probs['CBM (cues only)'][i].max():.3f}", " ".join(cite[c])] + [f"{P[c][q]:.3f}" for q in CUES])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4.2))
        for name, acc_c in curves.items():
            ax.plot(np.arange(1, len(acc_c) + 1) / len(acc_c), acc_c, label=name)
        ax.set_xlabel("Coverage (share of test crops answered, most confident first)")
        ax.set_ylabel("Accuracy on answered crops")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(out / "cbm_risk_coverage.png", dpi=200)
    except Exception as e:
        print(f"  figure skipped: {e}")
    print("\n".join(L))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
