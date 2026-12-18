#!/usr/bin/env python
"""
FIDES - Step 22 (v2): evidence-routed model (FIDES) and its faithfulness tests (CPU only, numpy)
===================================================================================================
v2 (27 Nov): the evidence route is trained in four modes - soft cues, hard 0/1 cues, and intervention-aware
(soft cues, each replaced by its 0/1 value with probability pi at every step); the mode is chosen on VAL by
mean(VAL accuracy, VAL accuracy after replacing cues by the annotations of the annotated VAL crops).
Deletion now uses a matched control (non-cited PRESENT cues) plus mean ablation; evidence tiers report the
accuracy where the evidence route alone gives the answer (tier A) and where the residual overrules it (tier B).

One frozen forward pass of the VLM (the Step-11 hidden states + the Step-16 class word scores) gives:

  1 cue heads     the 16 label-free yes/no answers of Step 05 (the "teacher", 16 extra passes per crop) are
                  distilled into ridge heads on ONE hidden state -> cue scores for every crop in a single
                  pass. Layer and ridge strength by 5-fold block CV on the training crops. Each cue is then
                  calibrated on annotated non-test crops (base-rate Platt, as Step 10); a cue is used only with
                  >= --min-ann present and absent annotations and cited only with non-test AUROC >= 0.75.
  2 evidence      E = cue probabilities @ Wc + b        (the cue bottleneck; this is what gets cited)
  3 residual      R = [own class word scores, hidden states, DINOv2] @ Wr   (the Step 16/19 readout repair)
                  logits = E + R, fitted jointly; Wr carries its own L2 penalty. Sweeping that penalty gives
                  the accuracy vs evidence-share curve; the operating point is the most evidence-driven model
                  whose VAL accuracy is within --tol points of the best VAL accuracy (rule fixed in advance).
  4 abstention    confidence, agreement of the evidence route with the final answer, and the number of
                  present cues that argue against the answer; combination weights chosen on VAL (AURC).

Faithfulness tests on the test split (never used for any choice):
  deletion        flip the cited cues (p -> 1 - p): how often does the answer change / how much does its
                  probability drop; control = flipping as many random non-cited cues (20 draws)
  sufficiency     keep only the cited cues, set the others to their training mean: answer kept?
  intervention    replace the predicted cues by the annotations (test-time intervention, Koh et al. 2020)
                  on the annotated test crops: accuracy before / after
  citations       supported / hallucinated / not verifiable against the annotations (as Steps 07, 10)
  leakage         cue-only model on teacher cues vs on distilled cues, and with hard (0/1) cues: distilled
                  cues that classify much better than the teacher's carry class information beyond the cue
  rules           pre-registered H-A (heap visible <-> ore carrier, among ore/bulk answers)

Outputs (in --out): evidence_report.md, evidence_per_crop.csv, evidence_per_crop_extra.csv (paired outcomes for
Step 30), evidence_summary.json, cue_heads.npz
Usage (from D:\\FIDES):
  python scripts\\22_evidence_model.py --out D:\\FIDES\\outputs\\evidence_qwen3vl2b ^
      --readout D:\\FIDES\\outputs\\readout_qwen3vl2b --layers D:\\FIDES\\outputs\\layers_qwen3vl2b ^
      --verify D:\\FIDES\\outputs\\zeroshot\\verify_Qwen3-VL-2B-Instruct.jsonl ^
      --dino D:\\FIDES\\outputs\\leakage\\crop_embeddings.npy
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


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def softmax(Z):
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):                                   # average ranks for ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def platt(x, t, iters=2000, lr=0.05):
    """Base-rate 1-D logistic calibration (Step 10, --calib prior)."""
    w = np.full(len(t), 1.0 / len(t))
    A, Bc = 1.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A * x + Bc)))
        g = (p - t) * w
        A -= lr * (g * x).sum() * 10
        Bc -= lr * g.sum() * 10
    return A, Bc


def block_folds(blocks, k=5, seed=0):
    cnt = Counter(blocks)
    order = sorted(cnt, key=lambda b: (-cnt[b], b))
    rng = np.random.default_rng(seed)
    fold_of, size = {}, np.zeros(k)
    for b in order:
        f = int(np.argmin(size + rng.random(k) * 1e-6))
        fold_of[b] = f
        size[f] += cnt[b]
    return np.array([fold_of[b] for b in blocks])


def ridge(X, Y, alpha):
    """Multi-output ridge with intercept; X standardised. Returns (W, b)."""
    mu, my = X.mean(0), Y.mean(0)
    Xc = X - mu
    d = X.shape[1]
    if X.shape[0] < d:                                          # dual form when n < d
        G = Xc @ Xc.T
        A = np.linalg.solve(G + alpha * np.eye(len(G)), Y - my)
        W = Xc.T @ A
    else:
        W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d), Xc.T @ (Y - my))
    return W, my - mu @ W


def fit_routed(Zc, X, y, w, K, l2c, l2r, iters=500, lr=0.02, Zh=None, pi=0.0, seed=0, offset=None):
    """logits = Zc @ Wc + b + X @ Wr ; class-weighted cross-entropy, separate L2 on Wc and Wr (l2r=None: no residual).
    Intervention-aware training: with Zh (the same cues as hard 0/1 values) and pi > 0, every step replaces each cue
    of each crop by its hard value with probability pi, so the evidence route learns to read 0/1 cues as well."""
    rng_ = np.random.default_rng(seed)
    Zc0 = Zc
    Wc, b = np.zeros((Zc.shape[1], K)), np.zeros(K)
    use_r = l2r is not None and X is not None
    Wr = np.zeros((X.shape[1], K)) if use_r else None
    params = [Wc, b] + ([Wr] if use_r else [])
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    Y = np.eye(K)[y]
    for t in range(1, iters + 1):
        if Zh is not None and pi > 0:
            Zc = np.where(rng_.random(Zc0.shape) < pi, Zh, Zc0)
        Zl = Zc @ Wc + b + (X @ Wr if use_r else 0) + (offset if offset is not None else 0)
        G = (softmax(Zl) - Y) * w[:, None]
        grads = [Zc.T @ G + l2c * Wc, G.sum(0)] + ([X.T @ G + l2r * Wr] if use_r else [])
        for j, (p, g) in enumerate(zip(params, grads)):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            p -= lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
    return {"Wc": Wc, "b": b, "Wr": Wr}


def parts(model, Zc, X):
    E = Zc @ model["Wc"] + model["b"]
    R = X @ model["Wr"] if model["Wr"] is not None else np.zeros_like(E)
    return E, R + model.get("b2", 0)


def aurc(conf, correct):
    o = np.argsort(-conf, kind="mergesort")
    err = 1 - correct[o].astype(float)
    return float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))


def acc_at(conf, correct, cov):
    o = np.argsort(-conf, kind="mergesort")
    n = max(1, int(round(cov * len(o))))
    return float(correct[o[:n]].mean()), o[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--readout", required=True, help="Step-16 folder (meta.json + chunks/)")
    ap.add_argument("--layers", required=True, help="Step-11 folder (chunks/)")
    ap.add_argument("--verify", required=True, help="Step-05 verify JSONL (the teacher cue answers)")
    ap.add_argument("--dino", nargs="*", default=[], help="DINOv2 arrays aligned to crop_index.csv; the variant is chosen on VAL")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--groups", default=r"D:\FIDES\data\splits_F_t60\groups.csv")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--ann", nargs="*", default=[r"D:\FIDES\annotations\pilot", r"D:\FIDES\annotations\pilot2",
                                                 r"D:\FIDES\annotations\train360", r"D:\FIDES\annotations\val360",
                                                 r"D:\FIDES\annotations\test300"],
                    help="annotation folders; crops in the TEST split are used only for evaluation")
    ap.add_argument("--cue-layers", nargs="*", default=["last_L16", "last_L24", "img_L04", "img_L16"])
    ap.add_argument("--res-layers", nargs="*", default=["img_L04", "last_L16", "last_L24"])
    ap.add_argument("--hard", help="hard_crops.csv from Step 19 (optional)")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-ann", type=int, default=5)
    ap.add_argument("--no-ann", action="store_true",
                    help="annotation-free variant: no cue annotations used anywhere; the 16-pass teacher's "
                         "answers replace them (calibration on VAL, citations and intervention on TEST crops with answers)")
    ap.add_argument("--cite-min-auroc", type=float, default=0.75)
    ap.add_argument("--cite-max", type=int, default=3)
    ap.add_argument("--tol", type=float, default=1.0, help="operating point: VAL accuracy within this many points of the best")
    ap.add_argument("--l2r", nargs="*", type=float, default=[0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1], help="residual penalty grid (0 = unpenalised)")
    ap.add_argument("--pi", nargs="*", type=float, default=[0.25, 0.5], help="intervention-aware replacement rates")
    ap.add_argument("--routing", choices=["sequential", "joint"], default="sequential",
                    help="sequential (v3, default): fit the cue bottleneck first, freeze it, then the residual on top "
                         "(as PCBM-h, Yuksekgonul et al. 2023); joint: both routes together (v2)")
    ap.add_argument("--cal-train-only", action="store_true",
                    help="Platt calibration and cue gates on training annotations only (validation annotations left out)")
    ap.add_argument("--only-mode", help="fit only this evidence-route mode (soft, hard, ia25, ia50); default: all, chosen on VAL")
    ap.add_argument("--quick", action="store_true", help="smaller grids (smoke test)")
    ap.add_argument("--dump-decision", action="store_true",
                    help="also write decision_dump.npz (route weights, residual logits, cues, test annotations) for Step 42")
    ap.add_argument("--direct-cues", action="store_true",
                    help="baseline: use the --verify scores directly as cue scores (no distillation into LLM states)")
    ap.add_argument("--res-dino-only", action="store_true",
                    help="baseline: residual on the --dino embedding alone (no LLM hidden states or class-word scores)")
    ap.add_argument("--binary-teacher", action="store_true",
                    help="train the cue heads on the teacher's answers rounded to 0/1 (P(yes) >= 0.5) instead of its "
                         "soft answers (leakage check; reported in evidence_summary.json)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Z5 = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    B8 = load(Path(a.scripts) / "08_compare_baseline.py", "cmp08")
    CL, K, CUES = Z5.CLASSES, len(Z5.CLASSES), list(Z5.VERIFY_Q)
    Q = len(CUES)
    rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ crops, split, labels, word scores
    meta = json.loads((Path(a.readout) / "meta.json").read_text(encoding="utf-8"))
    owner = np.array(meta["owner"])
    rp = [np.load(f) for f in sorted((Path(a.readout) / "chunks").glob("chunk_*.npz"))]
    ids = np.concatenate([p["crop_id"] for p in rp])
    LP = np.concatenate([p["cand_lp"] for p in rp]).astype(np.float64)
    OFF = np.stack([np.logaddexp.reduce(LP[:, owner == k], axis=1) for k in range(K)], 1)
    crops = {r["crop_id"]: r for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8"))}
    split = {}
    for s in ("train", "val", "test"):
        for i in Path(a.split, f"{s}.txt").read_text().split():
            split[i] = s
    lay = [np.load(f) for f in sorted(Path(a.layers, "chunks").glob("chunk_*.npz"))]
    pos = {c: i for i, c in enumerate(np.concatenate([p["crop_id"] for p in lay]))}
    keep = np.array([split.get(crops[c]["img_id"], "") != "" and c in pos for c in ids])
    ids, OFF = ids[keep], OFF[keep]
    img = np.array([crops[c]["img_id"] for c in ids])
    sp = np.array([split[i] for i in img])
    y = np.array([CL.index(crops[c]["cls"]) for c in ids])
    tr, va, te = sp == "train", sp == "val", sp == "test"
    blk = {r["img_id"]: r["sequence"] for r in csv.DictReader(open(a.groups, encoding="utf-8"))} if Path(a.groups).exists() else {}
    blocks = np.array([blk.get(i, i) for i in img])
    s600 = np.isin(ids, [r["crop_id"] for r in Z5.load_items(a)]) & te
    N = len(ids)
    cnt = np.bincount(y[tr], minlength=K).astype(float)
    wcls = (cnt.sum() / (K * cnt))[y]
    w_tr = wcls[tr] / wcls[tr].sum()
    print(f"crops: train {tr.sum()}, val {va.sum()}, test {te.sum()} (600-sample {s600.sum()})")

    # ------------------------------------------------------------------ hidden states
    order = np.array([pos[c] for c in ids])
    have = set(lay[0].files)
    cache = {}

    def hid(k):
        if k not in cache:
            X = np.concatenate([p[k] for p in lay]).astype(np.float64)[order]
            X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)
            cache[k] = X
        return cache[k]

    def unit(X):
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)

    # ------------------------------------------------------------------ teacher cue answers
    T = defaultdict(dict)
    for line in open(a.verify, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            T[r["crop_id"]][r["cue"]] = float(r["p_yes"])
    has_t = np.array([all(q in T.get(c, {}) for q in CUES) for c in ids])
    TL = np.zeros((N, Q))
    TL[has_t] = logit(np.array([[T[c][q] for q in CUES] for c in ids[has_t]]))
    TGT = TL if not a.binary_teacher else np.where(TL >= 0, 1.0, -1.0) * logit(np.array(0.98))
    dtr = tr & has_t
    print(f"teacher answers: train {dtr.sum()}, val {(va & has_t).sum()}, test {(te & has_t).sum()}")
    if dtr.sum() < 100:
        raise SystemExit("too few training crops with all 16 cue answers (run Step 05 --mode verify on a training sample)")

    # ------------------------------------------------------------------ 1 cue heads: distillation
    cl = [k for k in a.cue_layers if k in have]
    alphas = (10.0, 100.0) if a.quick else (1.0, 10.0, 100.0, 1000.0)
    idx_d = np.where(dtr)[0]
    folds = block_folds(list(blocks[idx_d]), 5)
    best = None
    dist_rows = []
    for k in cl:
        X = hid(k)
        for al in alphas:
            pred = np.zeros((len(idx_d), Q))
            for f in range(5):
                m = folds != f
                W, b = ridge(X[idx_d[m]], TGT[idx_d[m]], al)
                pred[~m] = X[idx_d[~m]] @ W + b
            rj = [float(np.corrcoef(pred[:, j], TGT[idx_d, j])[0, 1]) for j in range(Q)]
            r = float(np.mean(rj))
            dist_rows.append((k, al, r))
            print(f"  cue heads {k} alpha {al}: CV mean r {r:.3f}")
            if best is None or r > best[2]:
                best = (k, al, r, rj)
    ck, cal = best[0], best[1]
    Wd, bd = ridge(hid(ck)[idx_d], TGT[idx_d], cal)
    SL = hid(ck) @ Wd + bd                                       # student cue logits, every crop
    if a.direct_cues:                                            # baseline: the scorer's own cue scores, no distillation
        if not has_t.all():
            raise SystemExit("--direct-cues needs --verify scores for every crop")
        SL = TL.copy()
        ck = "direct (--verify scores)"
    print(f"cue heads: {ck}, alpha {cal} (CV r {best[2]:.3f})")

    # ------------------------------------------------------------------ annotations + calibration
    ann = {}
    pos_of = {c: i for i, c in enumerate(ids)}
    if a.no_ann:
        # annotation-free: cue "truth" = the 16-pass teacher's own answers (P(yes) >= 0.5) on VAL (calibration,
        # cue choice) and TEST crops (citations, intervention = distilled cues replaced by the teacher's answers)
        for i in np.where(has_t & (va | te))[0]:
            for j, q in enumerate(CUES):
                ann[(ids[i], q)] = "P" if TL[i, j] > 0 else "A"
        a.min_ann = max(a.min_ann, 20)
    else:
        for d in a.ann:
            if Path(d).exists():
                ann.update(Z5.read_ann_folder(d)[1])
    ann = {(c, q): v for (c, q), v in ann.items() if c in pos_of}
    ann_cal = {k: v for k, v in ann.items() if not te[pos_of[k[0]]] and not (a.cal_train_only and va[pos_of[k[0]]])}
    ann_te = {k: v for k, v in ann.items() if te[pos_of[k[0]]]}
    print(f"annotated crops: calibration {len({c for c, _ in ann_cal})}, test {len({c for c, _ in ann_te})}")

    def calibrate(L_, need_teacher=False):
        cal_, usable, citable, auc_tr, note = {}, [], [], {}, {}
        for j, q in enumerate(CUES):
            P_ = [L_[pos_of[c], j] for (c, qq), v in ann_cal.items() if qq == q and v == "P" and (has_t[pos_of[c]] or not need_teacher)]
            A_ = [L_[pos_of[c], j] for (c, qq), v in ann_cal.items() if qq == q and v == "A" and (has_t[pos_of[c]] or not need_teacher)]
            note[q] = f"{len(P_)}P/{len(A_)}A"
            auc_tr[q] = auroc(P_, A_)
            if len(P_) >= a.min_ann and len(A_) >= a.min_ann:
                usable.append(q)
                cal_[q] = platt(np.array(P_ + A_), np.array([1.0] * len(P_) + [0.0] * len(A_)))
                if auc_tr[q] >= a.cite_min_auroc:
                    citable.append(q)
        Pc = np.full((N, Q), np.nan)
        for j, q in enumerate(CUES):
            if q in cal_:
                A_, B_ = cal_[q]
                Pc[:, j] = 1 / (1 + np.exp(-(A_ * L_[:, j] + B_)))
        return Pc, usable, citable, auc_tr, note, cal_

    PS, usable, citable, auc_s, note_s, cal_s = calibrate(SL)
    PT, usable_t, citable_t, auc_t, _, _ = calibrate(TL, need_teacher=True)
    ui = [CUES.index(q) for q in usable]
    print(f"usable cues ({len(usable)}): {' '.join(usable)}; citable ({len(citable)}): {' '.join(citable)}")

    def te_auc(L_, j, only_t=False):
        q = CUES[j]
        P_ = [L_[pos_of[c], j] for (c, qq), v in ann_te.items() if qq == q and v == "P" and (has_t[pos_of[c]] or not only_t)]
        A_ = [L_[pos_of[c], j] for (c, qq), v in ann_te.items() if qq == q and v == "A" and (has_t[pos_of[c]] or not only_t)]
        return auroc(P_, A_), len(P_), len(A_)


    # ------------------------------------------------------------------ inputs of the decision models
    mu_p, sd_p = PS[tr][:, ui].mean(0), PS[tr][:, ui].std(0) + 1e-6
    zc = lambda Pm: (Pm[:, ui] - mu_p) / sd_p                    # cue probabilities -> standardised inputs
    Ostd = (OFF - OFF[tr].mean(0)) / (OFF[tr].std(0) + 1e-6)
    allc = [r["crop_id"] for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8"))]
    ci = {c: i for i, c in enumerate(allc)}
    dinos = {}
    for dp in a.dino:
        D = np.load(dp).astype(np.float64)[[ci[c] for c in ids]]
        dinos[Path(dp).stem] = unit((D - D[tr].mean(0)) / (D[tr].std(0) + 1e-6))
    rl = [k for k in a.res_layers if k in have]
    Xh = np.hstack([unit(hid(k)) for k in rl] + [Ostd / np.sqrt(K)])
    acc = lambda Zl, m: float((Zl[m].argmax(1) == y[m]).mean())
    l2c_grid = (1e-3,) if a.quick else (1e-4, 1e-3, 1e-2)
    l2r_grid = tuple(a.l2r)

    # residual feature set: hidden only, or + one DINOv2 variant (chosen on VAL with the residual-only repair)
    cand = {"hidden": Xh}
    for dn, D in dinos.items():
        cand[f"hidden + {dn}"] = np.hstack([Xh, D])
    if a.res_dino_only:                                          # baseline: residual on the image embedding alone
        if not dinos:
            raise SystemExit("--res-dino-only needs --dino")
        cand = dict(dinos)
    rep = {}
    Q0 = np.zeros((N, 1))
    for nm, Xc_ in cand.items():
        bestr = None
        for l2 in ((1e-4,) if a.quick else (1e-5, 1e-4, 1e-3)):
            mdl = fit_routed(Q0[tr], Xc_[tr], y[tr], w_tr, K, 1.0, l2)
            Fr = Q0 @ mdl["Wc"] + mdl["b"] + Xc_ @ mdl["Wr"]
            if bestr is None or acc(Fr, va) > bestr[0]:
                bestr = (acc(Fr, va), l2, Fr)
        rep[nm] = bestr
        print(f"  repair only | {nm}: val {bestr[0]:.1%}")
    rname = max(rep, key=lambda n: rep[n][0])
    X = cand[rname]
    Frep = rep[rname][2]

    # annotated VAL / TEST crops for the interventions
    def ann_rows(d):
        cs_ = sorted({c for c, _ in d})
        return np.array([pos_of[c] for c in cs_], int)
    va_ann = {k: v for k, v in ann.items() if va[pos_of[k[0]]]}
    ti_va, ti_te = ann_rows(va_ann), ann_rows(ann_te)

    def with_ann(Pm, d):
        Pm = Pm.copy()
        n_ = 0
        for (c, q), v in d.items():
            if q in usable and v in ("P", "A"):
                Pm[pos_of[c], CUES.index(q)] = 1.0 if v == "P" else 0.0
                n_ += 1
        return Pm, n_

    P_va_int, _ = with_ann(PS, va_ann)
    P_te_int, n_rep = with_ann(PS, ann_te)
    present = PS[:, ui] >= 0.5
    cit_idx = [usable.index(q) for q in citable]
    tei = np.where(te)[0]
    modes = {"soft": (False, 0.0), "hard": (True, 0.0)}
    for pi in a.pi:
        modes[f"intervention-aware {int(pi * 100)}%"] = (False, pi)

    def evaluate(name, hard, pi):
        inp = (lambda Pm: zc(np.round(Pm))) if hard else zc   # what the evidence route reads
        Zin = inp(PS)
        Zh = zc(np.round(PS))
        zmean = Zin[tr].mean(0)
        kw = {"Zh": Zh[tr], "pi": pi} if pi > 0 else {}
        # cue-only model (l2 on VAL)
        cb = max(((l2, fit_routed(Zin[tr], None, y[tr], w_tr, K, l2, None, **kw)) for l2 in l2c_grid),
                 key=lambda t: acc(Zin @ t[1]["Wc"] + t[1]["b"], va))
        l2c, cbm = cb
        Ec = Zin @ cbm["Wc"] + cbm["b"]
        sweep, curve = [], []
        for l2r in l2r_grid:
            if a.routing == "sequential":                       # stage 2: residual on top of the FROZEN cue bottleneck
                st = fit_routed(Q0[tr], X[tr], y[tr], w_tr, K, 1.0, l2r, offset=Ec[tr])
                mdl = {"Wc": cbm["Wc"], "b": cbm["b"], "Wr": st["Wr"], "b2": st["b"]}
            else:                                              # joint fit of both routes (v2)
                mdl = fit_routed(Zin[tr], X[tr], y[tr], w_tr, K, l2c, l2r, **kw)
            E_, R_ = parts(mdl, Zin, X)
            F_ = E_ + R_
            ag_ = E_.argmax(1) == F_.argmax(1)
            ok_ = F_.argmax(1) == y
            Fi_ = inp(P_te_int)[ti_te] @ mdl["Wc"] + mdl["b"] + R_[ti_te] if len(ti_te) else None
            curve.append({"l2r": l2r, "val": acc(F_, va), "test": acc(F_, te), "s600": acc(F_, s600),
                          "tierA_share": float(ag_[te].mean()), "tierA_acc": float(ok_[te & ag_].mean()) if (te & ag_).any() else np.nan,
                          "tierB_acc": float(ok_[te & ~ag_].mean()) if (te & ~ag_).any() else np.nan,
                          "tti_before": float(ok_[ti_te].mean()) if len(ti_te) else np.nan,
                          "tti_after": float((Fi_.argmax(1) == y[ti_te]).mean()) if Fi_ is not None else np.nan})
            sweep.append((l2r, mdl, acc(F_, va)))
            print(f"  {name}: routed l2r {l2r}: val {sweep[-1][2]:.1%}")
        bv = max(s_[2] for s_ in sweep)
        l2r, M, vacc = max((s_ for s_ in sweep if s_[2] >= bv - a.tol / 100), key=lambda s_: s_[0])
        E, R = parts(M, Zin, X)
        F = E + R
        Pf, pred = softmax(F), F.argmax(1)
        correct = pred == y
        agree = E.argmax(1) == pred
        Wc = M["Wc"]
        k2 = np.argsort(-F, 1)[:, 1]
        C = Zin * (Wc[:, pred].T - Wc[:, k2].T)                 # margin contribution of each usable cue
        Dm = Wc[:, pred].T - Wc[:, k2].T                          # does the weight favour the answer?
        cites = [sorted([j for j in cit_idx if present[i, j] and C[i, j] > 0 and Dm[i, j] > 0], key=lambda j: -C[i, j])[: a.cite_max]
                 for i in range(N)]

        def rerun_z(Zm, rows):
            return softmax(Zm[rows] @ Wc + M["b"] + R[rows])

        def rerun_p(Pm, rows):
            return rerun_z(inp(Pm), rows)

        def effect(Pn, rows):
            return (float((Pn.argmax(1) != pred[rows]).mean()),
                    float((Pf[rows, pred[rows]] - Pn[np.arange(len(rows)), pred[rows]]).mean()))

        # matched deletion: flip the cited cues vs as many non-cited PRESENT cues (crops that have enough of them)
        rr = np.random.default_rng(1)
        match = [i for i in tei if cites[i] and sum(present[i, j] for j in range(len(ui)) if j not in cites[i]) >= len(cites[i])]
        mrow = np.array(match, int)
        Pdel = PS.copy()
        for i in match:
            for j in cites[i]:
                Pdel[i, ui[j]] = 1 - Pdel[i, ui[j]]
        del_flip = effect(rerun_p(Pdel, mrow), mrow) if len(mrow) else (np.nan, np.nan)
        ex = {"del_rows": mrow, "del_changed": (rerun_p(Pdel, mrow).argmax(1) != pred[mrow]) if len(mrow) else np.zeros(0, bool),
              "del_ctl": np.zeros(len(mrow))}
        ctl = []
        for _ in range(5 if a.quick else 20):
            Pc_ = PS.copy()
            for i in match:
                pool = [j for j in range(len(ui)) if j not in cites[i] and present[i, j]]
                for j in rr.choice(pool, len(cites[i]), replace=False):
                    Pc_[i, ui[j]] = 1 - Pc_[i, ui[j]]
            ctl.append(effect(rerun_p(Pc_, mrow), mrow))
            if len(mrow):
                ex["del_ctl"] += (rerun_p(Pc_, mrow).argmax(1) != pred[mrow])
        ctl_flip = tuple(np.mean(ctl, 0)) if ctl else (np.nan, np.nan)
        # mean ablation: cited cues -> training mean vs as many random non-cited cues -> training mean
        crow = np.array([i for i in tei if cites[i]], int)
        Zab = Zin.copy()
        for i in crow:
            Zab[i, cites[i]] = zmean[cites[i]]
        abl = effect(rerun_z(Zab, crow), crow) if len(crow) else (np.nan, np.nan)
        ex["del_ctl"] = ex["del_ctl"] / (5 if a.quick else 20)
        ex.update({"abl_rows": crow, "abl_changed": (rerun_z(Zab, crow).argmax(1) != pred[crow]) if len(crow) else np.zeros(0, bool),
                   "abl_ctl": np.zeros(len(crow))})
        actl = []
        for _ in range(5 if a.quick else 20):
            Zr = Zin.copy()
            for i in crow:
                pool = [j for j in range(len(ui)) if j not in cites[i]]
                js = rr.choice(pool, min(len(cites[i]), len(pool)), replace=False)
                Zr[i, js] = zmean[js]
            actl.append(effect(rerun_z(Zr, crow), crow))
            if len(crow):
                ex["abl_ctl"] += (rerun_z(Zr, crow).argmax(1) != pred[crow])
        ex["abl_ctl"] = ex["abl_ctl"] / (5 if a.quick else 20)
        ex["tti_rows"] = ti_te
        ex["tti_pred"] = rerun_p(P_te_int, ti_te).argmax(1) if len(ti_te) else np.zeros(0, int)
        abl_ctl = tuple(np.mean(actl, 0)) if actl else (np.nan, np.nan)
        # sufficiency: only the cited cues kept
        Zs = Zin.copy()
        for i in crow:
            others = [j for j in range(len(ui)) if j not in cites[i]]
            Zs[i, others] = zmean[others]
        suf = float((rerun_z(Zs, crow).argmax(1) == pred[crow]).mean()) if len(crow) else np.nan
        # test-time intervention with annotations (VAL for the choice, TEST reported)
        tti = lambda Pm, rows: float((rerun_p(Pm, rows).argmax(1) == y[rows]).mean()) if len(rows) else np.nan
        tti_cbm = lambda Pm, rows: float(((inp(Pm)[rows] @ cbm["Wc"] + cbm["b"]).argmax(1) == y[rows]).mean()) if len(rows) else np.nan
        cs = Counter()
        for i in ti_te:
            for j in cites[i]:
                cs[ann_te.get((ids[i], usable[j]), "N")] += 1
        r = {"name": name, "l2c": l2c, "l2r": l2r, "val": vacc, "test": acc(F, te), "s600": acc(F, s600),
             "f1": B8.macro_f1(y[te], pred[te], K), "cbm_val": acc(Ec, va), "cbm_test": acc(Ec, te),
             "agree_test": float(agree[te].mean()), "acc_agree": float(correct[te & agree].mean()) if (te & agree).any() else np.nan,
             "acc_disagree": float(correct[te & ~agree].mean()) if (te & ~agree).any() else np.nan,
             "cbm_acc_when_agree": float((Ec.argmax(1) == y)[te & agree].mean()) if (te & agree).any() else np.nan,
             "tti_val_before": float(correct[ti_va].mean()) if len(ti_va) else np.nan, "tti_val_after": tti(P_va_int, ti_va),
             "tti_test_before": float(correct[ti_te].mean()) if len(ti_te) else np.nan, "tti_test_after": tti(P_te_int, ti_te),
             "tti_cbm_before": float((Ec.argmax(1) == y)[ti_te].mean()) if len(ti_te) else np.nan, "tti_cbm_after": tti_cbm(P_te_int, ti_te),
             "del_flip": del_flip, "del_ctl": ctl_flip, "n_match": len(mrow), "abl": abl, "abl_ctl": abl_ctl, "n_cited": len(crow),
             "suf": suf, "cites": cs, "e_top_class": (lambda c_: (CL[c_.argmax()], float(c_.max() / c_.sum())))(np.bincount(E[te].argmax(1), minlength=K)), "per_class": [float(correct[te & (y == k)].mean()) for k in range(K)]}
        r["curve"] = curve
        r["choice"] = np.nanmean([r["val"], r["tti_val_after"]]) if len(ti_va) >= 30 else r["val"]
        r["_"] = (E, R, F, Pf, pred, correct, agree, C, cites, Ec)
        ex["Wc"], ex["bE"], ex["hard"] = Wc, M["b"], hard
        r["_ex"] = ex
        return r

    if a.only_mode:
        short = {"soft": "soft", "hard": "hard"}
        short.update({f"ia{int(p_ * 100)}": f"intervention-aware {int(p_ * 100)}%" for p_ in a.pi})
        if a.only_mode not in short:
            raise SystemExit(f"--only-mode must be one of {list(short)}")
        modes = {short[a.only_mode]: modes[short[a.only_mode]]}
    res = [evaluate(n, h, p) for n, (h, p) in modes.items()]
    ch = max(res, key=lambda r: r["choice"])
    E, R, F, Pf, pred, correct, agree, C, cites, Ec = ch["_"]
    print(f"chosen on VAL: {ch['name']}")

    # ------------------------------------------------------------------ abstention (chosen mode; weights on VAL)
    contra = ((C < 0) & present & np.isin(np.arange(len(ui)), cit_idx)[None, :]).sum(1)
    pmax = Pf.max(1)
    grid_w = (0.0, 0.1, 0.25, 0.5)
    bw = min(((al, be) for al in grid_w for be in grid_w),
             key=lambda t: aurc((pmax - t[0] * (~agree) - t[1] * contra)[va], correct[va]))
    score = pmax - bw[0] * (~agree) - bw[1] * contra
    ab = {"weights": bw, "aurc_conf": aurc(pmax[te], correct[te]), "aurc_comb": aurc(score[te], correct[te])}
    for cov in (0.9, 0.8, 0.7):
        ab[f"acc@{cov}"] = acc_at(score[te], correct[te], cov)[0]
        ab[f"acc_conf@{cov}"] = acc_at(pmax[te], correct[te], cov)[0]
    hard_ids = set()
    if a.hard and Path(a.hard).exists():
        hard_ids = {r["crop_id"] for r in csv.DictReader(open(a.hard, encoding="utf-8"))}
    if hard_ids:
        hm = np.isin(ids[tei], list(hard_ids))
        for cov in (0.9, 0.8):
            kept = np.zeros(len(tei), bool)
            kept[acc_at(score[te], correct[te], cov)[1]] = True
            ab[f"hard_abstained@{cov}"] = float((~kept[hm]).mean()) if hm.any() else float("nan")
        ab["n_hard"] = int(hm.sum())
        ab["hard_agree"] = float(agree[te][hm].mean()) if hm.any() else float("nan")

    # leakage (mode-independent) and pre-registered H-A
    ui_t = [CUES.index(q) for q in usable_t]
    lk = {}
    if ui_t and (tr & has_t).sum() > 50 and (te & has_t).sum():
        def cueonly(Pm, cols, rows_tr, rows_te):
            mu_, sd_ = Pm[rows_tr][:, cols].mean(0), Pm[rows_tr][:, cols].std(0) + 1e-6
            Zt = (Pm[:, cols] - mu_) / sd_
            ww = wcls[rows_tr] / wcls[rows_tr].sum()
            mdl = fit_routed(Zt[rows_tr], None, y[rows_tr], ww, K, 1e-3, None)
            return float(((Zt[rows_te] @ mdl["Wc"] + mdl["b"]).argmax(1) == y[rows_te]).mean())
        rt, rte = tr & has_t, te & has_t
        common = sorted(set(ui_t) & set(ui))
        lk = {"cues": [CUES[j] for j in common], "n_test": int(rte.sum()), "teacher": cueonly(PT, common, rt, rte),
              "distilled": cueonly(PS, common, rt, rte), "distilled_hard": cueonly(np.round(PS), common, rt, rte),
              "teacher_hard": cueonly(np.round(PT), common, rt, rte)}
    ore, bulk = CL.index("ore carrier"), CL.index("bulk cargo carrier")
    ha = {}
    if "L1" in usable:
        j = usable.index("L1")
        mm = te & np.isin(pred, [ore, bulk])
        ha = {"n": int(mm.sum()), "consistent": float(((present[:, j]) == (pred == ore))[mm].mean())}

    # ------------------------------------------------------------------ report
    pct = lambda v: "-" if v != v else f"{v:.1%}"
    L = ["# FIDES v3: intervention-aware evidence route, matched faithfulness tests, evidence tiers", "",
         ("**Annotation-free variant:** cue truth = the 16-pass yes/no teacher (P(yes) >= 0.5); 'annotated' below means "
          "'with teacher answers'; intervention = distilled cues replaced by the teacher's answers. " if a.no_ann else "") +
         f"Routing: **{a.routing}**. Split {a.split}: train {tr.sum()}, val {va.sum()}, test {te.sum()} crops (600-sample {s600.sum()}); "
         f"annotated val crops {len(ti_va)}, annotated test crops {len(ti_te)}. Every choice on training CV or VAL.", "",
         f"Cue heads: **{ck}**, ridge {cal} (CV r with the teacher {best[2]:.3f}). Usable cues ({len(usable)}): {' '.join(usable)}; "
         f"citable ({len(citable)}): {' '.join(citable)}. Not usable: " +
         (", ".join(f"{q} ({note_s[q]})" for q in CUES if q not in usable) or "none") + ".",
         f"Residual features: **{rname}** (VAL). Repair only: val {pct(rep[rname][0])}, test {pct(acc(Frep, te))}, "
         f"600 {pct(acc(Frep, s600))}.", "",
         "## 1 Evidence-route training modes", "",
         "Soft = calibrated cue probabilities; hard = 0/1 cues; intervention-aware = soft, with each cue replaced by its 0/1 value "
         f"with probability pi at every training step. Mode chosen on VAL by mean(VAL accuracy, VAL accuracy after annotation "
         f"intervention){' ' if len(ti_va) >= 30 else ' - too few annotated VAL crops, VAL accuracy only'}.", "",
         "| Mode | cue-only test | residual l2 | Val | Test | 600 | Macro-F1 | evidence = answer | VAL interv. before -> after | TEST interv. before -> after | cue-only TEST interv. |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in res:
        mk = " **(chosen)**" if r is ch else ""
        L.append(f"| {r['name']}{mk} | {pct(r['cbm_test'])} | {r['l2r']} | {pct(r['val'])} | {pct(r['test'])} | {pct(r['s600'])} | "
                 f"{r['f1']:.3f} | {pct(r['agree_test'])} | {pct(r['tti_val_before'])} -> {pct(r['tti_val_after'])} | "
                 f"{pct(r['tti_test_before'])} -> {pct(r['tti_test_after'])} | {pct(r['tti_cbm_before'])} -> {pct(r['tti_cbm_after'])} |")
    L += ["", f"{n_rep} test cue answers replaced by annotations (P -> 1, A -> 0; N kept).", "",
          "## 2 Faithfulness (test split)", "",
          "Deletion: flip the cited cues vs flip as many non-cited PRESENT cues (only crops that have enough of them). "
          "Mean ablation: cited cues set to their training mean vs as many random non-cited cues. Each cell: answer changes / drop in P(answer).", "",
          "| Mode | deletion: cited | deletion: matched control | crops | ablation: cited | ablation: control | crops | sufficiency | citations supported / hallucinated |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in res:
        n_ = sum(r["cites"].values())
        L.append(f"| {r['name']} | {pct(r['del_flip'][0])} / {r['del_flip'][1]:.3f} | {pct(r['del_ctl'][0])} / {r['del_ctl'][1]:.3f} | {r['n_match']} | "
                 f"{pct(r['abl'][0])} / {r['abl'][1]:.3f} | {pct(r['abl_ctl'][0])} / {r['abl_ctl'][1]:.3f} | {r['n_cited']} | {pct(r['suf'])} | "
                 f"{(r['cites']['P'] / n_ if n_ else float('nan')):.0%} / {(r['cites']['A'] / n_ if n_ else float('nan')):.0%} ({n_}) |")
    L += ["", "## 3 Evidence tiers (test)", "",
          "Tier A = the evidence route alone gives the final answer; tier B = the residual overrules it.", "",
          "| Mode | tier A share | tier A accuracy | tier B accuracy | evidence route's most frequent class (share of test) |", "| --- | --- | --- | --- | --- |"]
    for r in res:
        L.append(f"| {r['name']} | {pct(r['agree_test'])} | {pct(r['acc_agree'])} | {pct(r['acc_disagree'])} | {r['e_top_class'][0]} ({pct(r['e_top_class'][1])}) |")
    L += ["", f"## 3b Accuracy vs evidence dial ({ch['name']}; residual penalty, test)", "",
          "| residual l2 | Val | Test | 600 | tier A share | tier A acc | tier B acc | intervention before -> after |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c_ in ch["curve"]:
        mk = " **(op)**" if c_["l2r"] == ch["l2r"] else ""
        L.append(f"| {c_['l2r']}{mk} | {pct(c_['val'])} | {pct(c_['test'])} | {pct(c_['s600'])} | {pct(c_['tierA_share'])} | "
                 f"{pct(c_['tierA_acc'])} | {pct(c_['tierB_acc'])} | {pct(c_['tti_before'])} -> {pct(c_['tti_after'])} |")
    b_, c_ = int(((pred == y) & (Frep.argmax(1) != y) & te).sum()), int(((pred != y) & (Frep.argmax(1) == y) & te).sum())
    L += ["", f"## 4 Chosen mode: {ch['name']}", "",
          f"McNemar on test vs repair only: {b_} / {c_}, p = {B8.mcnemar_exact(b_, c_):.2g}.",
          "Per-class recall (test): " + ", ".join(f"{CL[k]} {pct(v)}" for k, v in enumerate(ch["per_class"])), "",
          f"Abstention score = confidence - {bw[0]} x (tier B) - {bw[1]} x (present citable cues against the answer); weights on VAL.", "",
          "| | AURC | acc @ 90% | acc @ 80% | acc @ 70% |", "| --- | --- | --- | --- | --- |",
          f"| confidence only | {ab['aurc_conf']:.3f} | {pct(ab['acc_conf@0.9'])} | {pct(ab['acc_conf@0.8'])} | {pct(ab['acc_conf@0.7'])} |",
          f"| combined | {ab['aurc_comb']:.3f} | {pct(ab['acc@0.9'])} | {pct(ab['acc@0.8'])} | {pct(ab['acc@0.7'])} |"]
    if hard_ids:
        L.append(f"\nHard crops (Step 19, {ab['n_hard']}): tier A {pct(ab['hard_agree'])}; abstained at 90% coverage "
                 f"{pct(ab['hard_abstained@0.9'])}, at 80% {pct(ab['hard_abstained@0.8'])}.")
    if lk:
        L.append(f"\nLeakage check (cue-only, {lk['n_test']} test crops with teacher answers): teacher {pct(lk['teacher'])}, "
                 f"distilled {pct(lk['distilled'])}, distilled 0/1 {pct(lk['distilled_hard'])}.")
    if ha:
        L.append(f"Pre-registered H-A among ore/bulk answers ({ha['n']}): heap cue agrees with the answer {pct(ha['consistent'])}.")
    (out / "evidence_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    clean = lambda r: {k: v for k, v in r.items() if k not in ("_", "_ex")}
    summ = {"split": a.split, "routing": a.routing, "no_ann": bool(a.no_ann), "cue_layer": ck, "ridge": cal, "usable": usable, "citable": citable, "residual": rname,
            "chosen": ch["name"], "op_l2r": ch["l2r"],
            "op": {"val": ch["val"], "test": ch["test"], "s600": ch["s600"], "agree_test": ch["agree_test"]},
            "best_val": {"test": ch["test"]}, "repair_only_test": acc(Frep, te), "cbm_only_test": ch["cbm_test"],
            "deletion_flip": ch["del_flip"][0], "deletion_flip_control": ch["del_ctl"][0], "ablation": ch["abl"][0],
            "ablation_control": ch["abl_ctl"][0], "sufficiency": ch["suf"],
            "tier_a_acc": ch["acc_agree"], "tier_b_acc": ch["acc_disagree"],
            "tti": {"routed_before": ch["tti_test_before"], "routed_after": ch["tti_test_after"]},
            "citations": {k: ch["cites"][k] for k in "PAN"}, "abstention": ab, "leakage": lk, "H-A": ha,
            "curve": ch["curve"], "modes": [clean(r) for r in res], "binary_teacher": bool(a.binary_teacher),
            "per_cue": {q: {"annotations_calibration": note_s.get(q), "auroc_train": auc_s.get(q),
                            "auroc_test": te_auc(SL, j)[0], "n_test_P_A": list(te_auc(SL, j)[1:]),
                            "distill_r_cv": best[3][j], "usable": q in usable, "citable": q in citable}
                        for j, q in enumerate(CUES)}}
    if a.cal_train_only:
        summ["cal_train_only"] = True
    (out / "evidence_summary.json").write_text(json.dumps(summ, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)),
                                               encoding="utf-8")
    with open(out / "evidence_per_crop.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["crop_id", "split", "label", "answer", "p_answer", "evidence_route", "tier", "abstain_score", "cited"] + usable)
        for i in range(N):
            wr.writerow([ids[i], sp[i], CL[y[i]], CL[pred[i]], f"{Pf[i, pred[i]]:.3f}", CL[E[i].argmax()], "A" if agree[i] else "B",
                         f"{score[i]:.3f}", " ".join(usable[j] for j in cites[i])] + [f"{PS[i, u]:.2f}" for u in ui])
    # paired per-crop outcomes for significance tests (Step 30); a separate file so that readers of
    # evidence_per_crop.csv (Steps 24, 25, 27, 28) are unchanged
    ex = ch["_ex"]
    col = {k: {} for k in ("del_changed", "del_ctl", "abl_changed", "abl_ctl", "tti_answer")}
    for i, v, c_ in zip(ex["del_rows"], ex["del_changed"], ex["del_ctl"]):
        col["del_changed"][i], col["del_ctl"][i] = int(v), f"{c_:.3f}"
    for i, v, c_ in zip(ex["abl_rows"], ex["abl_changed"], ex["abl_ctl"]):
        col["abl_changed"][i], col["abl_ctl"][i] = int(v), f"{c_:.3f}"
    for i, v in zip(ex["tti_rows"], ex["tti_pred"]):
        col["tti_answer"][i] = CL[v]
    with open(out / "evidence_per_crop_extra.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["crop_id", "split", "label", "answer", "repair_answer", "cue_only_answer", "confidence", "tier",
                     "del_changed", "del_ctl", "abl_changed", "abl_ctl", "tti_answer"])
        for i in range(N):
            wr.writerow([ids[i], sp[i], CL[y[i]], CL[pred[i]], CL[Frep[i].argmax()], CL[Ec[i].argmax()], f"{pmax[i]:.4f}",
                         "A" if agree[i] else "B"] + [col[k].get(i, "") for k in ("del_changed", "del_ctl", "abl_changed", "abl_ctl", "tti_answer")])
    np.savez(out / "cue_heads.npz", layer=ck, W=Wd, b=bd, cues=np.array(CUES), usable=np.array(usable),
             citable=np.array(citable), calib=np.array([cal_s.get(q, (np.nan, np.nan)) for q in CUES]),
             mu_p=mu_p, sd_p=sd_p, residual=rname, res_layers=np.array(rl), mode=ch["name"])
    if a.dump_decision:                                          # for Step 42 (citation and correction audit)
        tk = sorted(ann_te)
        np.savez(out / "decision_dump.npz", ids=ids, split=sp, y=y, classes=np.array(CL), usable=np.array(usable),
                 citable=np.array(citable), P=PS[:, ui], mu_p=mu_p, sd_p=sd_p, Wc=ex["Wc"], bE=ex["bE"],
                 hard=np.array(bool(ex["hard"])), E=E, R=R, pred=pred, ti_te=ti_te,
                 cites=np.array([" ".join(usable[j] for j in c_) for c_ in cites]),
                 ann_crop=np.array([k[0] for k in tk]), ann_cue=np.array([k[1] for k in tk]),
                 ann_val=np.array([ann_te[k] for k in tk]))
        print(f"wrote {out / 'decision_dump.npz'}")
    print(f"wrote {out / 'evidence_report.md'}")


if __name__ == "__main__":
    main()
