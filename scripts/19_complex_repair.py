#!/usr/bin/env python
"""
FIDES - Step 19: does a more complex readout repair beat the linear one? + where is the ceiling? (CPU only)
=========================================================================================================
Repairs are added to the model's own class scores (Step 16), as in Step 17, so each one can be applied in
generation the same way (Step 18). Compared on the same split:
  linear   on one hidden feature (= Step 16/17 G5)
  MLP      one or two hidden layers (ReLU, dropout-free, weight decay, early stopping on VAL)
  on       one feature (last_L24, img_L04) or several concatenated (img_L04 + last_L16 + last_L24; all 16 saved)
Hidden size, weight decay and epochs are chosen on VAL; accuracy is reported on TRAIN / VAL / TEST to show
over-fitting and the val -> test shift.
Ceiling analysis: test crops that the DINOv2 probe, the linear repair AND the best complex repair all get wrong
-> per-class counts, confusion, and a list of these crops (hard_crops.csv).

Usage (from D:\\FIDES):
  python scripts\\19_complex_repair.py --out D:\\FIDES\\outputs\\readout_qwen3vl2b\\complex ^
      --readout D:\\FIDES\\outputs\\readout_qwen3vl2b --layers D:\\FIDES\\outputs\\layers_qwen3vl2b
"""
import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def train_mlp(X, off, y, w, Xv, offv, yv, K, hidden, wd, depth, epochs=300, lr=1e-3, seed=0, eval_every=10):
    """logits = off + MLP(X); full-batch Adam; returns the epoch with the best VAL accuracy."""
    rng = np.random.default_rng(seed)
    dims = [X.shape[1]] + [hidden] * depth + [K]
    Ws = [rng.normal(scale=np.sqrt(2.0 / dims[i]), size=(dims[i], dims[i + 1])) for i in range(len(dims) - 1)]
    Ws[-1] *= 0.01
    bs = [np.zeros(d) for d in dims[1:]]
    params = Ws + bs
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    Y = np.eye(K)[y]

    def forward(A, keep=False):
        acts = [A]
        for i in range(len(Ws)):
            A = A @ Ws[i] + bs[i]
            if i < len(Ws) - 1:
                A = np.maximum(A, 0)
            acts.append(A)
        return (A, acts) if keep else A

    best = (-1, None, 0)
    for ep in range(1, epochs + 1):
        out, acts = forward(X, True)
        Zl = off + out
        Zl = Zl - Zl.max(1, keepdims=True)
        P = np.exp(Zl)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) * w[:, None]
        gW, gb = [None] * len(Ws), [None] * len(Ws)
        for i in range(len(Ws) - 1, -1, -1):
            gW[i] = acts[i].T @ G + wd * Ws[i]
            gb[i] = G.sum(0)
            if i > 0:
                G = (G @ Ws[i].T) * (acts[i] > 0)
        for j, (p, g) in enumerate(zip(params, gW + gb)):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            p -= lr * (m[j] / (1 - 0.9 ** ep)) / (np.sqrt(v[j] / (1 - 0.999 ** ep)) + 1e-8)
        if ep % eval_every == 0:
            acc = ((offv + forward(Xv)).argmax(1) == yv).mean()
            if acc > best[0]:
                best = (acc, [p.copy() for p in params], ep)
    snap = best[1]
    nW = len(Ws)

    def predict(A, o):
        for i in range(nW):
            A = A @ snap[i] + snap[nW + i]
            if i < nW - 1:
                A = np.maximum(A, 0)
        return o + A
    return predict, best[0], best[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--readout", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="smaller grid")
    ap.add_argument("--dino", nargs="*", help="DINOv2 arrays aligned to crop_index.csv, fused into the repair")
    ap.add_argument("--sets", nargs="*", help="only feature sets whose name contains one of these strings")
    ap.add_argument("--tag", default="", help="suffix for the report / hard-crop file names")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Z = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    R = load(Path(a.scripts) / "16_readout.py", "ro16")
    B = load(Path(a.scripts) / "08_compare_baseline.py", "cmp08")
    CL, K = Z.CLASSES, len(Z.CLASSES)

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
    cnt = np.bincount(y[tr], minlength=K).astype(float)
    w = (cnt.sum() / (K * cnt))[y]
    w = w / w[tr].sum()

    lay = [np.load(f) for f in sorted(Path(a.layers, "chunks").glob("chunk_*.npz"))]
    pos = {c: i for i, c in enumerate(np.concatenate([p["crop_id"] for p in lay]))}
    order = np.array([pos[c] for c in ids])
    allkeys = [k for k in lay[0].files if k != "crop_id"]

    def feat(keys):
        blocks = []
        for k in keys:
            if k.startswith("DINO:"):
                blocks.append(dino_arrays[k[5:]])
                continue
            X = np.concatenate([p[k] for p in lay]).astype(np.float64)[order]
            X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)
            blocks.append(X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6))
        return np.hstack(blocks)

    sets = {"last_L24": ["last_L24"], "img_L04": ["img_L04"],
            "img_L04 + last_L16 + last_L24": ["img_L04", "last_L16", "last_L24"], "all 16 features": allkeys}
    sets = {n: k for n, k in sets.items() if all(x in allkeys for x in k)}
    # DINOv2 arrays aligned to crop_index.csv (Step 20 emb_*.npy, or the Step-01 crop_embeddings.npy)
    allc_ids = [r["crop_id"] for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8"))]
    ci = {c: i for i, c in enumerate(allc_ids)}
    dino_arrays = {}
    for dpath in a.dino or []:
        D = np.load(dpath).astype(np.float64)[[ci[c] for c in ids]]
        D = (D - D[tr].mean(0)) / (D[tr].std(0) + 1e-6)
        dino_arrays[Path(dpath).stem] = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-6)
    for dn in dino_arrays:
        sets[f"last_L24 + DINOv2 {dn}"] = ["last_L24", "DINO:" + dn]
        sets[f"img_L04 + last_L16 + last_L24 + DINOv2 {dn}"] = ["img_L04", "last_L16", "last_L24", "DINO:" + dn]
        sets[f"DINOv2 {dn} alone"] = ["DINO:" + dn]
    if a.sets:
        sets = {n: k for n, k in sets.items() if any(s_ in n for s_ in a.sets)}
    acc = lambda Zl, m: (Zl[m].argmax(1) == y[m]).mean()
    rows, preds = [], {}
    grid_h = (256,) if a.quick else (256, 1024)
    grid_wd = (1e-3,) if a.quick else (1e-4, 1e-3, 1e-2)
    for name, keys in sets.items():
        X = feat(keys)
        print(f"features: {name} ({X.shape[1]} dims)")
        best_lin = None
        for l2 in (1e-4, 1e-3, 1e-2):
            f = R.fit_linear(X[tr], OFF[tr], y[tr], K, l2, w[tr])
            Zl = f(X, OFF)
            if best_lin is None or acc(Zl, va) > best_lin[0]:
                best_lin = (acc(Zl, va), Zl, f"l2 {l2}")
        rows.append((f"linear | {name}", X.shape[1] * K + K, acc(best_lin[1], tr), best_lin[0], acc(best_lin[1], te),
                     acc(best_lin[1], s600), best_lin[2]))
        preds[f"linear | {name}"] = best_lin[1].argmax(1)
        Xm = X
        if X.shape[1] > 4096:                              # keep MLPs tractable on CPU: PCA (fit on train) to 1024 dims
            mu_ = X[tr].mean(0)
            _, _, Vt = np.linalg.svd(X[tr] - mu_, full_matrices=False)
            Xm = (X - mu_) @ Vt[:1024].T
            Xm /= Xm[tr].std() + 1e-9
            print(f"  MLP input reduced by PCA to {Xm.shape[1]} dims")
        X = Xm
        for depth in (1, 2):
            best = None
            for h in (grid_h if depth == 1 else grid_h[:1]):
                for wd in grid_wd:
                    f, vacc, ep = train_mlp(X[tr], OFF[tr], y[tr], w[tr], X[va], OFF[va], y[va], K, h, wd, depth)
                    if best is None or vacc > best[0]:
                        best = (vacc, f(X, OFF), f"hidden {h}, wd {wd}, epochs {ep}" + (", PCA 1024" if X.shape[1] == 1024 and len(keys) > 2 else ""),
                                X.shape[1] * h + h + (h * h + h) * (depth - 1) + h * K + K)
                    print(f"  MLP depth {depth} h {h} wd {wd}: val {vacc:.1%}")
            nm = f"MLP {depth} layer{'s' if depth > 1 else ''} | {name}"
            rows.append((nm, best[3], acc(best[1], tr), best[0], acc(best[1], te), acc(best[1], s600), best[2]))
            preds[nm] = best[1].argmax(1)

    # DINOv2 probe for the ceiling analysis
    E = np.load(Path(a.leak, "crop_embeddings.npy")).astype(np.float32)
    allc = list(csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")))
    rowi = {r["crop_id"]: i for i, r in enumerate(allc)}
    cls02 = sorted(CL)
    so = np.array([split.get(r["img_id"], "") for r in allc])
    Pp, _ = B.probe_proba(E, np.array([cls02.index(r["cls"]) for r in allc]), so, K, a.probe_seed)
    dino = Pp[[rowi[c] for c in ids]][:, [cls02.index(c) for c in CL]].argmax(1)

    L = ["# More complex readout repairs, and the ceiling", "",
         f"Split {a.split}: train {tr.sum()}, val {va.sum()}, test {te.sum()} crops. All repairs are added to the model's own "
         "class scores; every choice (hidden size, weight decay, epochs, l2) on VAL.", "",
         "| Repair | Parameters | Train | Val | Test | Test macro-F1 | 600-crop | Chosen |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    L.append(f"| DINOv2 probe (reference, no model scores) | - | {(dino[tr] == y[tr]).mean():.1%} | {(dino[va] == y[va]).mean():.1%} | "
             f"{(dino[te] == y[te]).mean():.1%} | {B.macro_f1(y[te], dino[te], K):.3f} | {(dino[s600] == y[s600]).mean():.1%} | - |")
    for r in rows:
        L.append(f"| {r[0]} | {r[1]:,} | {r[2]:.1%} | {r[3]:.1%} | {r[4]:.1%} | {B.macro_f1(y[te], preds[r[0]][te], K):.3f} | {r[5]:.1%} | {r[6]} |")
    best_name = max(rows, key=lambda r: r[3])[0]
    lin = preds["linear | last_L24"] if "linear | last_L24" in preds else preds[rows[0][0]]
    bp = preds[best_name]
    pa, pb = bp == y, lin == y
    b_, c_ = int((pa & ~pb & te).sum()), int((pb & ~pa & te).sum())
    L += ["", f"Best on VAL: **{best_name}**. McNemar vs linear last_L24 on the test split: only best right {b_}, "
              f"only linear right {c_}, exact p = {B.mcnemar_exact(b_, c_):.2g}."]

    hard = te & (dino != y) & (lin != y) & (bp != y)
    any_right = te & ((dino == y) | (lin == y) | (bp == y))
    L += ["", "## Ceiling: test crops that DINOv2, the linear repair and the best repair ALL get wrong", "",
          f"{hard.sum()} of {te.sum()} test crops ({hard.mean() / te.mean():.1%}); at least one of the three right: "
          f"{any_right.sum() / te.sum():.1%} (oracle).", "",
          "| True class | test crops | all three wrong | share | what they say (majority of the three) |",
          "| --- | --- | --- | --- | --- |"]
    for k in range(K):
        m = te & (y == k)
        hk = hard & (y == k)
        votes = Counter()
        for i in np.where(hk)[0]:
            votes[Counter([dino[i], lin[i], bp[i]]).most_common(1)[0][0]] += 1
        L.append(f"| {CL[k]} | {m.sum()} | {hk.sum()} | {hk.sum() / max(1, m.sum()):.0%} | " +
                 ", ".join(f"{CL[j]} {n}" for j, n in votes.most_common(3)) + " |")
    agree = hard & (dino == lin) & (lin == bp)
    L.append(f"\nOf the hard crops, {agree.sum()} ({agree.sum() / max(1, hard.sum()):.0%}) get the SAME wrong class from all three "
             "models - prime candidates for label review.")
    with open(out / f"hard_crops{a.tag}.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["crop_id", "img_id", "label", "dinov2", "linear_repair", "best_repair", "all_agree"])
        for i in np.where(hard)[0]:
            wr.writerow([ids[i], crops[ids[i]]["img_id"], CL[y[i]], CL[dino[i]], CL[lin[i]], CL[bp[i]], int(agree[i])])
    (out / f"complex_report{a.tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
