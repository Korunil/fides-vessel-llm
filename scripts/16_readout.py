#!/usr/bin/env python
"""
FIDES - Step 16: why the VLM knows the class (~82% linearly) but says it ~46% of the time -
decomposing the gap at the readout and repairing it inside the model's own output layer
==========================================================================================

  extract (GPU, torch): one forward pass per crop with the Step-05 plain prompt. At the answer position
          it stores the model's own log-probabilities for the FIRST token of every class name (several
          spellings: 'ore', 'Ore', ' ore', ...) and of 'undetermined', plus the model's top-1 token.
          Restartable chunks of 500 crops.
  analyze (CPU, numpy only): the gap, step by step (trained on the TRAIN split, choices on VAL, scored on TEST):
     G0  model's top-1 token (what free generation starts with)
     G1  forced choice among the 6 class names + 'undetermined'
     G2  forced choice among the 6 class names
     G3  G2 + one bias per class                         (6 parameters: a prior towards some words?)
     G4  G2 + scale and bias per class                   (12 parameters)
     G5  readout repair: G2 + linear correction from a hidden state (Step-11 features; feature and
         regularisation chosen on VAL)                    (6 x d + 6 parameters, added to the model's own logits)
     ref linear probe on the same hidden state (Step 11), without the model's own logits
  Each step answers 'how much of the gap is this?'. G5 is the minimal fix that lets the model SAY what it knows;
  a later step applies it as a logits processor during generation.

Usage (from D:\\FIDES):
  python scripts\\16_readout.py extract --out D:\\FIDES\\outputs\\readout_qwen3vl2b
  python scripts\\16_readout.py analyze --out D:\\FIDES\\outputs\\readout_qwen3vl2b --layers D:\\FIDES\\outputs\\layers_qwen3vl2b
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def all_split_crops(a):
    ids = set()
    for s in ("train", "val", "test"):
        ids |= set(Path(a.split, f"{s}.txt").read_text().split())
    return [r for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")) if r["img_id"] in ids]


def variants(name):
    v = {name, name.capitalize(), name.title(), " " + name, " " + name.capitalize(), " " + name.title()}
    return sorted(v)


# ----------------------------------------------------------------------------- extract (GPU)
def extract(a, Z):
    import torch
    from PIL import Image
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x
    out = Path(a.out)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    rows = all_split_crops(a)
    chunks = [rows[i:i + a.chunk] for i in range(0, len(rows), a.chunk)]
    todo = [k for k in range(len(chunks)) if not (out / "chunks" / f"chunk_{k:04d}.npz").exists()]
    print(f"{len(rows)} crops, {len(todo)} chunks to run")
    if not todo:
        return
    proc, model = Z.load_model(a)
    tok = getattr(proc, "tokenizer", proc)
    options = Z.CLASSES + [Z.UNDET]
    cand, owner = [], []
    for k, name in enumerate(options):
        for v in variants(name):
            t = tok.encode(v, add_special_tokens=False)[0]
            if t not in cand:
                cand.append(t)
                owner.append(k)
    shared = [t for t in set(cand) if len({owner[i] for i, c in enumerate(cand) if c == t}) > 1]
    meta = {"options": options, "token_ids": cand, "owner": owner,
            "tokens": [tok.decode([t]) for t in cand], "shared_first_tokens": shared}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("first tokens:", {options[o]: tok.decode([t]) for t, o in zip(cand, owner)})
    ids_t = torch.tensor(cand, device=a.device)
    for k in tqdm(todo, desc="chunks"):
        lps, top, ids = [], [], []
        for r in chunks[k]:
            img = Image.open(Path(a.crops, f"{r['crop_id']}.jpg")).convert("RGB")
            img.thumbnail((a.max_side, a.max_side))
            inp = Z.encode(proc, img, Z.PROMPT_PLAIN, a.device)
            with torch.no_grad():
                lg = model(**inp).logits[0, -1].float()
            lp = torch.log_softmax(lg, -1)
            lps.append(lp[ids_t].cpu().numpy())
            top.append(int(lg.argmax()))
            ids.append(r["crop_id"])
        np.savez(out / "chunks" / f"chunk_{k:04d}.npz", crop_id=np.array(ids), cand_lp=np.stack(lps), top1=np.array(top))
    # decode the top-1 tokens once, for the report
    tops = sorted({int(t) for f in (out / "chunks").glob("chunk_*.npz") for t in np.load(f)["top1"]})
    (out / "top1_tokens.json").write_text(json.dumps({str(t): tok.decode([t]) for t in tops}, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------- analyze (CPU)
def fit_linear(F, off, y, K, l2, w, iters=500, lr=0.02, scale=False):
    """logits = (a * off if scale else off) + F @ W + b ; class-weighted cross-entropy, Adam."""
    n, d = F.shape
    W = np.zeros((d, K))
    b = np.zeros(K)
    s = np.ones(K)
    params = [W, b] + ([s] if scale else [])
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    Y = np.eye(K)[y]
    for t in range(1, iters + 1):
        Zl = (off * s if scale else off) + F @ W + b
        Zl = Zl - Zl.max(1, keepdims=True)
        P = np.exp(Zl)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) * w[:, None]
        grads = [F.T @ G + l2 * W, G.sum(0)] + ([(G * off).sum(0)] if scale else [])
        for j, (p, g) in enumerate(zip(params, grads)):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            p -= lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
    f = lambda F_, off_: (off_ * s if scale else off_) + F_ @ W + b
    f.W, f.b, f.s = W, b, s
    return f


def analyze(a, Z):
    B = load(Path(a.scripts) / "08_compare_baseline.py", "cmp08")
    out = Path(a.out)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    tops = json.loads((out / "top1_tokens.json").read_text(encoding="utf-8")) if (out / "top1_tokens.json").exists() else {}
    CL = Z.CLASSES
    K = len(CL)
    owner = np.array(meta["owner"])
    parts = [np.load(f) for f in sorted((out / "chunks").glob("chunk_*.npz"))]
    ids = np.concatenate([p["crop_id"] for p in parts])
    LP = np.concatenate([p["cand_lp"] for p in parts]).astype(np.float64)
    top1 = np.concatenate([p["top1"] for p in parts])
    # class score = log-sum-exp over that class's first-token spellings
    S = np.stack([np.logaddexp.reduce(LP[:, owner == k], axis=1) for k in range(K + 1)], 1)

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

    rows = []

    def add(name, pred, params, note=""):
        rows.append((name, params, (pred[te] == y[te]).mean(), B.macro_f1(y[te], pred[te], K),
                     (pred[s600] == y[s600]).mean(), note, pred))

    # G0: top-1 token of the full vocabulary, mapped to a class if it is one of the class spellings
    tok2opt = {t: o for t, o in zip(meta["token_ids"], meta["owner"])}
    g0 = np.array([tok2opt.get(int(t), -1) for t in top1])
    g0 = np.where(g0 == K, -1, g0)
    add("G0 model's own first token (free generation)", g0, 0,
        f"first token is a class name {np.mean((g0 >= 0)[te]):.0%}, 'undetermined' "
        f"{np.mean(np.array([tok2opt.get(int(t), -1) == K for t in top1])[te]):.0%}")
    g1 = S.argmax(1)
    add("G1 forced choice: 6 classes + undetermined", np.where(g1 == K, -1, g1), 0,
        f"undetermined chosen {np.mean((g1 == K)[te]):.0%}")
    off = S[:, :K]
    add("G2 forced choice: 6 classes", off.argmax(1), 0)

    def tuned(F, scale, l2s):
        best = None
        for l2 in l2s:
            f = fit_linear(F[tr], off[tr], y[tr], K, l2, w[tr], scale=scale)
            acc = (f(F[va], off[va]).argmax(1) == y[va]).mean()
            if best is None or acc > best[0]:
                best = (acc, l2, f)
        return best

    E0 = np.zeros((len(ids), 0))
    _, _, f3 = tuned(E0, False, (0.0,))
    add("G3 + one bias per class", f3(E0, off).argmax(1), K)
    _, _, f4 = tuned(E0, True, (0.0,))
    add("G4 + scale and bias per class", f4(E0, off).argmax(1), 2 * K)

    # G5: readout repair from Step-11 hidden states
    lay = [np.load(f) for f in sorted(Path(a.layers, "chunks").glob("chunk_*.npz"))]
    lids = np.concatenate([p["crop_id"] for p in lay])
    pos = {c: i for i, c in enumerate(lids)}
    if not all(c in pos for c in ids):
        raise SystemExit("Step-11 features missing for some crops")
    order = np.array([pos[c] for c in ids])
    keys = [k for k in lay[0].files if k != "crop_id"]
    if a.keys:
        keys = [k for k in keys if k in a.keys]
    best = None
    val_scores = {}
    for k in keys:
        X = np.concatenate([p[k] for p in lay]).astype(np.float64)[order]
        X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
        acc_v, l2, f = tuned(X, False, (1e-4, 1e-3, 1e-2))
        val_scores[k] = acc_v
        print(f"  repair from {k}: val {acc_v:.1%}")
        if best is None or acc_v > best[0]:
            best = (acc_v, k, l2, f, X)
    acc_v, k5, l25, f5, X5 = best
    add(f"G5 readout repair from {k5} (chosen on val)", f5(X5, off).argmax(1), X5.shape[1] * K + K,
        f"l2 {l25}")
    Pp, _ = B.probe_proba(X5.astype(np.float32), np.array([sorted(CL).index(CL[v]) for v in y]),
                          np.where(sp == "", "", sp), K, a.probe_seed)
    perm = [sorted(CL).index(c) for c in CL]
    add(f"ref: linear probe on {k5}, no model logits", Pp[:, perm].argmax(1), X5.shape[1] * K + K)

    L = ["# Knows vs says: decomposing the gap at the readout", "",
         f"Model first-token log-probabilities at the answer position ({len(ids)} crops; train {tr.sum()}, val {va.sum()}, "
         f"test {te.sum()}). Class score = log-sum-exp over the first tokens of its spellings: " +
         ", ".join(f"{meta['options'][o]} '{t}'" for t, o in zip(meta["tokens"], meta["owner"])) + ".",
         ("Shared first tokens across options: " + str(meta["shared_first_tokens"])) if meta["shared_first_tokens"] else
         "No first token is shared between options.",
         "All fitting on TRAIN (class-weighted), every choice on VAL, scores on TEST.", "",
         "| Step | Extra parameters | Test accuracy | Macro-F1 | 600-crop accuracy | Note |", "| --- | --- | --- | --- | --- | --- |"]
    for name, params, acc, f1, a600, note, _ in rows:
        L.append(f"| {name} | {params:,} | {acc:.1%} | {f1:.3f} | {a600:.1%} | {note} |")
    L += ["", "Validation accuracy of the repair per hidden feature: " +
          ", ".join(f"{k} {v:.1%}" for k, v in sorted(val_scores.items(), key=lambda kv: (kv[0].split('_')[0], int(kv[0].split('L')[1]))))]
    L += ["", "## Recall per class (test)", "", "| Step | " + " | ".join(c.split()[0] for c in CL) + " |", "|" + " --- |" * (K + 1)]
    for name, *_, pred in rows:
        L.append(f"| {name.split(' ')[0]} | " + " | ".join(f"{(pred[te & (y == k)] == k).mean():.0%}" for k in range(K)) + " |")
    L += ["", "## What the forced choice (G2) predicts; rows = truth (test)", "",
          "| truth \\ pred | " + " | ".join(c.split()[0] for c in CL) + " |", "|" + " --- |" * (K + 1)]
    g2 = off.argmax(1)
    for k in range(K):
        L.append(f"| {CL[k]} | " + " | ".join(str(int(((y == k) & (g2 == j) & te).sum())) for j in range(K)) + " |")
    if tops:
        c = {}
        for t in top1[te]:
            c[tops.get(str(int(t)), str(t))] = c.get(tops.get(str(int(t)), str(t)), 0) + 1
        L += ["", "Most frequent first tokens on test: " +
              ", ".join(f"'{k}' {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])[:10]) + "."]
    rdir = Path(a.report_out or out)
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "readout_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (rdir / "readout_summary.json").write_text(json.dumps({"split": str(a.split), "steps": [
        {"step": r[0], "params": int(r[1]), "test": float(r[2]), "f1": float(r[3]), "s600": float(r[4])} for r in rows]},
        indent=1), encoding="utf-8")
    print("\n".join(L))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        names = [r[0].split(" ")[0] if not r[0].startswith("ref") else "probe" for r in rows]
        ax.bar(names, [r[2] for r in rows], color=["#999"] * 3 + ["#6a9fd4"] * 2 + ["#2b6cb0", "#bbb"])
        for i, r in enumerate(rows):
            ax.text(i, r[2] + 0.01, f"{r[2]:.0%}", ha="center", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Test accuracy")
        ax.set_title("From what the VLM says to what it knows", fontsize=9)
        fig.tight_layout()
        fig.savefig(rdir / "readout_gap.png", dpi=200)
    except Exception as e:
        print(f"  figure skipped: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("extract", "analyze"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", help="Step-11 output folder (analyze)")
    ap.add_argument("--report-out", help="analyze: folder for the report (default --out); one per split")
    ap.add_argument("--keys", nargs="*", help="analyze: restrict the hidden features tried for G5")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-seed", type=int, default=0)
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    a = ap.parse_args()
    Z = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    extract(a, Z) if a.action == "extract" else analyze(a, Z)


if __name__ == "__main__":
    main()
