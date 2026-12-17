#!/usr/bin/env python
"""
FIDES - Step 08: matched, crop-by-crop comparison of the VLM against frozen-feature baselines
==============================================================================================

Baselines (frozen DINOv2 crop embeddings from step 01, never fine-tuned):
  probe : class-weighted softmax regression, trained on train, weight decay chosen on val
          (same procedure and seed as step 02, so its full-test accuracy should reproduce
          the seed-0 row of results_per_seed.csv)
  1-NN  : nearest train+val crop by cosine similarity (same as step 02's nn1_acc)

Both are scored on exactly the crops the VLM answered (the 05 JSONL files), and every
crop is put in one of four cells per VLM run: both right / VLM only / baseline only /
both wrong. An exact McNemar test on the two off-diagonal cells says whether the
accuracy gap is larger than chance.

Outputs (in --out):
  compare_report.md       matched accuracy + macro-F1, agreement tables per class, McNemar
  compare_per_crop.csv    one row per crop: truth, probe, 1-NN, each VLM run
  baseline_only_<run>.jpg crops the probe got right and the VLM got wrong (first 48)

Usage (from D:\\FIDES):
  python scripts\\08_compare_baseline.py --out D:\\FIDES\\outputs\\compare ^
      --runs D:\\FIDES\\outputs\\finetune\\plain_ft_qwen3b_merged.jsonl ^
             D:\\FIDES\\outputs\\finetune\\cue_ft_qwen3b_merged.jsonl ^
             D:\\FIDES\\outputs\\zeroshot\\plain_Qwen2.5-VL-3B-Instruct.jsonl ^
             D:\\FIDES\\outputs\\zeroshot\\cue_Qwen2.5-VL-3B-Instruct.jsonl
Pure numpy + PIL (no torch).
"""
import argparse
import csv
import importlib.util
import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np


def load05(scripts_dir):
    spec = importlib.util.spec_from_file_location("zs05", Path(scripts_dir) / "05_zeroshot_vlm.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def macro_f1(y, p, k):
    f1s = []
    for c in range(k):
        tp = ((p == c) & (y == c)).sum()
        fp = ((p == c) & (y != c)).sum()
        fn = ((p != c) & (y == c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f1s))


def probe_predict(C, y, split_of, k, seed, epochs=400, lr=1e-2):
    """Step 02's linear probe, returning a prediction for every crop."""
    P, wd = probe_proba(C, y, split_of, k, seed, epochs, lr)
    return P.argmax(1), wd


def probe_proba(C, y, split_of, k, seed, epochs=400, lr=1e-2):
    """Step 02's linear probe, returning class probabilities for every crop."""
    rng = np.random.default_rng(seed)
    m = {s: split_of == s for s in ("train", "val")}
    Xtr, Ytr, Xva, Yva = C[m["train"]].astype(np.float64), y[m["train"]], C[m["val"]].astype(np.float64), y[m["val"]]
    n, d = Xtr.shape
    counts = np.maximum(np.bincount(Ytr, minlength=k), 1).astype(np.float64)
    sw = (counts.sum() / (k * counts))[Ytr]
    sw = sw / sw.sum()
    onehot = np.eye(k)[Ytr]
    best = (-1.0, None, None)
    for wd in (0.0, 1e-4, 1e-3, 1e-2):
        W = rng.normal(scale=1.0 / np.sqrt(d), size=(d, k))
        b = np.zeros(k)
        mW, vW, mb, vb = np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b)
        for ep in range(1, epochs + 1):
            Z = Xtr @ W + b
            Z -= Z.max(1, keepdims=True)
            P = np.exp(Z)
            P /= P.sum(1, keepdims=True)
            G = (P - onehot) * sw[:, None]
            gW = Xtr.T @ G + wd * W
            gb = G.sum(0)
            for p, g, mm, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                mm *= 0.9
                mm += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                p -= lr * (mm / (1 - 0.9 ** ep)) / (np.sqrt(v / (1 - 0.999 ** ep)) + 1e-8)
            if ep % 20 == 0:
                f1 = macro_f1(Yva, (Xva @ W + b).argmax(1), k)
                if f1 > best[0]:
                    best = (f1, (W.copy(), b.copy()), wd)
    W, b = best[1]
    Z = C.astype(np.float64) @ W + b
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True), best[2]


def nn1_predict(C, y, split_of):
    q = split_of == "test"
    r = (split_of == "train") | (split_of == "val")
    pred = np.full(len(y), -1)
    j = (C[q] @ C[r].T).argmax(1)
    pred[q] = y[r][j]
    return pred


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value; b, c = discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def run_name(path):
    p = Path(path)
    return f"{p.parent.name}/{p.stem}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="05-format JSONL files (plain and/or cue)")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--probe-seed", type=int, default=0, help="step 02 used the split seed")
    ap.add_argument("--sheet-max", type=int, default=48)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Z = load05(a.scripts)
    CL = Z.CLASSES

    # ---- baselines on the whole split ----
    crops = list(csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")))
    C = np.load(Path(a.leak, "crop_embeddings.npy")).astype(np.float32)
    assert len(C) == len(crops), "crop_index / embedding length mismatch"
    split = {}
    for s in ("train", "val", "test"):
        for i in Path(a.split, f"{s}.txt").read_text().split():
            split[i] = s
    split_of = np.array([split.get(r["img_id"], "") for r in crops])
    classes = sorted({r["cls"] for r in crops})          # step 02's class order
    y = np.array([classes.index(r["cls"]) for r in crops])
    k = len(classes)
    print("Training linear probe (as in step 02) ...")
    p_probe, wd = probe_predict(C, y, split_of, k, a.probe_seed)
    p_nn = nn1_predict(C, y, split_of)
    t = split_of == "test"
    full = {"probe": float((p_probe[t] == y[t]).mean()), "nn": float((p_nn[t] == y[t]).mean()),
            "probe_f1": macro_f1(y[t], p_probe[t], k), "nn_f1": macro_f1(y[t], p_nn[t], k)}
    print(f"  full test ({t.sum()} crops): probe {full['probe']:.1%} (macro-F1 {full['probe_f1']:.3f}, wd {wd}), "
          f"1-NN {full['nn']:.1%}  <- should match results_per_seed.csv seed {a.probe_seed}")
    row = {r["crop_id"]: i for i, r in enumerate(crops)}

    # ---- VLM runs ----
    runs = {}
    for path in a.runs:
        mode = "cue" if Path(path).stem.startswith("cue") else "plain"
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        pred = {}
        for r in recs:
            r.update(Z.parse(mode, r.get("raw", "")))
            pred[r["crop_id"]] = r["label"] if r["label"] in CL + [Z.UNDET] else "unparsed"
        runs[run_name(path)] = pred
    ids = sorted(set.intersection(*(set(p) for p in runs.values())))
    for name, p in runs.items():
        if len(p) != len(ids):
            print(f"  note: {name} has {len(p)} crops; comparison uses the {len(ids)} common to all runs")
    bad = [c for c in ids if c not in row or split_of[row[c]] != "test"]
    if bad:
        raise SystemExit(f"{len(bad)} VLM crops are not test crops of this split (e.g. {bad[0]}); check --split.")
    gt = {c: crops[row[c]]["cls"] for c in ids}
    base = {"probe": {c: classes[p_probe[row[c]]] for c in ids},
            "1-NN": {c: classes[p_nn[row[c]]] for c in ids}}

    def acc_f1(pred):
        yy = np.array([CL.index(gt[c]) for c in ids])
        pp = np.array([CL.index(pred[c]) if pred[c] in CL else -1 for c in ids])
        return float((yy == pp).mean()), macro_f1(yy, pp, len(CL))

    # ---- report ----
    L = ["# Matched comparison: VLM vs frozen DINOv2 baselines", "",
         f"Split: {a.split}. Crops compared: {len(ids)} (the test crops every VLM run answered).",
         f"Baselines on the full test set ({int(t.sum())} crops): probe {full['probe']:.1%} "
         f"(macro-F1 {full['probe_f1']:.3f}), 1-NN {full['nn']:.1%} (macro-F1 {full['nn_f1']:.3f}).", "",
         "## Accuracy on the same crops", "", "| Model | Accuracy | Macro-F1 |", "| --- | --- | --- |"]
    for name, p in list(base.items()) + list(runs.items()):
        ac, f1 = acc_f1(p)
        L.append(f"| {name} | {ac:.1%} | {f1:.3f} |")

    L += ["", "## Recall per class on the same crops", "",
          "| Class | n | " + " | ".join(list(base) + list(runs)) + " |", "|" + " --- |" * (2 + len(base) + len(runs))]
    for c in CL:
        sub = [i for i in ids if gt[i] == c]
        cells = [f"{sum(p[i] == c for i in sub) / max(1, len(sub)):.0%}" for p in list(base.values()) + list(runs.values())]
        L.append(f"| {c} | {len(sub)} | " + " | ".join(cells) + " |")

    for bname, bp in base.items():
        L += ["", f"## Crop-by-crop agreement with the {bname}", "",
              "Cells: both right / VLM only right / baseline only right / both wrong. "
              "McNemar exact test on the two middle cells.", ""]
        for name, p in runs.items():
            L += [f"### {name}", "", "| Class | both | VLM only | baseline only | both wrong |", "| --- | --- | --- | --- | --- |"]
            tot = Counter()
            for c in CL + [None]:
                sub = [i for i in ids if c is None or gt[i] == c]
                cnt = Counter((p[i] == gt[i], bp[i] == gt[i]) for i in sub)
                cell = [cnt[(True, True)], cnt[(True, False)], cnt[(False, True)], cnt[(False, False)]]
                if c is None:
                    tot = cell
                    continue
                L.append(f"| {c} | " + " | ".join(map(str, cell)) + " |")
            L.append(f"| **all** | " + " | ".join(f"**{v}**" for v in tot) + " |")
            L += ["", f"McNemar: VLM only {tot[1]} vs baseline only {tot[2]}, "
                      f"exact p = {mcnemar_exact(tot[1], tot[2]):.2g}.", ""]
            if bname == "probe":
                conf = Counter((gt[i], p[i]) for i in ids if bp[i] == gt[i] and p[i] != gt[i])
                L.append("Where the probe was right and the VLM wrong, the VLM said: " +
                         "; ".join(f"{g} -> {v} ({n})" for (g, v), n in conf.most_common(8)) + ".")
                L.append("")

    (out / "compare_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(out / "compare_per_crop.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["crop_id", "img_id", "truth", "probe", "nn1"] + list(runs))
        for i in ids:
            w.writerow([i, crops[row[i]]["img_id"], gt[i], base["probe"][i], base["1-NN"][i]] + [p[i] for p in runs.values()])

    # ---- contact sheets: probe right, VLM wrong ----
    try:
        from PIL import Image, ImageDraw
        for name, p in runs.items():
            sel = [i for i in ids if base["probe"][i] == gt[i] and p[i] != gt[i]][: a.sheet_max]
            if not sel:
                continue
            cw, ch, cols = 300, 200, 4
            nrow = (len(sel) + cols - 1) // cols
            sheet = Image.new("RGB", (cols * (cw + 8), nrow * (ch + 34)), "white")
            d = ImageDraw.Draw(sheet)
            for j, i in enumerate(sel):
                x, yy = (j % cols) * (cw + 8), (j // cols) * (ch + 34)
                im = Image.open(Path(a.crops, f"{i}.jpg")).convert("RGB")
                im.thumbnail((cw, ch))
                sheet.paste(im, (x, yy + 32))
                d.text((x + 2, yy + 2), f"{i}  truth: {gt[i]}", fill="black")
                d.text((x + 2, yy + 16), f"VLM: {p[i]}", fill="firebrick")
            sheet.save(out / f"baseline_only_{name.replace('/', '_')}.jpg", quality=90)
    except Exception as e:  # sheets are a convenience; never fail the report on them
        print(f"  contact sheets skipped: {e}")

    print("\n".join(L))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
