#!/usr/bin/env python
"""
FIDES - Step 51: the trained baselines on every split, with per-vessel answers (CPU, numpy)
==========================================================================================
For each split folder (train.txt, val.txt, test.txt): the same probes as Steps 02/08/11/20 (train split, weight decay
chosen on validation) and 1-NN, on the test vessels of that split:
  nn1_dinov2_base     1-nearest neighbour on DINOv2-base (training and validation crops searched)
  probe_dinov2_base   linear probe on DINOv2-base (crop_embeddings.npy)
  probe_dinov2_giant  linear probe on DINOv2-giant CLS (emb_giant_224_cls.npy), L2-normalised
  probe_llm           linear probe on the Qwen3-VL-2B hidden state (--layer-key, default last_L16), z-scored on the
                      training crops and L2-normalised as in Step 11
Writes preds_<name>.csv (crop_id, img_id, label, one column per model; test vessels only) and prints test accuracy.
A split whose preds file exists is skipped (restartable). Used by Step 52.

Usage (from D:\\FIDES):
  python scripts\\51_split_baselines.py --out D:\\FIDES\\outputs\\audit\\baselines ^
      --split "official=D:\\FIDES\\data\\SeaShips7000\\SeaShips29\\ImageSets\\Main" ^
      --split "seed0=D:\\FIDES\\data\\splits_F_t60\\clean\\seed0" ... ^
      --leak D:\\FIDES\\outputs\\leakage --layers D:\\FIDES\\outputs\\layers_qwen3vl2b ^
      --giant D:\\FIDES\\outputs\\dino_variants\\emb_giant_224_cls.npy
"""
import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np

MODELS = ("nn1_dinov2_base", "probe_dinov2_base", "probe_dinov2_giant", "probe_llm")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", action="append", required=True, help='"name=split folder"')
    ap.add_argument("--leak", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--layer-key", default="last_L16")
    ap.add_argument("--giant", required=True)
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--probe-seed", type=int, default=0)
    a = ap.parse_args()
    B = load(Path(a.scripts) / "08_compare_baseline.py", "cmp08")
    crops = list(csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")))
    row = {r["crop_id"]: i for i, r in enumerate(crops)}
    classes = sorted({r["cls"] for r in crops})
    y = np.array([classes.index(r["cls"]) for r in crops])
    K = len(classes)
    N = len(crops)

    E = np.load(Path(a.leak, "crop_embeddings.npy")).astype(np.float32)
    G = np.load(a.giant).astype(np.float32)
    if len(E) != N or len(G) != N:
        raise SystemExit(f"embeddings not aligned to crop_index.csv ({len(E)}, {len(G)} rows vs {N} crops)")
    have_E = np.linalg.norm(E, axis=1) > 0
    gn = np.linalg.norm(G, axis=1)
    have_G = gn > 0
    G = G / (gn[:, None] + 1e-8)
    parts = [np.load(f) for f in sorted(Path(a.layers, "chunks").glob("chunk_*.npz"))]
    if not parts:
        raise SystemExit(f"no chunks in {a.layers}")
    if a.layer_key not in parts[0].files:
        raise SystemExit(f"{a.layer_key} not in the layer chunks ({parts[0].files[:6]} ...)")
    Hraw = np.zeros((N, parts[0][a.layer_key].shape[1]), np.float32)
    have_H = np.zeros(N, bool)
    for p in parts:
        rr = [row[c] for c in p["crop_id"]]
        Hraw[rr] = p[a.layer_key].astype(np.float32)
        have_H[rr] = True
    print(f"{N} crops; DINOv2-base {have_E.sum()}, giant {have_G.sum()}, hidden state {have_H.sum()}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in a.split:
        name, d = s.split("=", 1)
        f = out / f"preds_{name}.csv"
        if f.exists():
            print(f"{name}: {f.name} exists, skipped")
            continue
        part = {}
        for k in ("train", "val", "test"):
            for i in Path(d, f"{k}.txt").read_text().split():
                part[i] = k
        so = np.array([part.get(r["img_id"], "") for r in crops])
        te = so == "test"
        if not te.any():
            raise SystemExit(f"{name}: no test crops in {d}")
        pred = {}
        so_E = np.where(have_E, so, "")
        pred["nn1_dinov2_base"] = B.nn1_predict(E, y, so_E)
        pred["probe_dinov2_base"] = B.probe_proba(E, y, so_E, K, a.probe_seed)[0].argmax(1)
        pred["probe_dinov2_giant"] = B.probe_proba(G, y, np.where(have_G, so, ""), K, a.probe_seed)[0].argmax(1)
        so_H = np.where(have_H, so, "")
        tr = so_H == "train"
        X = (Hraw - Hraw[tr].mean(0)) / (Hraw[tr].std(0) + 1e-6)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
        pred["probe_llm"] = B.probe_proba(X, y, so_H, K, a.probe_seed)[0].argmax(1)
        ok = {"nn1_dinov2_base": have_E, "probe_dinov2_base": have_E, "probe_dinov2_giant": have_G, "probe_llm": have_H}
        with open(f, "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["crop_id", "img_id", "label"] + list(MODELS))
            for i in np.where(te)[0]:
                wr.writerow([crops[i]["crop_id"], crops[i]["img_id"], classes[y[i]]]
                            + [classes[pred[m][i]] if ok[m][i] and pred[m][i] >= 0 else "" for m in MODELS])
        msg = ", ".join(f"{m} {np.mean(pred[m][te & ok[m]] == y[te & ok[m]]):.1%}" for m in MODELS)
        print(f"{name}: test {te.sum()} vessels; {msg}")


if __name__ == "__main__":
    main()
