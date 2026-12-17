#!/usr/bin/env python
"""FIDES - Step 20b: DINOv2-giant embedding file for an alternative crop folder (CPU, seconds).

Step 20 'extract' writes giant_224.npz (crop ids and CLS embeddings). Step 22 reads an array aligned to
crop_index.csv. This step writes that array, emb_giant_224_cls.npy, into the same folder: rows in crop_index.csv
order, L2-normalised, float16.

Usage (from D:\\FIDES):
  python scripts\\20b_giant_npy.py --leak D:\\FIDES\\outputs\\leakage --dir D:\\FIDES\\outputs\\dino_jitter10
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage", help="folder with crop_index.csv (Step 01)")
    ap.add_argument("--dir", required=True, help="folder with giant_224.npz (Step 20 extract)")
    a = ap.parse_args()
    ids = [r["crop_id"] for r in csv.DictReader(open(Path(a.leak) / "crop_index.csv", encoding="utf-8"))]
    row = {c: i for i, c in enumerate(ids)}
    d = np.load(Path(a.dir) / "giant_224.npz")
    X = np.zeros((len(ids), d["cls"].shape[1]), np.float32)
    X[[row[c] for c in d["crop_id"]]] = d["cls"].astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    np.save(Path(a.dir) / "emb_giant_224_cls.npy", X.astype(np.float16))
    print(a.dir, X.shape)


if __name__ == "__main__":
    main()
