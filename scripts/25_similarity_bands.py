#!/usr/bin/env python
"""
FIDES - Step 25: recurring vessels across the clean split (CPU, numpy + PIL)
============================================================================
The clean split keeps near-in-time frames together (60 s blocks), but the same vessel can come back at another
time and fall into both train and test (identity groups were tried in Step 02 and dropped: they chained different
vessels). This step measures how much that matters, without identity labels:
  - for every test crop, the highest DINOv2 similarity to any train/val crop ("seen" crops);
  - test accuracy per similarity band (1-NN and, with --per-crop, FIDES from Step 22);
  - accuracy on the "novel-appearance" subsets (max similarity below 0.90 / 0.85 / 0.80), also macro-recall;
  - a montage of test/seen pairs per band (seed 0) to see by eye from which band on pairs are the same vessel.
Usage (from D:\\FIDES):
  python scripts\\25_similarity_bands.py --out D:\\FIDES\\outputs\\recurring ^
      --splits D:\\FIDES\\data\\splits_F_t60\\clean\\seed0 ... seed4 ^
      --per-crop D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3_dial_fish\\evidence_per_crop.csv ... (same order)
"""
import argparse
import csv
from pathlib import Path

import numpy as np

BANDS = [(0.95, 1.01), (0.90, 0.95), (0.85, 0.90), (0.80, 0.85), (-1.0, 0.80)]
CUTS = (0.90, 0.85, 0.80)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--emb", default=None, help="default <leak>/crop_embeddings.npy (DINOv2-B)")
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--per-crop", nargs="*", default=[], help="Step 22 evidence_per_crop.csv, one per split, same order")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--pairs", type=int, default=6, help="montage pairs per band")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")))
    ids = np.array([r["crop_id"] for r in rows])
    img = np.array([r["img_id"] for r in rows])
    cls = np.array([r["cls"] for r in rows])
    E = np.load(a.emb or Path(a.leak, "crop_embeddings.npy")).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    classes = sorted(set(cls))
    L = ["# Recurring vessels: test accuracy by similarity to the nearest seen (train + val) crop", "",
         "Similarity = DINOv2-B cosine. Clean split guarantees no seen frame within 60 s; a high similarity therefore "
         "means a recurring (or look-alike) vessel at another time.", ""]
    agg = []
    for si, sd in enumerate(a.splits):
        sp = {}
        for s in ("train", "val", "test"):
            for i in Path(sd, f"{s}.txt").read_text().split():
                sp[i] = s
        part = np.array([sp.get(i, "") for i in img])
        te, seen = np.where(part == "test")[0], np.where((part == "train") | (part == "val"))[0]
        ms, nn = np.zeros(len(te)), np.zeros(len(te), int)
        for s in range(0, len(te), 1024):
            S = E[te[s:s + 1024]] @ E[seen].T
            nn[s:s + 1024] = S.argmax(1)
            ms[s:s + 1024] = S.max(1)
        nn1 = cls[seen[nn]] == cls[te]
        fe = None
        if si < len(a.per_crop) and Path(a.per_crop[si]).exists():
            pc = {r["crop_id"]: r for r in csv.DictReader(open(a.per_crop[si], encoding="utf-8"))}
            fe = np.array([pc[c]["answer"] == pc[c]["label"] if c in pc else np.nan for c in ids[te]], float)
        name = Path(sd).name
        L += [f"## {name}", "", "| Max similarity to a seen crop | share of test | 1-NN acc | FIDES acc |", "| --- | --- | --- | --- |"]
        res = {"split": name}
        for lo, hi in BANDS:
            m = (ms >= lo) & (ms < hi)
            lab = f"{lo:.2f}-{min(hi, 1):.2f}" if lo > 0 else f"< {hi:.2f}"
            L.append(f"| {lab} | {m.mean():.1%} | {nn1[m].mean() if m.any() else float('nan'):.1%} | "
                     f"{np.nanmean(fe[m]) if fe is not None and m.any() else float('nan'):.1%} |")
        L += ["", "| Subset | share of test | 1-NN acc | FIDES acc | FIDES macro-recall |", "| --- | --- | --- | --- | --- |"]
        for t in (None,) + CUTS:
            m = np.ones(len(te), bool) if t is None else ms < t
            mr = float("nan")
            if fe is not None and m.any():
                mr = np.nanmean([np.nanmean(fe[m & (cls[te] == c)]) for c in classes if (m & (cls[te] == c)).any()])
            acc = np.nanmean(fe[m]) if fe is not None and m.any() else float("nan")
            L.append(f"| {'all test' if t is None else f'max sim < {t:.2f}'} | {m.mean():.1%} | {nn1[m].mean():.1%} | {acc:.1%} | {mr:.1%} |")
            res[f"all" if t is None else f"lt{t}"] = (float(m.mean()), float(nn1[m].mean()), float(acc), float(mr))
        cls_share = {c: float(((ms >= 0.90) & (cls[te] == c)).sum() / max(1, (cls[te] == c).sum())) for c in classes}
        L += ["", "Share of each class's test crops with a seen crop at similarity >= 0.90: " +
              ", ".join(f"{c} {v:.0%}" for c, v in cls_share.items()), ""]
        agg.append(res)
        if si == 0:
            montage(a, out, ids, cls, img, te, seen, nn, ms)
    if len(agg) > 1:
        L += ["## Over splits (mean)", "", "| Subset | share | 1-NN acc | FIDES acc | FIDES macro-recall |", "| --- | --- | --- | --- | --- |"]
        for k in ["all"] + [f"lt{t}" for t in CUTS]:
            v = np.array([r[k] for r in agg])
            L.append(f"| {k} | {v[:, 0].mean():.1%} | {v[:, 1].mean():.1%} | {np.nanmean(v[:, 2]):.1%} | {np.nanmean(v[:, 3]):.1%} |")
    L += ["", "Montage (seed 0): montage_bands.jpg - decide by eye from which band on pairs show the SAME vessel."]
    (out / "recurring_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def montage(a, out, ids, cls, img, te, seen, nn, ms):
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(0)
    tw, th, lab = 260, 150, 18
    picks = []
    for lo, hi in BANDS:
        m = np.where((ms >= lo) & (ms < hi))[0]
        for k in rng.choice(m, min(a.pairs, len(m)), replace=False) if len(m) else []:
            picks.append((lo, k))
    W, H = 2 * tw + 10, max(1, len(picks)) * (th + lab + 6)
    cv = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(cv)
    y = 0
    for lo, k in picks:
        i, j = te[k], seen[nn[k]]
        d.text((4, y + 2), f"sim {ms[k]:.3f} | test {img[i]} ({cls[i]}) | seen {img[j]} ({cls[j]})", fill="black")
        for c_, cid in enumerate((ids[i], ids[j])):
            p = Path(a.crops, f"{cid}.jpg")
            if p.exists():
                im = Image.open(p).convert("RGB")
                im.thumbnail((tw, th))
                cv.paste(im, (c_ * (tw + 10), y + lab))
        y += th + lab + 6
    cv.save(out / "montage_bands.jpg", quality=88)


if __name__ == "__main__":
    main()
