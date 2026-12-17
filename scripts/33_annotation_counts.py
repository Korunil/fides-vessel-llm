#!/usr/bin/env python
"""
FIDES - Step 33: how many crops were annotated, per batch and per split (CPU, seconds; reads files only)
=======================================================================================================
For each annotation folder: crops listed, crops with at least one P/A answer, answers P / A / N, and how the
annotated crops fall into train / val / test of each clean split (seed 0-4) and the union over batches.

Usage (from D:\\FIDES):
  python scripts\\33_annotation_counts.py --out D:\\FIDES\\outputs\\annotation_counts.md
"""
import argparse
import importlib.util
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ann-root", default=r"D:\FIDES\annotations")
    ap.add_argument("--batches", nargs="+", default=["pilot", "pilot2", "train360", "val360", "test300", "fish60"])
    ap.add_argument("--clean", default=r"D:\FIDES\data\splits_F_t60\clean")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("z5", Path(a.scripts) / "05_zeroshot_vlm.py")
    Z = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Z)
    splits = {}
    for sd in sorted(Path(a.clean).glob("seed*")):
        m = {}
        for s in ("train", "val", "test"):
            for i in (sd / f"{s}.txt").read_text().split():
                m[i] = s
        splits[sd.name] = m
    seeds = list(splits)
    L = ["# Annotated crops per batch and split", "",
         "| Batch | crops listed | crops with >= 1 P/A | answers P / A / N | " + " | ".join(f"{s}: train / val / test" for s in seeds) + " |",
         "| --- | --- | --- | --- | " + " | ".join("---" for _ in seeds) + " |"]
    union = {}
    for b in a.batches:
        d = Path(a.ann_root, b)
        if not d.exists():
            L.append(f"| {b} | folder not found | | | " + " | ".join("" for _ in seeds) + " |")
            continue
        items, ann = Z.read_ann_folder(d)
        img = {it["crop_id"]: it["img_id"] for it in items}
        done = {c for (c, _), v in ann.items() if v in ("P", "A")}
        cnt = Counter(ann.values())
        for c in done:
            union[c] = img[c]
        per = []
        for s in seeds:
            k = Counter(splits[s].get(img[c], "none") for c in done)
            per.append(f"{k['train']} / {k['val']} / {k['test']}")
        L.append(f"| {b} | {len(items)} | {len(done)} | {cnt['P']} / {cnt['A']} / {cnt['N']} | " + " | ".join(per) + " |")
    per = []
    for s in seeds:
        k = Counter(splits[s].get(i, "none") for i in union.values())
        per.append(f"{k['train']} / {k['val']} / {k['test']}")
    L.append(f"| **all batches (distinct crops)** | | {len(union)} | | " + " | ".join(per) + " |")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
