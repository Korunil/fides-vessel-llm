#!/usr/bin/env python
"""
Count the capture blocks of the images left out of the campaign design.
An image is left out if it appears in no list (train/val/test) of any campaign hold-out.
Usage (from the repository folder):  python scripts\\count_untimed_blocks.py
"""
import csv
import glob
from collections import Counter
from pathlib import Path

seq = {r["img_id"]: r["sequence"] for r in csv.DictReader(open(r"data\splits\block\groups.csv", encoding="utf-8"))}
used = set()
for d in glob.glob(r"data\splits\campaign\hold_*"):
    for f in Path(d).glob("*.txt"):
        used |= set(f.read_text().split())

out = [i for i in seq if i not in used]
blocks = Counter(seq[i] for i in out)
full = Counter(seq.values())
print(f"images in groups.csv: {len(seq)}; in some campaign list: {len(used & set(seq))}; left out: {len(out)}")
big = [b for b, n in blocks.items() if n > 800]
for b in big:
    print(f"spanning block {b}: {blocks[b]} images left out (block size {full[b]})")
rest = {b: n for b, n in blocks.items() if b not in big}
print(f"other left-out images: {sum(rest.values())} in {len(rest)} blocks")
print(f"  whole block left out: {sum(1 for b, n in rest.items() if n == full[b])} of {len(rest)}")
print(f"  block sizes: {sorted(rest.values(), reverse=True)}")
