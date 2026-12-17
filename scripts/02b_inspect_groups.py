#!/usr/bin/env python
"""
FIDES - Step 02b: visual check of temporal blocks (or identity groups)
============================================================================

--level clean  (default): for one class, the largest Clean temporal blocks; one row
               per block with crops spread evenly over the block. Use this to verify
               and describe what blocks contain (Data section, block verification).
--level identity: the largest identity groups, one row per Clean block merged
               into each group (kept for completeness; the identity split is not used).

Usage (from D:\\FIDES):
    python scripts\\02b_inspect_groups.py --split-dir D:\\FIDES\\data\\splits_A_id92 ^
        --leak D:\\FIDES\\outputs\\leakage --crops D:\\FIDES\\data\\crops ^
        --cls "container ship" --top 3

Output: <split-dir>\\inspect_<class>.jpg  and a printed table of group composition.
Pure PIL + csv (no numpy/torch).
"""
import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


def numeric_id(s):
    m = re.findall(r"\d+", s)
    return int(m[-1]) if m else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True, type=Path)
    ap.add_argument("--leak", required=True, type=Path)
    ap.add_argument("--crops", required=True, type=Path)
    ap.add_argument("--cls", default="container ship")
    ap.add_argument("--level", choices=("clean", "identity"), default="clean")
    ap.add_argument("--top", type=int, default=5, help="largest blocks (clean) or groups (identity) to show")
    ap.add_argument("--max-seq", type=int, default=6, help="max Clean sequences shown per group")
    ap.add_argument("--per-seq", type=int, default=5, help="crops shown per row")
    ap.add_argument("--thumb", type=int, nargs=2, default=(240, 120))
    a = ap.parse_args()

    groups = {r["img_id"]: (r["sequence"], r["identity_group"])
              for r in csv.DictReader(open(a.split_dir / "groups.csv", encoding="utf-8"))}
    crops = [r for r in csv.DictReader(open(a.leak / "crop_index.csv", encoding="utf-8"))
             if r["cls"] == a.cls]
    n = len(crops)
    if not n:
        raise SystemExit(f"No crops of class '{a.cls}'")

    by_group = defaultdict(lambda: defaultdict(list))  # group -> clean seq -> crops
    for r in crops:
        seq, gid = groups[r["img_id"]]
        if a.level == "clean":
            by_group[seq][seq].append(r)          # each block is its own group
        else:
            by_group[gid][seq].append(r)

    top = Counter({g: sum(len(v) for v in s.values()) for g, s in by_group.items()}).most_common(a.top)

    rows = []
    print(f"Class '{a.cls}': {n} crops\n")
    for gid, cnt in top:
        seqs = sorted(by_group[gid].items(), key=lambda kv: -len(kv[1]))
        name = "Block" if a.level == "clean" else "Identity group"
        print(f"{name} {gid}: {cnt} crops ({cnt / n:.1%}), {len(seqs)} clean block(s)")
        for seq, rs in seqs:
            ids = sorted(numeric_id(r["img_id"]) for r in rs)
            print(f"    seq {seq:>5s}: {len(rs):4d} crops ({len(rs) / n:5.1%})  image IDs {ids[0]:06d}-{ids[-1]:06d}")
        for seq, rs in seqs[: a.max_seq]:
            rs = sorted(rs, key=lambda r: numeric_id(r["img_id"]))
            k = min(a.per_seq, len(rs))
            pick = [rs[round(i * (len(rs) - 1) / max(k - 1, 1))] for i in range(k)]
            tag = f"block {seq}" if a.level == "clean" else f"identity {gid} | block {seq}"
            ids = [numeric_id(r["img_id"]) for r in rs]
            rows.append((f"{tag} | {len(rs)} crops | images {min(ids):06d}-{max(ids):06d}", pick))
        print()

    tw, th = a.thumb
    lab = 16
    W = a.per_seq * (tw + 6)
    H = len(rows) * (th + lab + 8)
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    y = 0
    prev_gid = None
    for label, pick in rows:
        gid = label.split("|")[0]
        if prev_gid is not None and gid != prev_gid:
            d.line([(0, y - 4), (W, y - 4)], fill="crimson", width=3)
        prev_gid = gid
        d.text((4, y + 1), label, fill="black")
        for j, r in enumerate(pick):
            p = a.crops / f"{r['crop_id']}.jpg"
            if p.exists():
                im = Image.open(p).convert("RGB")
                im.thumbnail((tw, th))
                canvas.paste(im, (j * (tw + 6), y + lab))
            d.text((j * (tw + 6) + 2, y + lab + th - 12), r["img_id"], fill="yellow")
        y += th + lab + 8
    out = a.split_dir / f"inspect_{a.level}_{a.cls.replace(' ', '_')}.jpg"
    canvas.save(out, quality=90)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
