#!/usr/bin/env python
"""
FIDES - Step 04: cue pilot for hypotheses H-A (ore vs bulk) and H-B' (fishing boats)
===================================================================================

  sample : draws a blind, stratified pilot from the TRAIN split (seed 0) and writes
           pilot_sheet.jpg (numbered crops, no class shown), pilot_cues.csv (to fill)
           and pilot_key.csv (hidden class labels; do not open while annotating).
  analyze: reads the filled pilot_cues.csv + pilot_key.csv and tests H-A and H-B
           against the pre-registered criteria; writes pilot_report.md.

Cue values: P = present, A = absent (relevant part visible, cue not there),
            N = not visible (occluded, too small, outside crop). Leave nothing blank.

Usage (from D:\\FIDES):
  python scripts\\04_pilot.py sample  --crops D:\\FIDES\\data\\crops --leak D:\\FIDES\\outputs\\leakage --split D:\\FIDES\\data\\splits_F_t60\\clean\\seed0 --out D:\\FIDES\\annotations\\pilot
  python scripts\\04_pilot.py analyze --out D:\\FIDES\\annotations\\pilot
Pure csv + PIL.
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

CUES = ["L1", "G3", "C3", "C4", "F1", "F2", "H4", "S2", "C1", "C2"]
CUE_HELP = {
    "L1": "visible bulk cargo heap (sand/coal/ore in or above hold)",
    "G3": "self-unloading boom or conveyor",
    "C3": "hatch covers fitted",
    "C4": "open hold (no hatch covers, hold or coaming exposed)",
    "F1": "fishing gear (gantry/A-frame, net drum, outriggers, trawl booms)",
    "F2": "lamp racks (rows of large lamps on frames)",
    "H4": "small craft (short hull vs other vessels/shore)",
    "S2": "wheelhouse forward or midship on a short hull",
    "C1": "containers on board",
    "C2": "containers stowed in regular bays across the cargo area",
}
QUOTA = {"ore carrier": 50, "bulk cargo carrier": 50, "fishing boat": 40,
         "general cargo ship": 10, "container ship": 10, "passenger ship": 10}
SHORT = {"ore carrier": "OC", "bulk cargo carrier": "BC", "fishing boat": "FB",
         "general cargo ship": "GC", "container ship": "CS", "passenger ship": "PS"}


def sample(a):
    train = set()
    for sp in a.from_splits:   # never 'test'
        if sp == "test":
            raise SystemExit("Pilot samples must not come from test.")
        train |= set(Path(a.split, f"{sp}.txt").read_text().split())
    exclude = set()
    for k in a.exclude or []:
        exclude |= {r["crop_id"] for r in csv.DictReader(open(k, encoding="utf-8"))}
    blocks = {}
    gpath = Path(a.split).parents[1] / "groups.csv"
    if gpath.exists():
        blocks = {r["img_id"]: r["sequence"] for r in csv.DictReader(open(gpath, encoding="utf-8"))}
    rows = [r for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8"))
            if r["img_id"] in train and int(r["area"]) >= a.min_area and r["crop_id"] not in exclude]
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    picked, per_block = [], defaultdict(int)
    for cls, q in QUOTA.items():
        n = 0
        for r in rows:
            b = blocks.get(r["img_id"], r["img_id"])
            if r["cls"] == cls and per_block[b] < a.per_block and n < q:
                picked.append(r)
                per_block[b] += 1
                n += 1
        if n < q:
            print(f"  note: only {n} of {q} {cls} crops available")
    rng.shuffle(picked)  # mix classes so position gives nothing away
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pilot_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pilot_id", "crop_id", "img_id", "cls"])
        for i, r in enumerate(picked, 1):
            w.writerow([f"P{i:02d}", r["crop_id"], r["img_id"], r["cls"]])
    with open(out / "pilot_cues.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pilot_id"] + CUES + ["comment"])
        for i in range(1, len(picked) + 1):
            w.writerow([f"P{i:02d}"] + [""] * (len(CUES) + 1))
    (out / "cue_legend.txt").write_text("\n".join(f"{c}: {CUE_HELP[c]}" for c in CUES) +
                                        "\n\nValues: P present / A absent / N not visible\n", encoding="utf-8")
    # contact sheet, 4 per row, crops scaled to fit 360x240
    cw, ch, cols = 360, 240, 4
    nrow = (len(picked) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (cw + 8), nrow * (ch + 22)), "white")
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(picked):
        x, y = (i % cols) * (cw + 8), (i // cols) * (ch + 22)
        im = Image.open(Path(a.crops, f"{r['crop_id']}.jpg")).convert("RGB")
        im.thumbnail((cw, ch))
        sheet.paste(im, (x, y + 20))
        d.text((x + 2, y + 4), f"P{i + 1:02d}", fill="black")
    sheet.save(out / "pilot_sheet.jpg", quality=92)
    counts = defaultdict(int)
    for r in picked:
        counts[r["cls"]] += 1
    print(f"Sampled {len(picked)} crops: {dict(counts)} -> {out}")


def analyze(a):
    out = Path(a.out)
    key = {r["pilot_id"]: SHORT[r["cls"]] for r in csv.DictReader(open(out / "pilot_key.csv", encoding="utf-8"))}
    cues = {r["pilot_id"]: {c: (r[c] or "").strip().upper() for c in CUES}
            for r in csv.DictReader(open(out / "pilot_cues.csv", encoding="utf-8-sig"))}
    bad = [(p, c, v) for p, cv in cues.items() for c, v in cv.items() if v not in ("P", "A", "N")]
    if bad:
        raise SystemExit(f"{len(bad)} cells not P/A/N, e.g. {bad[:5]}")
    L = []
    # ---- H-A: L1 alone separates OC from BC ----
    ob = [p for p in cues if key[p] in ("OC", "BC")]
    vis = [p for p in ob if cues[p]["L1"] in ("P", "A")]
    correct = sum((cues[p]["L1"] == "P") == (key[p] == "OC") for p in vis)
    acc = correct / len(vis) if vis else 0
    L += ["# FIDES cue pilot report", "",
          f"Crops: {len(cues)} ({', '.join(f'{k} {list(key.values()).count(k)}' for k in SHORT.values())})", "",
          "## H-A: visible bulk heap (L1) separates ore from bulk carriers", "",
          "Pre-registered criterion: accuracy >= 80% on OC/BC crops where L1 is visible.", "",
          "| Class | n | L1 present | L1 absent | L1 not visible | G3 present | C3 present | C4 present |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k in ("OC", "BC"):
        ps = [p for p in ob if key[p] == k]
        f = lambda c, v: sum(cues[p][c] == v for p in ps)
        L.append(f"| {k} | {len(ps)} | {f('L1','P')} | {f('L1','A')} | {f('L1','N')} | {f('G3','P')} | "
                 f"{f('C3','P')} | {f('C4','P')} |")
    L += ["", f"Rule 'L1 present -> OC, absent -> BC': {correct}/{len(vis)} = {acc:.0%} "
              f"(coverage {len(vis)}/{len(ob)} OC/BC crops). **H-A {'SUPPORTED' if acc >= 0.8 else 'NOT supported'}.**", ""]
    # ---- H-B: second fishing route ----
    # H-B' (pre-registered after pilot 1): small craft with no cargo-space cue; S2 dropped
    route = lambda p: (cues[p]["H4"] == "P"
                       and all(cues[p][c] != "P" for c in ("C1", "C2", "C3", "C4")))
    fb = [p for p in cues if key[p] == "FB"]
    oth = [p for p in cues if key[p] != "FB"]
    gear = sum(cues[p]["F1"] == "P" or cues[p]["F2"] == "P" for p in fb)
    cov = sum(route(p) for p in fb) / len(fb) if fb else 0
    either = sum(route(p) or cues[p]["F1"] == "P" or cues[p]["F2"] == "P" for p in fb) / len(fb) if fb else 0
    fp = sum(route(p) for p in oth) / len(oth) if oth else 0
    fired = [f"{p} ({key[p]})" for p in oth if route(p)]
    L += ["## H-B': second fishing-boat route (H4 + no cargo-space cue C1-C4)", "",
          "Pre-registered criteria: route covers >= 70% of fishing boats AND fires on <= 10% of other classes.", "",
          f"- Fishing boats with F1 or F2 visible: {gear}/{len(fb)} ({gear / max(1, len(fb)):.0%})",
          f"- Route coverage of fishing boats: {cov:.0%}; with F1/F2 route combined: {either:.0%}",
          f"- Route fires on other classes: {fp:.0%} ({', '.join(fired) or 'none'})",
          f"- **H-B' {'SUPPORTED' if cov >= 0.7 and fp <= 0.1 else 'NOT supported'}.**", "",
          "## Not-visible rate per cue (all crops)", "",
          "| " + " | ".join(CUES) + " |", "|" + " --- |" * len(CUES),
          "| " + " | ".join(f"{sum(cues[p][c] == 'N' for p in cues) / len(cues):.0%}" for c in CUES) + " |"]
    (out / "pilot_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L).replace("≥", ">="))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("sample", "analyze"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--crops")
    ap.add_argument("--leak")
    ap.add_argument("--split")
    ap.add_argument("--min-area", type=int, default=20000, help="skip crops smaller than this (px^2)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--per-block", type=int, default=3, help="max crops per temporal block")
    ap.add_argument("--from-splits", nargs="+", default=["train", "val"])
    ap.add_argument("--exclude", nargs="*", help="pilot_key.csv files whose crops must not be resampled")
    a = ap.parse_args()
    sample(a) if a.mode == "sample" else analyze(a)
