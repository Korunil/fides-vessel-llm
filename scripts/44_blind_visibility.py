#!/usr/bin/env python
"""
FIDES - Step 44: visibility of cited cues in the blind review (CPU, csv)
=========================================================================
The blind sheets (Step 27) show image-cue pairs drawn in hidden strata; the rater marks each image yes, no or
cannot tell. This step scores the pairs whose cue FIDES cites for that vessel in the given per-crop file:

  supported (YES) / not supported (NO) / cannot tell, visibility among decidable pairs with its Wilson 95% CI,
  the citation-weighted visibility (each cue weighted by how often it is cited on the test split), a per-cue table,
  and the agreement of the hand annotations with the blind review on pairs judged by both (Cohen's kappa).

Usage (from D:\\FIDES):
  python scripts\\44_blind_visibility.py --gold D:\\FIDES\\data\\blind_check\\gold2 --ann D:\\FIDES\\data\\annotations\\test300 ^
      --per-crop D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3\\evidence_per_crop.csv --out D:\\FIDES\\outputs\\audit42
"""
import argparse
import csv
import importlib.util
import math
import re
from collections import Counter
from pathlib import Path


def nums(s):
    out = set()
    for tok in re.split(r"[,\s;]+", (s or "").strip()):
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", tok)
        if m:
            out |= set(range(int(m.group(1)), int(m.group(2)) + 1))
        elif tok.isdigit():
            out.add(int(tok))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def kappa(a1, a2):
    n = len(a1)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a1, a2)) / n
    pe = sum((a1.count(c) / n) * (a2.count(c) / n) for c in set(a1) | set(a2))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", required=True, help="folder with gold2_key.csv and gold2_filled.csv")
    ap.add_argument("--per-crop", required=True, help="Step 22 evidence_per_crop.csv of the seed-0 run")
    ap.add_argument("--ann", nargs="*", default=[], help="test annotation folder(s), for the agreement check")
    ap.add_argument("--scripts", default=str(Path(__file__).resolve().parent), help="folder with 05_zeroshot_vlm.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = Path(a.gold)
    key = [k for k in csv.DictReader(open(g / "gold2_key.csv", encoding="utf-8")) if k["task"] == "cue"]
    form = {int(r["page"]): (nums(r.get("yes_numbers")), nums(r.get("cant_tell_numbers")))
            for r in csv.DictReader(open(g / "gold2_filled.csv", encoding="utf-8-sig"))}
    for k in key:
        y, c = form.get(int(k["page"]), (set(), set()))
        k["human"] = "?" if int(k["number"]) in c else ("Y" if int(k["number"]) in y else "N")
    rows = [r for r in csv.DictReader(open(a.per_crop, encoding="utf-8")) if r["split"] == "test"]
    cited = {r["crop_id"]: set(r["cited"].split()) for r in rows}
    counts = Counter(q for r in rows for q in r["cited"].split())
    pairs = [k for k in key if k["cue"] in cited.get(k["crop_id"], set())]

    c = Counter(k["human"] for k in pairs)
    p, lo, hi = wilson(c["Y"], c["Y"] + c["N"])
    wsum = wsup = 0.0
    for q in sorted({k["cue"] for k in pairs}):
        dec = [k for k in pairs if k["cue"] == q and k["human"] != "?"]
        if dec:
            wsum += counts[q]
            wsup += counts[q] * sum(k["human"] == "Y" for k in dec) / len(dec)
    w = wsup / wsum if wsum else float("nan")
    L = ["# Step 44 - blind review: visibility of the cited cues", "",
         f"Judged image-cue pairs: {len(key)}; of these, cited by FIDES for that vessel: {len(pairs)}.", "",
         "| supported / not supported / cannot tell | visibility among decidable (Wilson 95% CI) | citation-weighted |",
         "| --- | --- | --- |",
         f"| {c['Y']} / {c['N']} / {c['?']} | {100 * p:.0f}% ({100 * lo:.0f}-{100 * hi:.0f}%) | {100 * w:.0f}% |", "",
         "| Cue | supported / not supported / cannot tell |", "| --- | --- |"]
    for q in sorted({k["cue"] for k in key}):
        cq = Counter(k["human"] for k in pairs if k["cue"] == q)
        L.append(f"| {q} | {cq['Y']} / {cq['N']} / {cq['?']} |")
    if a.ann:
        spec = importlib.util.spec_from_file_location("zs05", Path(a.scripts) / "05_zeroshot_vlm.py")
        Z5 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(Z5)
        ann = {}
        for d in a.ann:
            ann.update(Z5.read_ann_folder(d)[1])
        e = [("Y" if ann[(k["crop_id"], k["cue"])] == "P" else "N", k["human"]) for k in key
             if ann.get((k["crop_id"], k["cue"])) in ("P", "A") and k["human"] != "?"]
        if e:
            L += ["", f"Hand annotations vs blind review: n = {len(e)} image-cue pairs judged by both, "
                      f"agreement {100 * sum(x == y for x, y in e) / len(e):.0f}%, "
                      f"kappa {kappa([x for x, _ in e], [y for _, y in e]):.2f}."]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "blind_visibility.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote {out / 'blind_visibility.md'}")


if __name__ == "__main__":
    main()
