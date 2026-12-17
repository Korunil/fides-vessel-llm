#!/usr/bin/env python
"""
FIDES - Step 06: cue ground truth on zero-shot test crops -> hallucination analysis
==================================================================================

  sample : draws 300 crops (50 per class) from those scored in Step 05 (test split),
           or, with --source train, from the TRAIN split for fine-tuning labels (never
           test; at most --per-block crops per temporal block; crops in --exclude key
           files are skipped). Writes blind sheets (pages of 60, no class shown),
           cues_todo.csv (16 cues)
           and key.csv (hidden: class + crop id). Do not open key.csv while annotating.
  analyze: joins the filled CSV with the Step-05 cue-mode answers and reports
           (1) per-cue citation check: cited cue annotated P (supported),
               A (hallucinated) or N (not verifiable);
           (2) bulk answers citing L1 and fishing answers citing F1;
           (3) H-A on test crops; (4) fishing route H-B' with the S3/S4 exclusion.

Values: P present / A absent (relevant part visible, cue not there) / N not visible.

Usage (from D:\\FIDES):
  python scripts\\06_cue_annotation.py sample  --out D:\\FIDES\\annotations\\test300
  python scripts\\06_cue_annotation.py analyze --out D:\\FIDES\\annotations\\test300
  python scripts\\06_cue_annotation.py sample  --source train --per-class 60 --out D:\\FIDES\\annotations\\train360 ^
         --exclude D:\\FIDES\\annotations\\pilot\\pilot_key.csv D:\\FIDES\\annotations\\pilot2\\pilot_key.csv
  (07_finetune.py reads train360 via --pilots ... D:\\FIDES\\annotations\\train360 once cues_filled.csv exists)
Pure csv + PIL (imports the parser of 05_zeroshot_vlm.py; no torch).
"""
import argparse
import csv
import importlib.util
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

CUES = ["H1", "H2", "H4", "S1", "S2", "S3", "S4", "G3", "G4", "C1", "C2", "C3", "C4", "L1", "F1", "F2"]
HELP = {
    "H1": "long parallel mid-body, box-like cargo hull", "H2": "LOW freeboard (P) / high (A) / unclear (N)",
    "H4": "small craft", "S1": "accommodation/bridge aft", "S2": "wheelhouse forward or midship",
    "S3": "long multi-deck superstructure", "S4": "rows of passenger windows",
    "G3": "self-unloading boom or conveyor (deployed or stowed; a crane with jib is NOT G3)",
    "G4": "cargo area visible and free of any cargo gear", "C1": "containers on board",
    "C2": "containers in regular bays across the cargo area", "C3": "hatch covers fitted",
    "C4": "open hold (no hatch covers)", "L1": "visible bulk cargo heap",
    "F1": "fishing gear (gantry, net drum, outriggers, trawl booms; lamp frames are F2)", "F2": "lamp racks",
}
CLASSES = ["ore carrier", "bulk cargo carrier", "general cargo ship", "container ship", "fishing boat", "passenger ship"]


def load05(scripts_dir):
    spec = importlib.util.spec_from_file_location("zs05", Path(scripts_dir) / "05_zeroshot_vlm.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def train_pool(a):
    """Crops from --from-splits (default train; 07_finetune uses train crops only)."""
    if "test" in a.from_splits:
        raise SystemExit("Training cue labels must not come from test.")
    ids = set()
    for sp in a.from_splits:
        ids |= set(Path(a.split, f"{sp}.txt").read_text().split())
    test = set(Path(a.split, "test.txt").read_text().split())
    assert not ids & test, "sampling splits overlap test"
    exclude = set()
    for k in a.exclude or []:
        exclude |= {r["crop_id"] for r in csv.DictReader(open(k, encoding="utf-8"))}
    gpath = Path(a.split).parents[1] / "groups.csv"
    blocks = {}
    if gpath.exists():
        blocks = {r["img_id"]: r["sequence"] for r in csv.DictReader(open(gpath, encoding="utf-8"))}
    else:
        print(f"  note: {gpath} not found; per-block cap applied per image")
    rows = [r for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8"))
            if r["img_id"] in ids and int(r["area"]) >= a.min_area and r["crop_id"] not in exclude]
    print(f"  {'+'.join(a.from_splits)} pool: {len(rows)} crops (area >= {a.min_area}, {len(exclude)} excluded)")
    return [{"crop_id": r["crop_id"], "img_id": r["img_id"], "gt": r["cls"],
             "block": blocks.get(r["img_id"], r["img_id"])} for r in rows]


def sample(a):
    rng = random.Random(a.seed)
    if a.source == "train":
        recs = train_pool(a)
    else:
        recs = [json.loads(l) for l in open(a.zs, encoding="utf-8") if l.strip()]
    by = defaultdict(list)
    for r in recs:
        by[r["gt"]].append(r)
    picked, per_block = [], Counter()
    for c in (a.classes or CLASSES):
        lst = by[c][:]
        rng.shuffle(lst)
        n = 0
        for r in lst:
            if n == a.per_class:
                break
            if a.source == "train":
                if per_block[(r["block"], c)] >= a.per_block:
                    continue
                per_block[(r["block"], c)] += 1
            picked.append(r)
            n += 1
        if n < a.per_class:
            print(f"  note: only {n} of {a.per_class} {c} crops available")
    rng.shuffle(picked)
    pre = "R" if a.source == "train" else "T"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ann_id", "crop_id", "img_id", "cls"])
        for i, r in enumerate(picked, 1):
            w.writerow([f"{pre}{i:03d}", r["crop_id"], r["img_id"], r["gt"]])
    with open(out / "cues_todo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ann_id"] + CUES + ["comment"])
        for i in range(1, len(picked) + 1):
            w.writerow([f"{pre}{i:03d}"] + [""] * (len(CUES) + 1))
    (out / "cue_legend.txt").write_text("\n".join(f"{c}: {HELP[c]}" for c in CUES) +
                                        "\n\nValues: P present / A absent / N not visible\n", encoding="utf-8")
    cw, ch, cols = a.tile[0], a.tile[1], a.cols
    per = cols * a.rows
    for pg in range(0, len(picked), per):
        chunk = picked[pg: pg + per]
        nrow = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (cw + 8), nrow * (ch + 22)), "white")
        d = ImageDraw.Draw(sheet)
        for j, r in enumerate(chunk):
            x, y = (j % cols) * (cw + 8), (j // cols) * (ch + 22)
            im = Image.open(Path(a.crops, f"{r['crop_id']}.jpg")).convert("RGB")
            im.thumbnail((cw, ch))
            sheet.paste(im, (x, y + 20))
            d.text((x + 2, y + 4), f"{pre}{pg + j + 1:03d}", fill="black")
        sheet.save(out / f"sheet_{pg // per + 1}.jpg", quality=92)
    print(f"Sampled {len(picked)} crops {dict(Counter(r['gt'] for r in picked))} -> {out} ({(len(picked) + per - 1) // per} sheets)")


def analyze(a):
    out = Path(a.out)
    zs = load05(a.scripts)
    key = {r["ann_id"]: r for r in csv.DictReader(open(out / "key.csv", encoding="utf-8"))}
    fn = out / ("cues_filled.csv" if (out / "cues_filled.csv").exists() else "cues_todo.csv")
    ann = {r["ann_id"]: {c: (r[c] or "").strip().upper() for c in CUES}
           for r in csv.DictReader(open(fn, encoding="utf-8-sig"))}
    bad = [(i, c, v) for i, cv in ann.items() for c, v in cv.items() if v not in ("P", "A", "N")]
    if bad:
        raise SystemExit(f"{len(bad)} cells not P/A/N, e.g. {bad[:5]}")
    model = {}
    for l in open(a.zs, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            r.update(zs.parse("cue", r.get("raw", "")))
            model[r["crop_id"]] = r
    rows = []
    for i, k in key.items():
        m = model[k["crop_id"]]
        rows.append({"id": i, "gt": k["cls"], "pred": m["label"], "cues": [c for c in m["cues"]], "ann": ann[i]})
    L = ["# FIDES cue ground truth vs zero-shot citations", "",
         f"Annotated test crops: {len(rows)}; model: {Path(a.zs).stem}", ""]
    # (1) per-cue citation check
    L += ["## 1. Are the cues the model cites actually visible?", "",
          "| Cue | Cited | Supported (P) | Hallucinated (A) | Not verifiable (N) | Present in annotation (all crops) |",
          "| --- | --- | --- | --- | --- | --- |"]
    tot = Counter()
    for c in CUES:
        cit = [r for r in rows if c in r["cues"]]
        # H2 is cited without low/high, so any judgeable freeboard (P = low, A = high) supports it
        cnt = Counter(("P" if r["ann"][c] in ("P", "A") else "N") if c == "H2" else r["ann"][c] for r in cit)
        tot.update(cnt)
        pres = sum(r["ann"][c] == "P" for r in rows)
        if cit:
            L.append(f"| {c} | {len(cit)} | {cnt['P'] / len(cit):.0%} | {cnt['A'] / len(cit):.0%} | "
                     f"{cnt['N'] / len(cit):.0%} | {pres} ({pres / len(rows):.0%}) |")
        else:
            L.append(f"| {c} | 0 | – | – | – | {pres} ({pres / len(rows):.0%}) |")
    n = sum(tot.values())
    L += ["", f"All citations of annotated cues: {n}; supported {tot['P'] / n:.0%}, hallucinated "
              f"{tot['A'] / n:.0%}, not verifiable {tot['N'] / n:.0%}." if n else "No citations.", ""]
    # (2) targeted checks
    bl = [r for r in rows if r["pred"] == "bulk cargo carrier" and "L1" in r["cues"]]
    fb = [r for r in rows if r["pred"] == "fishing boat" and "F1" in r["cues"]]
    L += ["## 2. Targeted checks", "",
          f"- 'Bulk carrier' answers citing L1: {len(bl)}; heap annotated present {sum(r['ann']['L1'] == 'P' for r in bl)}, "
          f"absent {sum(r['ann']['L1'] == 'A' for r in bl)}, not visible {sum(r['ann']['L1'] == 'N' for r in bl)}. "
          "(present = label contradicts own evidence; absent = hallucinated heap)",
          f"- 'Fishing boat' answers citing F1: {len(fb)}; gear annotated present {sum(r['ann']['F1'] == 'P' for r in fb)}, "
          f"absent {sum(r['ann']['F1'] == 'A' for r in fb)}, not visible {sum(r['ann']['F1'] == 'N' for r in fb)}.", ""]
    # (3) H-A on test crops
    ob = [r for r in rows if r["gt"] in ("ore carrier", "bulk cargo carrier") and r["ann"]["L1"] in ("P", "A")]
    ok = sum((r["ann"]["L1"] == "P") == (r["gt"] == "ore carrier") for r in ob)
    L += ["## 3. H-A on test crops (L1 present -> ore, absent -> bulk)", "",
          f"{ok}/{len(ob)} = {ok / max(1, len(ob)):.0%} where L1 is judgeable.", ""]
    # (4) H-B' with S3/S4 exclusion
    route = lambda r: (r["ann"]["H4"] == "P" and all(r["ann"][c] != "P" for c in ("C1", "C2", "C3", "C4"))
                       and r["ann"]["S3"] != "P" and r["ann"]["S4"] != "P")
    f = [r for r in rows if r["gt"] == "fishing boat"]
    o = [r for r in rows if r["gt"] != "fishing boat"]
    cov, fp = sum(map(route, f)) / max(1, len(f)), sum(map(route, o)) / max(1, len(o))
    fired = Counter(r["gt"] for r in o if route(r))
    L += ["## 4. Fishing route H-B' with S3/S4 exclusion (criteria: coverage >= 70%, false fires <= 10%)", "",
          f"Coverage {cov:.0%} of {len(f)} fishing boats; fires on {fp:.0%} of other crops "
          f"({dict(fired) or 'none'}). **{'SUPPORTED' if cov >= 0.7 and fp <= 0.1 else 'NOT supported'}.**"]
    (out / "hallucination_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("sample", "analyze"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--zs", default=r"D:\FIDES\outputs\zeroshot\cue_Qwen2.5-VL-3B-Instruct.jsonl")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--source", choices=("test", "train"), default="test",
                    help="test: crops scored in Step 05; train: training split (fine-tuning labels)")
    ap.add_argument("--from-splits", nargs="+", default=["train"], help="--source train: splits to draw from")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--min-area", type=int, default=20000, help="--source train: skip crops smaller than this")
    ap.add_argument("--per-block", type=int, default=3, help="--source train: max crops per temporal block and class")
    ap.add_argument("--exclude", nargs="*", help="key files whose crops must not be drawn again")
    ap.add_argument("--classes", nargs="*", help="only these classes (exact names, e.g. \"fishing boat\")")
    ap.add_argument("--cols", type=int, default=4, help="crops per row on a sheet")
    ap.add_argument("--rows", type=int, default=15, help="rows per sheet")
    ap.add_argument("--tile", nargs=2, type=int, default=[360, 240], help="tile width and height in pixels")
    a = ap.parse_args()
    sample(a) if a.mode == "sample" else analyze(a)
