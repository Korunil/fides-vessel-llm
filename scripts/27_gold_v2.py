#!/usr/bin/env python
"""
FIDES - Step 27: simple gold check v2 - one question per page (CPU, PIL)
========================================================================
Why: the earlier forms asked 8-16 cue questions per image - slow, tiring, and an invitation to shortcuts. Here every
page asks ONE question about 24 numbered crops, and the annotator only writes down the numbers that answer YES (and,
separately, the numbers that cannot be judged). Everything not written down counts as NO. One concept at a time,
about 15-30 s per page.

Task 1 - cue pages (one page per cue): which ships show <cue>? The 24 crops of a page are drawn from the TEST split
         of the given FIDES run in three hidden strata: 10 where FIDES CITED the cue, 6 where the model says the
         cue is present but did not cite it, 8 where the model says it is absent; shuffled. This measures directly
         the claim tested - "cited evidence is visible" - plus the model's misses, and (on crops that also have
         earlier annotations) the agreement of those annotations with the blind check.
Task 2 - taxonomy pages: random test crops, stratified by SeaShips class; mark the vessels that are clearly NOT one of
         the six types (tug, patrol / coast guard, tanker or tank barge, work barge, yacht, dredger ...).
Blind: no labels, model answers or strata are shown. Do it before looking at any non-blind sheet.

  sample  -> gold2_booklet.pdf, gold2_form.csv (to fill), gold2_instructions.txt, gold2_key.csv (keep hidden)
  score   -> gold2_report.md (reads gold2_filled.csv)
Usage (from D:\\FIDES):
  python scripts\\27_gold_v2.py sample --out D:\\FIDES\\annotations\\gold2 ^
      --per-crop D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3_dial_fish\\evidence_per_crop.csv
  python scripts\\27_gold_v2.py score --out D:\\FIDES\\annotations\\gold2 ^
      --per-crop D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3_dial_fish\\evidence_per_crop.csv
"""
import argparse
import csv
import importlib.util
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CLASSES = ["ore carrier", "bulk cargo carrier", "general cargo ship", "container ship", "fishing boat", "passenger ship"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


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


def nums(s):
    out = set()
    for tok in re.split(r"[,\s;]+", (s or "").strip()):
        if not tok:
            continue
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", tok)
        if m:
            out |= set(range(int(m.group(1)), int(m.group(2)) + 1))
        elif tok.isdigit():
            out.add(int(tok))
    return out


def render_page(A24, voc, crops_dir, title, question, cells, W=1240, H=1754):
    from PIL import Image, ImageDraw, ImageFont
    pg = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(pg)
    try:
        f1, f2, f3 = (ImageFont.truetype("arial.ttf", s) for s in (34, 28, 30))
    except OSError:
        f1 = f2 = f3 = ImageFont.load_default()
    d.text((40, 30), title, fill="black", font=f1)
    y = 80
    for line in wrap(question, 80):
        d.text((40, y), line, fill="darkblue", font=f2)
        y += 36
    top = y + 14
    cols, rows = 4, 6
    cw, ch = (W - 80) // cols, (H - top - 30) // rows
    for n, cid in enumerate(cells):
        x0, y0 = 40 + (n % cols) * cw, top + (n // cols) * ch
        img_id, (x1, y1, x2, y2) = A24.box_of(voc, cid)
        fr = Image.open(voc / "JPEGImages" / f"{img_id}.jpg").convert("RGB")
        mx, my = int(0.25 * (x2 - x1)) + 10, int(0.25 * (y2 - y1)) + 10
        bx = (max(0, x1 - mx), max(0, y1 - my), min(fr.width, x2 + mx), min(fr.height, y2 + my))
        c = fr.crop(bx)
        dc = ImageDraw.Draw(c)
        dc.rectangle((x1 - bx[0], y1 - bx[1], x2 - bx[0], y2 - bx[1]), outline="red", width=2)
        s = min((cw - 12) / c.width, (ch - 48) / c.height, 4.0)
        c = c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))))
        pg.paste(c, (x0 + (cw - c.width) // 2, y0 + 40))
        d.rectangle((x0 + 2, y0 + 2, x0 + cw - 2, y0 + ch - 2), outline=(200, 200, 200))
        d.text((x0 + 10, y0 + 6), str(n + 1), fill="black", font=f3)
    return pg


def wrap(t, n):
    out, line = [], ""
    for w in t.split():
        if len(line) + len(w) + 1 > n:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    return out + [line] if line else out


def teacher(a):
    """16-pass yes/no answers: {(crop_id, cue): p_yes}."""
    T = {}
    if a.verify and Path(a.verify).exists():
        import json
        for line in open(a.verify, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                T[(r["crop_id"], r["cue"])] = float(r["p_yes"])
    return T


def sample(a, Z5, A24):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "gold2_key.csv").exists() and not a.force:
        raise SystemExit("gold2_key.csv exists - use --force to rebuild (a filled form would no longer match)")
    rng = np.random.default_rng(a.seed)
    pc = [r for r in csv.DictReader(open(a.per_crop, encoding="utf-8")) if r["split"] == "test"]
    T = teacher(a)
    has_t = {c for c, _ in T}
    if has_t:          # prefer crops that also have the 16-pass answers, so teacher vs one-pass cues can be compared
        pt = [r for r in pc if r["crop_id"] in has_t]
        print(f"test crops with 16-pass answers: {len(pt)} of {len(pc)} - cue pages drawn from these")
    else:
        pt = pc
    voc = A24.find_voc(a.voc)
    used = set()
    pages, key = [], []

    def draw(pool, n):
        pool = [r for r in pool if r["crop_id"] not in used] or pool
        pick = [pool[i] for i in rng.choice(len(pool), min(n, len(pool)), replace=False)] if pool else []
        used.update(r["crop_id"] for r in pick)
        return pick

    for q in a.cues:
        if q not in pc[0]:
            print(f"  {q}: not a usable cue in this run - skipped")
            continue
        cited = [r for r in pt if q in r["cited"].split()]
        pres = [r for r in pt if q not in r["cited"].split() and float(r[q]) >= 0.5]
        absn = [r for r in pt if float(r[q]) < 0.5]
        cells = [(r, "cited") for r in draw(cited, 10)] + [(r, "present_not_cited") for r in draw(pres, 6)] + \
                [(r, "absent") for r in draw(absn, 8)]
        cells = [cells[i] for i in rng.permutation(len(cells))]
        pages.append(("cue", q, f"Page {len(pages) + 1} - question {q}",
                      f"Which numbered ships (red box) clearly show this? {Z5.VERIFY_Q[q]}", cells))
    by = defaultdict(list)
    for r in pc:
        by[r["label"]].append(r)
    tax = []
    for c in CLASSES:
        tax += [(r, "random") for r in draw(by[c], a.tax_per_class)]
    tax = [tax[i] for i in rng.permutation(len(tax))]
    for b in range(0, len(tax), 24):
        pages.append(("taxonomy", "", f"Page {len(pages) + 1} - vessel type check",
                      "Which numbered ships (red box) are clearly NOT one of these six types: ore carrier, bulk cargo "
                      "carrier, general cargo ship, container ship, fishing boat, passenger ship? (e.g. tug, patrol or "
                      "coast guard boat, tanker or tank barge, work barge, yacht, dredger)", tax[b:b + 24]))
    imgs = []
    for pno, (task, q, title, question, cells) in enumerate(pages, 1):
        imgs.append(render_page(A24, voc, a.crops, title, question, [r["crop_id"] for r, _ in cells]))
        for n, (r, stratum) in enumerate(cells, 1):
            key.append({"page": pno, "number": n, "task": task, "cue": q, "crop_id": r["crop_id"], "stratum": stratum,
                        "model_p": r.get(q, "") if q else "", "label": r["label"], "answer": r["answer"],
                        "tier": r["tier"], "abstain_score": r["abstain_score"]})
    imgs[0].save(out / "gold2_booklet.pdf", save_all=True, append_images=imgs[1:], resolution=150)
    with open(out / "gold2_key.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    with open(out / "gold2_form.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["page", "question", "yes_numbers", "cant_tell_numbers"])
        for pno, (task, q, *_rest) in enumerate(pages, 1):
            w.writerow([pno, q or "not one of the six types", "", ""])
    (out / "gold2_instructions.txt").write_text(
        "One question per page, 24 numbered ships. Look only at the ship in the red box.\n"
        "In gold2_form.csv, for each page write:\n"
        "  yes_numbers        the numbers for which the answer is clearly YES  (e.g. 2, 5, 11-13)\n"
        "  cant_tell_numbers  the numbers you cannot judge (too small, blurred, hidden)\n"
        "Everything not written down counts as NO. Leave a cell empty if no number applies.\n"
        "Do not look up labels or model outputs. Save as gold2_filled.csv in the same folder.\n", encoding="utf-8")
    print(f"{len(pages)} pages ({sum(p[0] == 'cue' for p in pages)} cue pages, {sum(p[0] == 'taxonomy' for p in pages)} "
          f"taxonomy pages), {len(key)} crops -> {out / 'gold2_booklet.pdf'}")
    print("Give the annotator ONLY gold2_booklet.pdf, gold2_form.csv, gold2_instructions.txt (not gold2_key.csv).")


def score(a, Z5):
    out = Path(a.out)
    key = list(csv.DictReader(open(out / "gold2_key.csv", encoding="utf-8")))
    form = {int(r["page"]): (nums(r.get("yes_numbers")), nums(r.get("cant_tell_numbers")))
            for r in csv.DictReader(open(out / "gold2_filled.csv", encoding="utf-8-sig"))}
    for k in key:
        y, c = form.get(int(k["page"]), (set(), set()))
        k["human"] = "?" if int(k["number"]) in c else ("Y" if int(k["number"]) in y else "N")
    pc = [r for r in csv.DictReader(open(a.per_crop, encoding="utf-8")) if r["split"] == "test"]
    cite_count = Counter(q for r in pc for q in r["cited"].split())
    ann = {}
    for d in a.ann:
        if Path(d).exists():
            ann.update(Z5.read_ann_folder(d)[1])
    L = ["# Gold check v2 (one question per page; blind review)", "",
         "Strata are hidden from the annotator. Supported = YES on a cited cue; hallucinated = NO; ? = cannot tell.", "",
         "## Cue pages", "",
         "| Cue | cited: supported / hallucinated / ? | present-not-cited: YES | absent: YES (misses) | kappa model vs blind review | existing annotations vs blind review (n, agreement, kappa) |",
         "| --- | --- | --- | --- | --- | --- |"]
    tot = Counter()
    wsum, wsup = 0, 0.0
    ex_a, ex_h = [], []
    for q in sorted({k["cue"] for k in key if k["task"] == "cue"}):
        ks = [k for k in key if k["cue"] == q]
        ci = [k for k in ks if k["stratum"] == "cited"]
        c = Counter(k["human"] for k in ci)
        n = len(ci)
        tot.update(c)
        dec = [k for k in ci if k["human"] != "?"]
        if dec:
            wsum += cite_count[q]
            wsup += cite_count[q] * np.mean([k["human"] == "Y" for k in dec])
        pr = [k for k in ks if k["stratum"] == "present_not_cited" and k["human"] != "?"]
        ab = [k for k in ks if k["stratum"] == "absent" and k["human"] != "?"]
        mk = [k for k in ks if k["human"] != "?"]
        kap = kappa(["Y" if float(k["model_p"]) >= 0.5 else "N" for k in mk], [k["human"] for k in mk])
        e = [(ann[(k["crop_id"], q)], k["human"]) for k in ks if (k["crop_id"], q) in ann and ann[(k["crop_id"], q)] in "PA"
             and k["human"] != "?"]
        ex_a += ["Y" if x == "P" else "N" for x, _ in e]
        ex_h += [h for _, h in e]
        es = (f"{len(e)}, {np.mean([(x == 'P') == (h == 'Y') for x, h in e]):.0%}, "
              f"{kappa(['Y' if x == 'P' else 'N' for x, _ in e], [h for _, h in e]):.2f}") if e else "-"
        L.append(f"| {q} | {c['Y']}/{c['N']}/{c['?']} of {n} | {np.mean([k['human'] == 'Y' for k in pr]) if pr else float('nan'):.0%} | "
                 f"{np.mean([k['human'] == 'Y' for k in ab]) if ab else float('nan'):.0%} | {kap:.2f} | {es} |")
    p, lo, hi = wilson(tot["Y"], tot["Y"] + tot["N"])
    L += ["", f"Cited cues judged in the blind review: supported {tot['Y']}, hallucinated {tot['N']}, cannot tell {tot['?']}. "
              f"Supported among decidable: {p:.0%} (Wilson 95% CI {lo:.0%}-{hi:.0%}); weighted by how often each cue is "
              f"cited on the test split: {wsup / wsum if wsum else float('nan'):.0%}."]
    if ex_a:
        L.append(f"Annotations vs blind review on the same crop and cue: n = {len(ex_a)}, "
                 f"agreement {np.mean([x == y for x, y in zip(ex_a, ex_h)]):.0%}, kappa {kappa(ex_a, ex_h):.2f}.")
    T = teacher(a)
    if T:
        rows = [(k, T[(k["crop_id"], k["cue"])]) for k in key if k["task"] == "cue" and k["human"] != "?"
                and (k["crop_id"], k["cue"]) in T]
        if rows:
            h = [k["human"] for k, _ in rows]
            one = ["Y" if float(k["model_p"]) >= 0.5 else "N" for k, _ in rows]
            six = ["Y" if t >= 0.5 else "N" for _, t in rows]
            L += ["", "## One-pass cues vs the 16-question answers they were distilled from (same crops and cues, vs blind review)", "",
                  "| Source | n | agreement with the blind review | kappa |", "| --- | --- | --- | --- |",
                  f"| one-pass cue heads (FIDES) | {len(h)} | {np.mean([x == y for x, y in zip(one, h)]):.0%} | {kappa(one, h):.2f} |",
                  f"| 16-question yes/no answers | {len(h)} | {np.mean([x == y for x, y in zip(six, h)]):.0%} | {kappa(six, h):.2f} |",
                  "", "Higher agreement for the one-pass heads = distillation removes noise (not concept leakage); "
                      "lower = the one-pass cues carry something other than the cue."]
    tk = [k for k in key if k["task"] == "taxonomy"]
    if tk:
        dec = [k for k in tk if k["human"] != "?"]
        p, lo, hi = wilson(sum(k["human"] == "Y" for k in dec), len(dec))
        sc = np.array([float(r["abstain_score"]) for r in pc])
        thr = np.quantile(sc, 0.2)
        L += ["", "## Taxonomy pages", "",
              f"Random test crops ({len(tk)}, stratified by SeaShips class): clearly not one of the six types "
              f"{p:.1%} (Wilson 95% CI {lo:.1%}-{hi:.1%}); cannot tell {np.mean([k['human'] == '?' for k in tk]):.0%}.", "",
              "| SeaShips label | n | not one of the six |", "| --- | --- | --- |"]
        for c in CLASSES:
            ks = [k for k in dec if k["label"] == c]
            if ks:
                L.append(f"| {c} | {len(ks)} | {np.mean([k['human'] == 'Y' for k in ks]):.0%} |")
        oo, ot = [k for k in dec if k["human"] == "Y"], [k for k in dec if k["human"] == "N"]
        for nm, g in (("not one of the six", oo), ("one of the six", ot)):
            if g:
                L.append(f"\nFIDES on crops judged '{nm}' ({len(g)}): correct vs SeaShips label "
                         f"{np.mean([k['answer'] == k['label'] for k in g]):.0%}, abstained at 80% coverage "
                         f"{np.mean([float(k['abstain_score']) < thr for k in g]):.0%}, tier A {np.mean([k['tier'] == 'A' for k in g]):.0%}.")
    (out / "gold2_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))



class _VOC:
    """SeaShips folder helpers: the dataset folder and the ground-truth box of a crop."""

    @staticmethod
    def find_voc(root):
        root = Path(root)
        if (root / "JPEGImages").is_dir():
            return root
        for jp in root.rglob("JPEGImages"):
            if jp.is_dir() and (jp.parent / "Annotations").is_dir():
                return jp.parent
        raise SystemExit(f"no JPEGImages + Annotations under {root}")

    @staticmethod
    def box_of(voc, crop_id):
        import xml.etree.ElementTree as ET
        img_id, k = crop_id.rsplit("_", 1)
        objs = ET.parse(voc / "Annotations" / f"{img_id}.xml").getroot().findall("object")
        bb = objs[int(k)].find("bndbox")
        return img_id, tuple(int(float(bb.findtext(t))) for t in ("xmin", "ymin", "xmax", "ymax"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sample", "score"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-crop", required=True, help="Step 22 evidence_per_crop.csv (FIDES run to check)")
    ap.add_argument("--cues", nargs="*", default=["L1", "C1", "C2", "H4", "S3", "S4", "G3", "H1"])
    ap.add_argument("--tax-per-class", type=int, default=16)
    ap.add_argument("--ann", nargs="*", default=[r"D:\FIDES\annotations\test300"],
                    help="earlier annotations to compare with the blind check (score)")
    ap.add_argument("--verify", default=r"D:\FIDES\outputs\zeroshot\verify_Qwen3-VL-2B-Instruct.jsonl",
                    help="16-pass yes/no answers: cue pages prefer crops that have them; score compares them with the blind check")
    ap.add_argument("--voc", default=r"D:\FIDES\data\SeaShips7000")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    Z5 = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    if a.cmd == "sample":
        sample(a, Z5, _VOC)
    else:
        score(a, Z5)


if __name__ == "__main__":
    main()
