#!/usr/bin/env python
"""
FIDES - Step 28: accuracy and abstention by image condition (CPU, numpy + PIL; no new annotation)
=================================================================================================
Turns observations made during annotation into measurable conditions, computed from the SeaShips boxes and pixels:
  truncated   box touches the frame edge (<= 3 px): only bow / stern / part of the vessel visible
  size        box area (pixels^2) in fixed bins: tiny < 5k, small 5-20k, medium 20-80k, large > 80k
  occluded    another box in the same frame covers >= 10% of this box (overlapping vessels)
  dark        mean luminance of the crop (0-255) in bins; night = whole frame mean < 60
  low contrast  luminance SD of the crop < 25 (silhouette / haze)
  crowded     3 or more vessels in the frame
For every condition: share of test crops, FIDES accuracy, macro-recall, abstention at 80% coverage, tier A share,
share of hard crops (Step 19), and the class mix (conditions are confounded with class, e.g. small boats). Averaged
over the given splits. With --gold: the blind check's 'cannot tell' and 'not one of the six' rates per condition (Step 27).
Writes conditions.csv (per crop, reusable) and conditions_report.md.
Usage (from D:\\FIDES):
  python scripts\\28_data_conditions.py --out D:\\FIDES\\outputs\\conditions ^
      --per-crop D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3_dial_fish\\evidence_per_crop.csv ... ^
      --hard D:\\FIDES\\outputs\\readout_qwen3vl2b\\complex\\hard_crops.csv --gold D:\\FIDES\\annotations\\gold2
"""
import argparse
import csv
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CLASSES = ["ore carrier", "bulk cargo carrier", "general cargo ship", "container ship", "fishing boat", "passenger ship"]
SHORT = {"ore carrier": "ore", "bulk cargo carrier": "bulk", "general cargo ship": "general", "container ship": "container",
         "fishing boat": "fishing", "passenger ship": "passenger"}


def find_voc(root):
    root = Path(root)
    if (root / "JPEGImages").is_dir():
        return root
    for jp in root.rglob("JPEGImages"):
        if jp.is_dir() and (jp.parent / "Annotations").is_dir():
            return jp.parent
    raise SystemExit(f"no JPEGImages + Annotations under {root}")


def features(a, crop_ids):
    from PIL import Image
    voc = find_voc(a.voc)
    by_img = defaultdict(list)
    for c in crop_ids:
        img, k = c.rsplit("_", 1)
        by_img[img].append(int(k))
    rows = []
    for n, (img, ks) in enumerate(sorted(by_img.items()), 1):
        root = ET.parse(voc / "Annotations" / f"{img}.xml").getroot()
        size = root.find("size")
        W = int(size.findtext("width")) if size is not None else 1920
        H = int(size.findtext("height")) if size is not None else 1080
        boxes = []
        for o in root.findall("object"):
            bb = o.find("bndbox")
            boxes.append([float(bb.findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax")])
        boxes = np.array(boxes)
        fr = Image.open(voc / "JPEGImages" / f"{img}.jpg")
        fr.draft("L", (W // 4, H // 4))
        frame_lum = float(np.asarray(fr.convert("L")).mean())
        full = None
        for k in ks:
            x1, y1, x2, y2 = boxes[k]
            area = max(1.0, (x2 - x1) * (y2 - y1))
            cov = 0.0
            for j, (u1, v1, u2, v2) in enumerate(boxes):
                if j != k:
                    iw, ih = max(0, min(x2, u2) - max(x1, u1)), max(0, min(y2, v2) - max(y1, v1))
                    cov = max(cov, iw * ih / area)
            cp = Path(a.crops, f"{img}_{k}.jpg")
            if cp.exists():
                g = np.asarray(Image.open(cp).convert("L"), dtype=np.float32)
            else:
                if full is None:
                    full = Image.open(voc / "JPEGImages" / f"{img}.jpg").convert("L")
                g = np.asarray(full.crop((int(x1), int(y1), int(x2), int(y2))), dtype=np.float32)
            rows.append({"crop_id": f"{img}_{k}", "width": W, "height": H, "area": area,
                         "truncated": int(x1 <= 3 or y1 <= 3 or x2 >= W - 4 or y2 >= H - 4),
                         "overlap": round(cov, 3), "n_vessels": len(boxes), "lum": round(float(g.mean()), 1),
                         "contrast": round(float(g.std()), 1), "frame_lum": round(frame_lum, 1)})
        if n % 1000 == 0:
            print(f"  {n} / {len(by_img)} frames")
    return rows


def conditions(f):
    area, lum = float(f["area"]), float(f["lum"])
    size = "tiny < 5k px2" if area < 5e3 else "small 5-20k" if area < 2e4 else "medium 20-80k" if area < 8e4 else "large > 80k"
    light = "dark < 60" if lum < 60 else "dim 60-100" if lum < 100 else "normal 100-160" if lum < 160 else "bright >= 160"
    return {
        "truncated (box at frame edge)": "yes" if int(f["truncated"]) else "no",
        "size (box area)": size,
        "occluded (>= 10% covered by another box)": "yes" if float(f["overlap"]) >= 0.10 else "no",
        "crop luminance": light,
        "night (frame mean < 60)": "yes" if float(f["frame_lum"]) < 60 else "no",
        "low contrast (crop SD < 25)": "yes" if float(f["contrast"]) < 25 else "no",
        "crowded (>= 3 vessels in frame)": "yes" if int(f["n_vessels"]) >= 3 else "no",
        "any of: truncated, tiny, occluded, dark, low contrast": "yes" if (int(f["truncated"]) or area < 5e3 or
                                                                           float(f["overlap"]) >= 0.10 or lum < 60 or
                                                                           float(f["contrast"]) < 25) else "no",
    }


ORDER = {"size (box area)": ["tiny < 5k px2", "small 5-20k", "medium 20-80k", "large > 80k"],
         "crop luminance": ["dark < 60", "dim 60-100", "normal 100-160", "bright >= 160"]}


REF = {"size (box area)": "large > 80k", "crop luminance": "normal 100-160"}


def within_class(rows, cond, cname, v, ref, min_n):
    """Class-standardised accuracy difference (condition value v minus reference) - weighted by the condition's n."""
    diffs, w = [], []
    for c in CLASSES:
        y = [r["answer"] == r["label"] for r in rows if r["label"] == c and cond[r["crop_id"]][cname] == v]
        n = [r["answer"] == r["label"] for r in rows if r["label"] == c and cond[r["crop_id"]][cname] == ref]
        if len(y) >= min_n and len(n) >= min_n:
            diffs.append(np.mean(y) - np.mean(n))
            w.append(len(y))
    return (float(np.average(diffs, weights=w)), len(diffs)) if diffs else (float("nan"), 0)


def xfeat(r, f):
    return [float(r["p_answer"]), 1.0 if r["tier"] == "B" else 0.0, float(f["overlap"]), float(f["truncated"]),
            np.log(float(f["area"])), float(f["contrast"]), float(f["lum"]), float(f["frame_lum"]), float(f["n_vessels"])]


XNAMES = ["confidence", "tier B", "overlap", "truncated", "log area", "contrast", "luminance", "frame luminance", "vessels in frame"]


def logreg(X, y, l2=1e-2, iters=3000, lr=0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return lambda X_: 1 / (1 + np.exp(-(((X_ - mu) / sd) @ w + b))), w


def aurc(conf, ok):
    o = np.argsort(-conf, kind="mergesort")
    e = 1 - ok[o].astype(float)
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def occluders(a, crop_ids):
    """For each crop: (index of the box covering it most, covered fraction)."""
    voc = find_voc(a.voc)
    out, by = {}, defaultdict(list)
    for c in crop_ids:
        img, k = c.rsplit("_", 1)
        by[img].append(int(k))
    for img, ks in by.items():
        boxes = [[float(o.find("bndbox").findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax")]
                 for o in ET.parse(voc / "Annotations" / f"{img}.xml").getroot().findall("object")]
        for k in ks:
            x1, y1, x2, y2 = boxes[k]
            area = max(1.0, (x2 - x1) * (y2 - y1))
            best = (-1, 0.0)
            for j, (u1, v1, u2, v2) in enumerate(boxes):
                if j != k:
                    cov = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1)) / area
                    if cov > best[1]:
                        best = (j, cov)
            out[f"{img}_{k}"] = best
    return out


OBINS = [(0.0, 1e-9, "none"), (1e-9, 0.10, "< 10%"), (0.10, 0.30, "10-30%"), (0.30, 0.60, "30-60%"), (0.60, 9.0, ">= 60%")]


def diagnose_occlusion(a, runs, feat, L):
    lab = {}
    for _, rows in runs:
        for r in rows:
            lab[r["crop_id"]] = r["label"]
    blk = {}
    if a.groups and Path(a.groups).exists():
        blk = {r["img_id"]: r.get("sequence", r["img_id"]) for r in csv.DictReader(open(a.groups, encoding="utf-8"))}
    occ_ids = [c for c, f in feat.items() if float(f["overlap"]) >= 0.10]
    occ = occluders(a, occ_ids)
    agg = defaultdict(list)
    bins = defaultdict(list)
    for _, rows in runs:
        for part in ("val", "test"):
            rs = [r for r in rows if r["split"] == part and r["crop_id"] in feat]
            o = [r for r in rs if float(feat[r["crop_id"]]["overlap"]) >= 0.10]
            no = [r for r in rs if float(feat[r["crop_id"]]["overlap"]) < 0.10]
            acc = lambda g: np.mean([r["answer"] == r["label"] for r in g]) if g else np.nan
            agg[(part, "share")].append(len(o) / max(1, len(rs)))
            agg[(part, "acc_occ")].append(acc(o))
            agg[(part, "acc_no")].append(acc(no))
            cond = {r["crop_id"]: {"occ": "yes" if float(feat[r["crop_id"]]["overlap"]) >= 0.10 else "no"} for r in rs}
            agg[(part, "within")].append(within_class(rs, cond, "occ", "yes", "no", a.min_n)[0])
            if blk:
                agg[(part, "blocks")].append(len({blk.get(r["crop_id"].rsplit("_", 1)[0]) for r in o}))
            # same-class vs different-class occluder
            same = [r for r in o if lab.get(f"{r['crop_id'].rsplit('_', 1)[0]}_{occ[r['crop_id']][0]}") == r["label"]]
            diff = [r for r in o if r not in same and f"{r['crop_id'].rsplit('_', 1)[0]}_{occ[r['crop_id']][0]}" in lab]
            agg[(part, "share_diff")].append(len(diff) / max(1, len(o)))
            agg[(part, "acc_same")].append(acc(same))
            agg[(part, "acc_diff")].append(acc(diff))
            err = [r for r in diff if r["answer"] != r["label"]]
            agg[(part, "err_to_occluder")].append(
                np.mean([r["answer"] == lab[f"{r['crop_id'].rsplit('_', 1)[0]}_{occ[r['crop_id']][0]}"] for r in err]) if err else np.nan)
            for lo, hi, nm in OBINS:
                g = [r for r in rs if lo <= float(feat[r["crop_id"]]["overlap"]) < hi]
                bins[(part, nm)].append((len(g) / max(1, len(rs)), acc(g)))
    m = lambda k: np.nanmean(agg[k]) if agg[k] else float("nan")
    L += ["## Why does occlusion cost accuracy on TEST but carry no signal on VAL?", "",
          "| | VAL | TEST |", "| --- | --- | --- |",
          f"| share of crops occluded >= 10% | {m(('val', 'share')):.1%} | {m(('test', 'share')):.1%} |",
          f"| accuracy occluded / not | {m(('val', 'acc_occ')):.1%} / {m(('val', 'acc_no')):.1%} | {m(('test', 'acc_occ')):.1%} / {m(('test', 'acc_no')):.1%} |",
          f"| within-class difference | {m(('val', 'within')):+.1%} | {m(('test', 'within')):+.1%} |"]
    if blk:
        L.append(f"| capture blocks contributing occluded crops | {m(('val', 'blocks')):.0f} | {m(('test', 'blocks')):.0f} |")
    L += [f"| occluder of a DIFFERENT class (share of occluded) | {m(('val', 'share_diff')):.0%} | {m(('test', 'share_diff')):.0%} |",
          f"| accuracy: occluder same class / different class | {m(('val', 'acc_same')):.1%} / {m(('val', 'acc_diff')):.1%} | "
          f"{m(('test', 'acc_same')):.1%} / {m(('test', 'acc_diff')):.1%} |",
          f"| errors under a different-class occluder that name the OCCLUDER's class | {m(('val', 'err_to_occluder')):.0%} | {m(('test', 'err_to_occluder')):.0%} |",
          "", "Accuracy by covered fraction (share of crops, accuracy; mean over splits):", "",
          "| Covered by another box | VAL | TEST |", "| --- | --- | --- |"]
    for _, _, nm in OBINS:
        v, t = np.array(bins[("val", nm)], float), np.array(bins[("test", nm)], float)
        L.append(f"| {nm} | {np.nanmean(v[:, 0]):.1%}, {np.nanmean(v[:, 1]):.1%} | {np.nanmean(t[:, 0]):.1%}, {np.nanmean(t[:, 1]):.1%} |")
    L += ["", "Reading: if errors under a different-class occluder mostly name the occluder's class, the crop mixes two "
              "vessels (ownership confusion). Few VAL blocks with occlusion = the VAL signal is too thin to learn from.", ""]


def all_overlaps(a, crop_ids):
    """For each crop: list of (other box index, fraction of this box it covers)."""
    voc = find_voc(a.voc)
    out, by = {}, defaultdict(list)
    for c in crop_ids:
        img, k = c.rsplit("_", 1)
        by[img].append(int(k))
    for img, ks in by.items():
        boxes = [[float(o.find("bndbox").findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax")]
                 for o in ET.parse(voc / "Annotations" / f"{img}.xml").getroot().findall("object")]
        for k in ks:
            x1, y1, x2, y2 = boxes[k]
            area = max(1.0, (x2 - x1) * (y2 - y1))
            lst = []
            for j, (u1, v1, u2, v2) in enumerate(boxes):
                if j != k:
                    cov = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1)) / area
                    if cov > 0:
                        lst.append((j, cov, (u2 - u1) * (v2 - v1) / area))
            out[f"{img}_{k}"] = lst
    return out


def signature_test(a, runs, feat, L):
    """PRE-DECLARED (30 Nov, before results): flag crop i when another box j covers >= t of i's box AND the model
    gives i and j the same class. Primary t = 0.30; secondary t = 0.10, and t = 0.30 with j larger than i."""
    ov = all_overlaps(a, [c for c, f in feat.items() if float(f["overlap"]) > 0])
    rules = [("primary: cover >= 30%, same predicted class", 0.30, False),
             ("secondary: cover >= 10%, same predicted class", 0.10, False),
             ("secondary: cover >= 30%, same predicted class, other box larger", 0.30, True)]
    R = defaultdict(list)
    for _, rows in runs:
        pred = {r["crop_id"]: r["answer"] for r in rows}
        lab = {r["crop_id"]: r["label"] for r in rows}
        for part in ("val", "test"):
            rs = [r for r in rows if r["split"] == part]
            ok = np.array([r["answer"] == r["label"] for r in rs])
            conf = np.array([float(r["p_answer"]) for r in rs])
            base_err = 1 - ok.mean()
            for nm, t, larger in rules:
                flag = np.zeros(len(rs), bool)
                conv_true = np.zeros(len(rs), bool)      # overlapped >= t by a vessel of the SAME TRUE class (convoy)
                diff_true = np.zeros(len(rs), bool)      # overlapped >= t by a vessel of a DIFFERENT true class
                for i, r in enumerate(rs):
                    img = r["crop_id"].rsplit("_", 1)[0]
                    for j, cov, rel in ov.get(r["crop_id"], []):
                        oj = f"{img}_{j}"
                        if cov < t or oj not in pred:
                            continue
                        if lab[oj] == r["label"]:
                            conv_true[i] = True
                        else:
                            diff_true[i] = True
                        if pred[oj] == r["answer"] and (not larger or rel > 1.0):
                            flag[i] = True
                k = (part, nm)
                R[k + ("flag_rate",)].append(flag.mean())
                R[k + ("acc_flag",)].append(ok[flag].mean() if flag.any() else np.nan)
                R[k + ("acc_unflag",)].append(ok[~flag].mean())
                R[k + ("err_caught",)].append((~ok & flag).sum() / max(1, (~ok).sum()))
                R[k + ("diff_err_caught",)].append((~ok & flag & diff_true).sum() / max(1, (~ok & diff_true).sum()))
                R[k + ("conv_share",)].append(conv_true.mean())
                R[k + ("conv_acc",)].append(ok[conv_true].mean() if conv_true.any() else np.nan)
                R[k + ("conv_flagged",)].append(flag[conv_true].mean() if conv_true.any() else np.nan)
                R[k + ("conv_flag_acc",)].append(ok[conv_true & flag].mean() if (conv_true & flag).any() else np.nan)
                R[k + ("diff_share",)].append(diff_true.mean())
                R[k + ("diff_acc",)].append(ok[diff_true].mean() if diff_true.any() else np.nan)
                R[k + ("diff_flagged",)].append(flag[diff_true].mean() if diff_true.any() else np.nan)
                R[k + ("diff_flag_acc",)].append(ok[diff_true & flag].mean() if (diff_true & flag).any() else np.nan)
                # abstention: flagged crops first, then lowest confidence
                score = conf - 10.0 * flag
                o = np.argsort(-score, kind="mergesort")
                o0 = np.argsort(-conf, kind="mergesort")
                for cov_ in (0.9, 0.8):
                    n_ = int(round(cov_ * len(o)))
                    R[k + (f"acc@{cov_}",)].append(ok[o[:n_]].mean())
                    R[k + (f"acc0@{cov_}",)].append(ok[o0[:n_]].mean())
                R[k + ("aurc",)].append(aurc(score, ok))
                R[k + ("aurc0",)].append(aurc(conf, ok))
    m = lambda *k: np.nanmean(R[k]) if R[k] else float("nan")
    L += ["## Pre-declared check: the 'reading the other vessel' signature", "",
          "Rule fixed before seeing results: flag a crop when another vessel's box covers >= t of its box AND the model "
          "predicts the same class for both. Primary t = 30%; two secondary variants. Mean over splits.", ""]
    for part in ("test", "val"):
        L += [f"### {part.upper()}", "",
              "| Rule | flagged | acc flagged / not | errors caught | different-class-overlap errors caught | AURC (conf only -> + flag) | acc @ 80% (conf -> + flag) | acc @ 90% (conf -> + flag) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for nm, _, _ in rules:
            L.append(f"| {nm} | {m(part, nm, 'flag_rate'):.1%} | {m(part, nm, 'acc_flag'):.1%} / {m(part, nm, 'acc_unflag'):.1%} | "
                     f"{m(part, nm, 'err_caught'):.0%} | {m(part, nm, 'diff_err_caught'):.0%} | "
                     f"{m(part, nm, 'aurc0'):.3f} -> {m(part, nm, 'aurc'):.3f} | {m(part, nm, 'acc0@0.8'):.1%} -> {m(part, nm, 'acc@0.8'):.1%} | "
                     f"{m(part, nm, 'acc0@0.9'):.1%} -> {m(part, nm, 'acc@0.9'):.1%} |")
        L += ["", "Same-class convoys vs different-class overlaps (overlap >= the rule's t, by TRUE labels):", "",
              "| Rule | convoy: share / accuracy | convoy crops flagged (cost) | accuracy of flagged convoy crops | different-class: share / accuracy | different-class flagged | accuracy of flagged different-class crops |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for nm, _, _ in rules:
            L.append(f"| {nm} | {m(part, nm, 'conv_share'):.1%} / {m(part, nm, 'conv_acc'):.1%} | {m(part, nm, 'conv_flagged'):.0%} | "
                     f"{m(part, nm, 'conv_flag_acc'):.1%} | {m(part, nm, 'diff_share'):.1%} / {m(part, nm, 'diff_acc'):.1%} | "
                     f"{m(part, nm, 'diff_flagged'):.0%} | {m(part, nm, 'diff_flag_acc'):.1%} |")
        L.append("")
    L += ["Reading: the rule helps if flagged crops are much less accurate than the rest and abstaining on them raises "
          "accuracy at fixed coverage; its cost is the share of correctly classified same-class convoy crops it flags.", ""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-crop", nargs="+", required=True, help="Step 22 evidence_per_crop.csv, one per split")
    ap.add_argument("--hard", help="hard_crops.csv (Step 19, seed 0 test)")
    ap.add_argument("--gold", help="Step 27 folder with gold2_key.csv and gold2_filled.csv")
    ap.add_argument("--groups", default=r"D:\FIDES\data\splits_F_t60\groups.csv", help="capture blocks (img_id -> sequence)")
    ap.add_argument("--min-n", type=int, default=20, help="within-class comparison: crops per class and value")
    ap.add_argument("--voc", default=r"D:\FIDES\data\SeaShips7000")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for p in a.per_crop:
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        runs.append((Path(p).resolve().parent.parent.name or Path(p).stem, rows))
    allc = sorted({r["crop_id"] for _, rows in runs for r in rows})
    fp = out / "conditions.csv"
    feat = {}
    if fp.exists():
        feat = {r["crop_id"]: r for r in csv.DictReader(open(fp, encoding="utf-8"))}
    miss = [c for c in allc if c not in feat]
    if miss:
        print(f"computing image conditions for {len(miss)} crops ...")
        for r in features(a, miss):
            feat[r["crop_id"]] = r
        with open(fp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(next(iter(feat.values()))))
            w.writeheader()
            w.writerows(feat.values())
    cond = {c: conditions(f) for c, f in feat.items()}
    hard = {r["crop_id"] for r in csv.DictReader(open(a.hard, encoding="utf-8"))} if a.hard and Path(a.hard).exists() else set()
    names = list(next(iter(cond.values())))
    # per split metrics, then mean
    stats = defaultdict(lambda: defaultdict(list))
    mix = defaultdict(lambda: defaultdict(Counter))
    for name, rows in runs:
        te = [r for r in rows if r["split"] == "test" and r["crop_id"] in cond]
        thr = np.quantile([float(r["abstain_score"]) for r in te], 0.2)
        for cname in names:
            groups = defaultdict(list)
            for r in te:
                groups[cond[r["crop_id"]][cname]].append(r)
            for v, g in groups.items():
                ok = np.array([r["answer"] == r["label"] for r in g])
                labs = np.array([r["label"] for r in g])
                mr = np.mean([ok[labs == c].mean() for c in CLASSES if (labs == c).any()])
                s = stats[(cname, v)]
                s["share"].append(len(g) / len(te))
                s["n"].append(len(g))
                s["acc"].append(ok.mean())
                s["macro"].append(mr)
                s["abst"].append(np.mean([float(r["abstain_score"]) < thr for r in g]))
                s["tierA"].append(np.mean([r["tier"] == "A" for r in g]))
                if name == runs[0][0]:
                    mix[cname][v] = Counter(r["label"] for r in g)
                    if hard:
                        s["hard"].append(np.mean([r["crop_id"] in hard for r in g]))
    L = ["# Accuracy and abstention by image condition (FIDES)", "",
         f"Splits: {', '.join(n for n, _ in runs)} (mean over splits). Abstained = below each split's 80%-coverage "
         "threshold (base rate 20%). Hard = wrong for DINOv2, linear and best repair (Step 19, first split only).", ""]
    for cname in names:
        vals = ORDER.get(cname, ["yes", "no"])
        vals = [v for v in vals if (cname, v) in stats]
        L += [f"## {cname}", "", "| Value | n (first split) | share of test | accuracy | macro-recall | abstained | tier A | hard | class mix (first split) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for v in vals:
            s = stats[(cname, v)]
            m = mix[cname][v]
            tot = sum(m.values()) or 1
            cm = ", ".join(f"{SHORT[c]} {m[c] / tot:.0%}" for c in CLASSES if m[c])
            L.append(f"| {v} | {s['n'][0]} | {np.mean(s['share']):.1%} | {np.mean(s['acc']):.1%} | {np.mean(s['macro']):.1%} | "
                     f"{np.mean(s['abst']):.0%} | {np.mean(s['tierA']):.0%} | "
                     f"{np.mean(s['hard']) if s['hard'] else float('nan'):.1%} | {cm} |")
        L.append("")
    # ---- 1. class-standardised differences
    L += ["## Condition vs class: within-class accuracy differences (mean over splits)", "",
          f"For each class with >= {a.min_n} test crops in both groups: accuracy(condition) - accuracy(reference); averaged "
          "over classes weighted by the condition's crops. Removes the class-mix effect.", "",
          "| Condition | value vs reference | raw difference | within-class difference | classes used |", "| --- | --- | --- | --- | --- |"]
    for cname in names:
        vals = ORDER.get(cname, ["yes"])
        ref = REF.get(cname, "no")
        for v in vals:
            if v == ref:
                continue
            wc, raw, nc = [], [], []
            for _, rows in runs:
                te = [r for r in rows if r["split"] == "test" and r["crop_id"] in cond]
                d, k = within_class(te, cond, cname, v, ref, a.min_n)
                wc.append(d)
                nc.append(k)
                y = [r["answer"] == r["label"] for r in te if cond[r["crop_id"]][cname] == v]
                n = [r["answer"] == r["label"] for r in te if cond[r["crop_id"]][cname] == ref]
                raw.append(np.mean(y) - np.mean(n) if y and n else np.nan)
            L.append(f"| {cname} | {v} vs {ref} | {np.nanmean(raw):+.1%} | {np.nanmean(wc):+.1%} | {int(np.median(nc))} |")
    # ---- 2. condition-aware abstention (fitted on VAL of each split, scored on TEST)
    res = defaultdict(list)
    coefs = []
    for _, rows in runs:
        va = [r for r in rows if r["split"] == "val" and r["crop_id"] in feat]
        te = [r for r in rows if r["split"] == "test" and r["crop_id"] in feat]
        if len(va) < 200:
            continue
        Xv = np.array([xfeat(r, feat[r["crop_id"]]) for r in va])
        yv = np.array([r["answer"] == r["label"] for r in va], float)
        Xt = np.array([xfeat(r, feat[r["crop_id"]]) for r in te])
        ok = np.array([r["answer"] == r["label"] for r in te])
        f_all, w = logreg(Xv, yv)
        f_conf, _ = logreg(Xv[:, :2], yv)
        coefs.append(w)
        s_all, s_conf, s_raw = f_all(Xt), f_conf(Xt[:, :2]), Xt[:, 0]
        occ = np.array([float(feat[r["crop_id"]]["overlap"]) >= 0.10 for r in te])
        lowc = np.array([float(feat[r["crop_id"]]["contrast"]) < 25 for r in te])
        for nm, sc in (("confidence only (as in FIDES)", s_raw), ("confidence + tier", s_conf), ("confidence + tier + image conditions", s_all)):
            thr = np.quantile(sc, 0.2)
            o = np.argsort(-sc, kind="mergesort")
            res[(nm, "aurc")].append(aurc(sc, ok))
            for cov in (0.9, 0.8, 0.7):
                res[(nm, f"acc@{cov}")].append(ok[o[:int(round(cov * len(o)))]].mean())
            res[(nm, "occ")].append(np.mean(sc[occ] < thr) if occ.any() else np.nan)
            res[(nm, "lowc")].append(np.mean(sc[lowc] < thr) if lowc.any() else np.nan)
    if res:
        L += ["", "## Condition-aware abstention (logistic model of 'answer correct', fitted on VAL, scored on TEST)", "",
              "| Abstention score | AURC | acc @ 90% | acc @ 80% | acc @ 70% | occluded abstained @ 80% | low contrast abstained @ 80% |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for nm in ("confidence only (as in FIDES)", "confidence + tier", "confidence + tier + image conditions"):
            m = lambda k: np.nanmean(res[(nm, k)])
            L.append(f"| {nm} | {m('aurc'):.3f} | {m('acc@0.9'):.1%} | {m('acc@0.8'):.1%} | {m('acc@0.7'):.1%} | "
                     f"{m('occ'):.0%} | {m('lowc'):.0%} |")
        cw = np.mean(coefs, 0)
        L += ["", "Standardised coefficients (mean over splits; positive = more likely correct): " +
              ", ".join(f"{n} {c:+.2f}" for n, c in zip(XNAMES, cw)),
              "Box geometry is available at deployment from the detector; only VAL was used to fit this score.", ""]
    diagnose_occlusion(a, runs, feat, L)
    signature_test(a, runs, feat, L)
    if a.gold and Path(a.gold, "gold2_filled.csv").exists():
        import re
        def nums(t):
            o = set()
            for tok in re.split(r"[,\s;]+", (t or "").strip()):
                m = re.fullmatch(r"(\d+)-(\d+)", tok)
                if m:
                    o |= set(range(int(m.group(1)), int(m.group(2)) + 1))
                elif tok.isdigit():
                    o.add(int(tok))
            return o
        form = {int(r["page"]): (nums(r.get("yes_numbers")), nums(r.get("cant_tell_numbers")))
                for r in csv.DictReader(open(Path(a.gold, "gold2_filled.csv"), encoding="utf-8-sig"))}
        key = list(csv.DictReader(open(Path(a.gold, "gold2_key.csv"), encoding="utf-8")))
        for k in key:
            y, c = form.get(int(k["page"]), (set(), set()))
            k["h"] = "?" if int(k["number"]) in c else ("Y" if int(k["number"]) in y else "N")
        L += ["## The blind check (Step 27) by condition", "",
              "| Condition | value | gold items | 'cannot tell' | vessel-type pages: 'not one of the six' |",
              "| --- | --- | --- | --- | --- |"]
        for cname in names:
            for v in ORDER.get(cname, ["yes", "no"]):
                ks = [k for k in key if k["crop_id"] in cond and cond[k["crop_id"]][cname] == v]
                if not ks:
                    continue
                tx = [k for k in ks if k["task"] == "taxonomy" and k["h"] != "?"]
                L.append(f"| {cname} | {v} | {len(ks)} | {np.mean([k['h'] == '?' for k in ks]):.0%} | "
                         f"{(np.mean([k['h'] == 'Y' for k in tx]) if tx else float('nan')):.0%} ({len(tx)}) |")
    (out / "conditions_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
