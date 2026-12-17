#!/usr/bin/env python
"""
FIDES - Step 32: export the data behind Figs. 4, 6 and 7 (CPU only, numpy; nothing is retrained)
================================================================================================
Writes, into --out:

  fig4_logit_lens.csv     one row per layer of Qwen3-VL-2B (final-prompt-token state, seed-0 test crops):
                          layer, linear-probe accuracy (Step 11), word-readout accuracy (logit lens, Step 21 method),
                          share of crops read as each of the six classes, agreement with the model's real first choice.
  per_crop_figures.csv    one row per TEST crop per clean split (seed 0-4), from the final FIDES runs (Step 22):
                          seed, crop_id, img_id, block, label, answer, correct, confidence, tier,
                          covered_share, covering_class, n_vessels, truncated, contrast, luminance,
                          score_conf_tier, score_conf_tier_conditions   (the two comparison abstention scores of Step 28:
                          logistic models fitted on that split's VAL crops, scored on its TEST crops)
  examples/               full frames (JPG) + box annotations (XML) for --n-examples test crops where the covering vessel
                          is of another class and the model named that class (largest covered share first, one per image),
                          with examples.csv listing them (target box index, covering box index, labels, answer, seed).

Usage (from D:\\FIDES):
  python scripts\\32_figure_data.py --out D:\\FIDES\\outputs\\figure_data
(defaults point at the standard D:\\FIDES folders; see --help)
"""
import argparse
import csv
import importlib.util
import json
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def lens_table(a, CL):
    lw = np.load(Path(a.lens) / "lens_weights.npz")
    E, w, eps, owner = lw["E"].astype(np.float64), lw["norm_w"].astype(np.float64), float(lw["eps"]), lw["owner"]
    K = len(CL)
    parts = [np.load(f) for f in sorted((Path(a.readout) / "chunks").glob("chunk_*.npz"))]
    rid = np.concatenate([p["crop_id"] for p in parts])
    LP = np.concatenate([p["cand_lp"] for p in parts]).astype(np.float64)
    real = np.stack([np.logaddexp.reduce(LP[:, owner == k], axis=1) for k in range(K)], 1).argmax(1)
    realpos = {c: i for i, c in enumerate(rid)}
    lay = [np.load(f) for f in sorted(Path(a.layers, "chunks").glob("chunk_*.npz"))]
    ids = np.concatenate([p["crop_id"] for p in lay])
    crops = {r["crop_id"]: r for r in read(Path(a.leak, "crop_index.csv"))}
    test = set(Path(a.clean, "seed0", "test.txt").read_text().split())
    te = np.array([crops[c]["img_id"] in test and c in realpos for c in ids])
    y = np.array([CL.index(crops[c]["cls"]) for c in ids])
    rc = np.array([real[realpos[c]] if c in realpos else -1 for c in ids])
    probe = {}
    cands = [Path(a.probe_summary)] if a.probe_summary else []
    cands.append(Path(a.layers) / "layer_probe_summary.json")
    found = sorted(Path(a.outputs).rglob("layer_probe_summary.json"), key=lambda q: ("seed0" not in str(q).lower(), len(str(q))))
    cands += found
    for pf in cands:
        if pf.exists():
            probe = json.loads(pf.read_text(encoding="utf-8")).get("layers", {})
            if any(k.startswith("last_") for k in probe):
                print(f"probe accuracies from {pf}")
                break
            probe = {}
    if not probe:
        print("no layer_probe_summary.json with last_L* layers found: probe_acc left empty (use --probe-summary)")

    def readout(H, normalise):
        if normalise:
            H = H / np.sqrt((H ** 2).mean(1, keepdims=True) + eps) * w
        lg = H @ E.T
        return np.stack([np.logaddexp.reduce(lg[:, owner == k], axis=1) for k in range(K)], 1)

    keys = sorted([k for k in lay[0].files if k.startswith("last_")], key=lambda s: int(s.split("L")[1]))
    rows = []
    for k in keys:
        H = np.concatenate([p[k] for p in lay]).astype(np.float64)
        best = None
        for nz in ([True] if k != keys[-1] else [True, False]):      # same rule as Step 21 for the last layer
            p = readout(H, nz).argmax(1)
            agr = (p[te] == rc[te]).mean()
            if best is None or agr > best[0]:
                best = (agr, p)
        agr, p = best
        r = {"layer": int(k.split("L")[1]), "probe_acc": probe.get(k, ""), "readout_acc": round(float((p[te] == y[te]).mean()), 4),
             "agrees_with_model": round(float(agr), 4), "n_test_crops": int(te.sum())}
        for j, c in enumerate(CL):
            r["share_" + c.replace(" ", "_")] = round(float((p[te] == j).mean()), 4)
        rows.append(r)
    return rows


def boxes_of(voc, img):
    root = ET.parse(voc / "Annotations" / f"{img}.xml").getroot()
    return [(o.findtext("name"), [float(o.find("bndbox").findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax")])
            for o in root.findall("object")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default=r"D:\FIDES\outputs\seeds")
    ap.add_argument("--run", default="evidence_v3", help="Step 22 output folder name inside each seed folder")
    ap.add_argument("--conditions", default=r"D:\FIDES\outputs\conditions\conditions.csv", help="Step 28 conditions.csv")
    ap.add_argument("--groups", default=r"D:\FIDES\data\splits_F_t60\groups.csv")
    ap.add_argument("--clean", default=r"D:\FIDES\data\splits_F_t60\clean")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--voc", default=r"D:\FIDES\data\SeaShips7000")
    ap.add_argument("--lens", default=r"D:\FIDES\outputs\lens_qwen3vl2b")
    ap.add_argument("--readout", default=r"D:\FIDES\outputs\readout_qwen3vl2b")
    ap.add_argument("--layers", default=r"D:\FIDES\outputs\layers_qwen3vl2b")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--probe-summary", help="Step 11 layer_probe_summary.json (seed 0); default: searched under --outputs")
    ap.add_argument("--outputs", default=r"D:\FIDES\outputs", help="where to search for the probe summary")
    ap.add_argument("--lens-only", action="store_true", help="write fig4_logit_lens.csv only")
    ap.add_argument("--n-examples", type=int, default=6)
    ap.add_argument("--skip-lens", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    C28 = load(Path(a.scripts) / "28_data_conditions.py", "c28")
    CL = C28.CLASSES
    voc = C28.find_voc(a.voc)

    # ---------- Fig. 4
    if not a.skip_lens:
        if (Path(a.lens) / "lens_weights.npz").exists():
            rows = lens_table(a, CL)
            with open(out / "fig4_logit_lens.csv", "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
            print(f"fig4_logit_lens.csv: {len(rows)} layers")
        else:
            print(f"Fig. 4 skipped: {Path(a.lens) / 'lens_weights.npz'} not found (run Step 21 export first)")

    if a.lens_only:
        return
    # ---------- Figs. 6 and 7
    feat = {r["crop_id"]: r for r in read(a.conditions)}
    blk = {r["img_id"]: r.get("sequence", r["img_id"]) for r in read(a.groups)}
    seed_dirs = sorted(Path(a.seeds).glob("seed*"))
    per, cover_cache = [], {}

    def covering(c):
        if c not in cover_cache:
            img, k = c.rsplit("_", 1)
            bx = boxes_of(voc, img)
            x1, y1, x2, y2 = bx[int(k)][1]
            area = max(1.0, (x2 - x1) * (y2 - y1))
            best = (-1, 0.0, "")
            for j, (nm, (u1, v1, u2, v2)) in enumerate(bx):
                if j != int(k):
                    cov = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1)) / area
                    if cov > best[1]:
                        best = (j, cov, nm)
            cover_cache[c] = best
        return cover_cache[c]

    name_map = {}                                      # VOC object names -> the six class names used by FIDES
    for c in CL:
        name_map[c] = c
        name_map[c.replace(" ", "_")] = c
    for sd in seed_dirs:
        f = sd / a.run / "evidence_per_crop.csv"
        if not f.exists():
            print(f"missing {f}; skipped")
            continue
        rows = [r for r in read(f) if r["crop_id"] in feat]
        va = [r for r in rows if r["split"] == "val"]
        te = [r for r in rows if r["split"] == "test"]
        Xv = np.array([C28.xfeat(r, feat[r["crop_id"]]) for r in va])
        yv = np.array([r["answer"] == r["label"] for r in va], float)
        Xt = np.array([C28.xfeat(r, feat[r["crop_id"]]) for r in te])
        f_all, _ = C28.logreg(Xv, yv)
        f_ct, _ = C28.logreg(Xv[:, :2], yv)
        s_all, s_ct = f_all(Xt), f_ct(Xt[:, :2])
        for r, sa, sc in zip(te, s_all, s_ct):
            c = r["crop_id"]
            img = c.rsplit("_", 1)[0]
            j, cov, nm = covering(c)
            ft = feat[c]
            per.append({"seed": sd.name.replace("seed", ""), "crop_id": c, "img_id": img, "block": blk.get(img, ""),
                        "label": r["label"], "answer": r["answer"], "correct": int(r["answer"] == r["label"]),
                        "confidence": r["p_answer"], "tier": r["tier"], "covered_share": ft["overlap"],
                        "covering_box": j if cov > 0 else "", "covering_class": name_map.get(nm, nm) if cov > 0 else "",
                        "n_vessels": ft["n_vessels"], "truncated": ft["truncated"], "contrast": ft["contrast"],
                        "luminance": ft["lum"], "score_conf_tier": f"{sc:.5f}", "score_conf_tier_conditions": f"{sa:.5f}"})
        print(f"{sd.name}: {len(te)} test crops")
    with open(out / "per_crop_figures.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(per[0]))
        wr.writeheader()
        wr.writerows(per)
    print(f"per_crop_figures.csv: {len(per)} rows")

    # ---------- Fig. 6b examples: the model named the covering vessel's class
    cand = [p for p in per if p["covering_class"] and p["covering_class"] != p["label"] and p["answer"] == p["covering_class"]]
    cand.sort(key=lambda p: -float(p["covered_share"]))
    ex, seen = [], set()
    for p in cand:
        if p["img_id"] in seen:
            continue
        seen.add(p["img_id"])
        ex.append(p)
        if len(ex) >= a.n_examples:
            break
    ed = out / "examples"
    ed.mkdir(exist_ok=True)
    for p in ex:
        shutil.copy2(voc / "JPEGImages" / f"{p['img_id']}.jpg", ed / f"{p['img_id']}.jpg")
        shutil.copy2(voc / "Annotations" / f"{p['img_id']}.xml", ed / f"{p['img_id']}.xml")
    with open(ed / "examples.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["img_id", "crop_id", "target_box_index", "covering_box_index", "label", "covering_class", "answer",
                     "covered_share", "seed"])
        for p in ex:
            wr.writerow([p["img_id"], p["crop_id"], p["crop_id"].rsplit("_", 1)[1], p["covering_box"], p["label"],
                         p["covering_class"], p["answer"], p["covered_share"], p["seed"]])
    print(f"examples: {len(ex)} frames copied to {ed} (from {len(cand)} candidate crops)")


if __name__ == "__main__":
    main()
