#!/usr/bin/env python
"""
FIDES - Step 54: does putting near-duplicate frames back into training restore the official-split accuracy?
(CPU, seconds; a direct test of the leakage claim)
==========================================================================================================
The official-to-block drop could come from near-duplicate frames (leakage) or from the block test sets being
harder in other ways. This step changes only the first. For each block split, every --every-th image of every test
block (capture passage, groups.csv; images ordered by capture time, else by id; hand-annotated images never moved)
is taken out of the test set, and three splits are written that share the SAME remaining test images:

  ctrl   training and validation as in the block split
  leak   the taken images added to training (frames seconds away from the remaining test frames: leakage put back)
  size   as many validation images moved to training instead (same training size, no leakage)

build   writes <out>\\seedK_ctrl, seedK_leak, seedK_size (train.txt, val.txt, test.txt) and inject_build.json
report  reads Step 51 predictions (preds_injK_*.csv) and, if given, Step 22 runs on these splits, and writes
        inject_report.md: accuracy on the shared test images, leak - ctrl and size - ctrl per method, and the share of
        test images with a training frame within 60 s.
If leakage drives the drop, 'leak' moves towards the official-split accuracy and 'size' stays near 'ctrl'.

Usage (from D:\\FIDES): see RUN.md, section 11.
"""
import argparse
import bisect
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

MODELS = ("nn1_dinov2_base", "probe_dinov2_base", "probe_dinov2_giant", "probe_llm")
NAMES = {"nn1_dinov2_base": "1-NN, DINOv2-base", "probe_dinov2_base": "Linear probe, DINOv2-base",
         "probe_dinov2_giant": "Linear probe, DINOv2-giant", "probe_llm": "Linear probe, Qwen3-VL-2B hidden state",
         "fides": "FIDES", "repair": "Feature-matched repair", "route": "Evidence route alone"}


def read_split(d):
    return {s: Path(d, f"{s}.txt").read_text().split() for s in ("train", "val", "test")}


def times(path):
    t = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r.get("status") in ("ok", "ok_neighbour") and r.get("datetime"):
            t[r["img_id"]] = datetime.fromisoformat(r["datetime"]).timestamp()
    return t


def within(test, ref, tm, s=60):
    ref = sorted(tm[i] for i in ref if i in tm)
    n = k = 0
    for i in test:
        if i in tm and ref:
            j = bisect.bisect_left(ref, tm[i])
            g = min(abs(tm[i] - ref[q]) for q in (j - 1, j) if 0 <= q < len(ref))
            n += 1
            k += g <= s
    return k / n if n else float("nan")


def build(a):
    blk = {r["img_id"]: r.get("sequence", r["img_id"]) for r in csv.DictReader(open(a.groups, encoding="utf-8"))}
    tm = times(a.timestamps)
    annotated = set()
    for d in a.ann:
        for name in ("key.csv", "pilot_key.csv"):
            if Path(d, name).exists():
                annotated |= {r["img_id"] for r in csv.DictReader(open(Path(d, name), encoding="utf-8"))}
    rng = np.random.default_rng(a.seed)
    info = {}
    for k in a.seeds:
        sp = read_split(Path(a.split_root) / f"seed{k}")
        by = {}
        for i in sp["test"]:
            by.setdefault(blk.get(i, i), []).append(i)
        moved = []
        for b, imgs in by.items():
            imgs = sorted(imgs, key=lambda i: (tm.get(i, float("inf")), i))
            moved += [i for j, i in enumerate(imgs) if j % a.every == a.every // 2 and i not in annotated]
        mset = set(moved)
        rest = [i for i in sp["test"] if i not in mset]
        vmove = set(rng.choice(sp["val"], size=min(len(moved), len(sp["val"])), replace=False).tolist())
        out = {"ctrl": (sp["train"], sp["val"]), "leak": (sp["train"] + moved, sp["val"]),
               "size": (sp["train"] + sorted(vmove), [i for i in sp["val"] if i not in vmove])}
        for nm, (tr, va) in out.items():
            d = Path(a.out) / f"seed{k}_{nm}"
            d.mkdir(parents=True, exist_ok=True)
            for s, ids in (("train", tr), ("val", va), ("test", rest)):
                (d / f"{s}.txt").write_text("\n".join(ids) + "\n")
        info[f"seed{k}"] = {"test_blocks": len(by), "moved": len(moved), "test_left": len(rest),
                            "train": len(sp["train"]), "within60_ctrl": within(rest, sp["train"] + sp["val"], tm),
                            "within60_leak": within(rest, sp["train"] + moved + sp["val"], tm)}
        print(f"seed{k}: {len(moved)} test images moved from {len(by)} blocks; {len(rest)} test images left; within 60 s "
              f"of a training/validation frame: ctrl {info[f'seed{k}']['within60_ctrl']:.1%}, "
              f"leak {info[f'seed{k}']['within60_leak']:.1%}")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "inject_build.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


def report(a):
    info = json.loads((Path(a.splits) / "inject_build.json").read_text(encoding="utf-8"))
    runs = dict(s.split("=", 1) for s in a.run)
    res = {}
    for k in a.seeds:
        for cond in ("ctrl", "leak", "size"):
            f = Path(a.baselines) / f"preds_inj{k}_{cond}.csv"
            if f.exists():
                for r in csv.DictReader(open(f, encoding="utf-8")):
                    for m in MODELS:
                        if r.get(m):
                            res.setdefault((m, k, cond), []).append(r[m] == r["label"])
            d = runs.get(f"inj{k}_{cond}")
            if d and Path(d, "evidence_per_crop_extra.csv").exists():
                for r in csv.DictReader(open(Path(d, "evidence_per_crop_extra.csv"), encoding="utf-8")):
                    if r["split"] == "test":
                        res.setdefault(("fides", k, cond), []).append(r["answer"] == r["label"])
                        res.setdefault(("repair", k, cond), []).append(r["repair_answer"] == r["label"])
                        res.setdefault(("route", k, cond), []).append(r["cue_only_answer"] == r["label"])
    L = ["# Step 54 - leakage put back: same test images, near-duplicate frames added to training", "",
         "| Split | test blocks | images moved to training | test images left | within 60 s of a training/validation "
         "frame: ctrl / leak |", "| --- | --- | --- | --- | --- |"]
    for k in a.seeds:
        i = info.get(f"seed{k}")
        if i:
            L.append(f"| seed{k} | {i['test_blocks']} | {i['moved']} | {i['test_left']} | {i['within60_ctrl']:.1%} / "
                     f"{i['within60_leak']:.1%} |")
    L += ["", "| Method | splits | ctrl | size (same training size, no leakage) | leak | leak - ctrl (points; per split) | "
              "size - ctrl |", "| --- | --- | --- | --- | --- | --- | --- |"]
    out = {}
    for m in list(MODELS) + ["fides", "repair", "route"]:
        ks = [k for k in a.seeds if all((m, k, c) in res for c in ("ctrl", "leak", "size"))]
        if not ks:
            continue
        acc = {c: [np.mean(res[(m, k, c)]) for k in ks] for c in ("ctrl", "leak", "size")}
        dl = [100 * (x - y) for x, y in zip(acc["leak"], acc["ctrl"])]
        ds = [100 * (x - y) for x, y in zip(acc["size"], acc["ctrl"])]
        out[m] = {c: acc[c] for c in acc}
        L.append(f"| {NAMES[m]} | {len(ks)} | {100 * np.mean(acc['ctrl']):.1f} | {100 * np.mean(acc['size']):.1f} | "
                 f"{100 * np.mean(acc['leak']):.1f} | {np.mean(dl):+.1f} ({', '.join(f'{x:+.1f}' for x in dl)}) | "
                 f"{np.mean(ds):+.1f} |")
    L += ["", "Official-split accuracy for reference (Table 2): 1-NN 97.2, DINOv2-base probe 93.6, DINOv2-giant probe "
              "94.7, hidden-state probe 90.5, FIDES 95.8. Only one image in every few of each test passage is put back, so "
              "'leak' is expected to move towards these values, not to reach them."]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "inject_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (Path(a.out) / "inject_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("build", "report"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-root", help="build: folder holding seed0 ... seed4 of the block split")
    ap.add_argument("--groups")
    ap.add_argument("--timestamps")
    ap.add_argument("--ann", nargs="*", default=[])
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2", "3", "4"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", help="report: the build --out folder")
    ap.add_argument("--baselines", help="report: Step 51 --out folder")
    ap.add_argument("--run", action="append", default=[], help='report: "injK_cond=Step 22 run folder"')
    a = ap.parse_args()
    {"build": build, "report": report}[a.action](a)


if __name__ == "__main__":
    main()
