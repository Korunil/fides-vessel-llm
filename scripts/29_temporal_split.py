#!/usr/bin/env python
"""
FIDES - Step 29 (v2): temporal splits by capture campaign, and their scoring - CPU only, numpy
===============================================================================================
v1 ordered whole blocks by their median capture time. That did not separate time: the leakage-safe blocks were linked
partly by visual similarity of adjacent frames, so one block can hold frames months apart, and the 'later' test half
overlapped the training dates. v2 splits by CAPTURE CAMPAIGN instead:

  1 campaigns   capture dates are clustered: a new campaign starts where consecutive dates are more than --gap-days
                apart. The report lists each campaign's dates, images and instances per class.
  2 blocks      a block belongs to the campaign holding its timed frames; a block whose frames fall in more than one
                campaign (or that has no readable time) is LEFT OUT, so no sequence crosses the train/test border.
  3 splits      for every campaign with >= --min-share of the images: test = that campaign; train / val = the blocks
                of all other campaigns, halved at random by block (seeded). Folder hold_<campaign>/.
                The report gives the time gap between the test campaign and the nearest training frame (always > 0).

  pooled        THE TABLE TO REPORT: leave-one-campaign-out, pooled. Every timed vessel scored once by the model that
                never saw its campaign, compared on the same vessels with the clean splits; vessels per class and
                campaign, per-class recall both ways with block-bootstrap CIs, evidence properties pooled.
  score         reads Step 22 outputs (evidence_per_crop.csv + _extra.csv) for the campaign splits and, for
                reference, the clean seeds, and reports accuracy, macro-F1, CLASS-STANDARDISED accuracy (per-class
                recall weighted by the clean test-class mix - separates a change of class mix from a change of
                appearance), repair only, tiers, deletion vs control, operator correction, per-class recall.

Usage (from D:\\FIDES):
  python scripts\\29_temporal_split.py build --timestamps D:\\FIDES\\outputs\\timestamps\\timestamps.csv ^
      --groups D:\\FIDES\\data\\splits_F_t60\\groups.csv --leak D:\\FIDES\\outputs\\leakage ^
      --clean D:\\FIDES\\data\\splits_F_t60\\clean\\seed0 --out D:\\FIDES\\data\\splits_campaign
  python scripts\\29_temporal_split.py score --runs <Step 22 folders> --names <labels> --leak D:\\FIDES\\outputs\\leakage ^
      --clean D:\\FIDES\\data\\splits_F_t60\\clean\\seed0 --out D:\\FIDES\\outputs\\temporal_v2
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def nn1(C, cls, img, split):
    tr = np.array([split.get(i) in ("train", "val") for i in img])
    te = np.array([split.get(i) == "test" for i in img])
    if not tr.any() or not te.any():
        return float("nan")
    X = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    Xtr, ytr, yte = X[tr], np.array(cls)[tr], np.array(cls)[te]
    hits = [ytr[(X[te][s:s + 512] @ Xtr.T).argmax(1)] == yte[s:s + 512] for s in range(0, te.sum(), 512)]
    return float(np.concatenate(hits).mean())


def clean_mix(a):
    ids = set(Path(a.clean, "test.txt").read_text().split())
    return Counter(r["cls"] for r in read(Path(a.leak, "crop_index.csv")) if r["img_id"] in ids)


def build(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = {}
    for r in read(a.timestamps):
        if r.get("status") in ("ok", "ok_neighbour") and r.get("datetime"):
            t[r["img_id"]] = datetime.fromisoformat(r["datetime"])
    seq = {r["img_id"]: r["sequence"] for r in read(a.groups)}
    crops = read(Path(a.leak, "crop_index.csv"))
    img = [r["img_id"] for r in crops]
    cls = [r["cls"] for r in crops]
    classes = sorted(set(cls))
    C = np.load(Path(a.leak, "crop_embeddings.npy")).astype(np.float32)

    # 1 campaigns from the calendar dates
    days = sorted({d.date() for d in t.values()})
    camp_of_day, k = {}, 0
    for i, d in enumerate(days):
        if i and (d - days[i - 1]).days > a.gap_days:
            k += 1
        camp_of_day[d] = k
    ncamp = k + 1
    camp_days = defaultdict(list)
    for d, c in camp_of_day.items():
        camp_days[c].append(d)
    name = {c: f"{min(v):%Y%m%d}-{max(v):%m%d}" for c, v in camp_days.items()}

    # 2 blocks -> campaign (single campaign only)
    members = defaultdict(list)
    for im, s in seq.items():
        members[s].append(im)
    bcamp, straddle, untimed = {}, [], []
    for s, ims in members.items():
        cs = {camp_of_day[t[i].date()] for i in ims if i in t}
        if not cs:
            untimed.append(s)
        elif len(cs) > 1:
            straddle.append(s)
        else:
            bcamp[s] = cs.pop()
    nimg = lambda bl: sum(len(members[s]) for s in bl)
    total = len(seq)
    cimg = {c: nimg([s for s, cc in bcamp.items() if cc == c]) for c in range(ncamp)}
    ccls = {c: Counter(cl for cl, im in zip(cls, img) if bcamp.get(seq.get(im)) == c) for c in range(ncamp)}

    L = ["# Temporal splits by capture campaign (v2)", "",
         f"Capture dates clustered into **{ncamp} campaigns** (a gap of more than {a.gap_days} days starts a new one). "
         f"Blocks left out: {len(straddle)} span more than one campaign ({nimg(straddle)} images), {len(untimed)} have no "
         f"readable time ({nimg(untimed)} images); {total - nimg(straddle) - nimg(untimed)} of {total} images remain.", "",
         "| Campaign | dates | days with frames | images | " + " | ".join(classes) + " |",
         "| --- | --- | --- | --- | " + " | ".join("---" for _ in classes) + " |"]
    for c in range(ncamp):
        L.append(f"| {name[c]} | {min(camp_days[c])} to {max(camp_days[c])} | {len(camp_days[c])} | {cimg[c]} | "
                 + " | ".join(str(ccls[c][k_]) for k_ in classes) + " |")
    L.append("")

    # 3 hold-one-campaign-out splits
    rng = np.random.default_rng(a.seed)
    summ = {"campaigns": {name[c]: {"images": cimg[c], "dates": [str(min(camp_days[c])), str(max(camp_days[c]))],
                                    "classes": dict(ccls[c])} for c in range(ncamp)},
            "left_out": {"straddling_blocks": len(straddle), "straddling_images": nimg(straddle),
                         "untimed_blocks": len(untimed), "untimed_images": nimg(untimed)}, "splits": {}}
    kept = sum(cimg.values())
    for c in range(ncamp):
        if cimg[c] < a.min_share * kept:
            L.append(f"Campaign {name[c]} holds {cimg[c] / kept:.0%} of the images (< {a.min_share:.0%}): not used as a test set.")
            continue
        others = [s for s, cc in bcamp.items() if cc != c]
        rng.shuffle(others)
        half = set(others[: len(others) // 2])
        sp = {}
        for s, cc in bcamp.items():
            for im in members[s]:
                sp[im] = "test" if cc == c else ("train" if s in half else "val")
        d = out / f"hold_{name[c]}"
        d.mkdir(exist_ok=True)
        for part in ("train", "val", "test"):
            (d / f"{part}.txt").write_text("\n".join(sorted(i for i, v in sp.items() if v == part)) + "\n")
        (d / "trainval.txt").write_text("\n".join(sorted(i for i, v in sp.items() if v in ("train", "val"))) + "\n")
        te_t = [t[i] for i, v in sp.items() if v == "test" and i in t]
        fit_t = [t[i] for i, v in sp.items() if v != "test" and i in t]
        gap = min(min(abs((x - y).total_seconds()) for y in (min(te_t), max(te_t))) for x in fit_t) / 86400
        cnt = {p: Counter(cl for cl, im in zip(cls, img) if sp.get(im) == p) for p in ("train", "val", "test")}
        acc = nn1(C, cls, img, sp)
        summ["splits"][d.name] = {"gap_days": gap, "nn1": acc, "crops": {p: dict(v) for p, v in cnt.items()}}
        L += [f"## {d.name}", "", f"Test = campaign {name[c]}; train/val = the other campaigns (blocks halved at random). "
              f"Nearest training frame to the test campaign: **{gap:.0f} days** away. 1-NN (DINOv2): **{acc:.1%}**.", "",
              "| Class | train | val | test |", "| --- | --- | --- | --- |"]
        warn = []
        for k_ in classes:
            L.append(f"| {k_} | {cnt['train'][k_]} | {cnt['val'][k_]} | {cnt['test'][k_]} |")
            if cnt["train"][k_] < 30 or cnt["test"][k_] < 30:
                warn.append(k_)
        if warn:
            L.append(f"\nFew instances (< 30) of {', '.join(warn)} in train or test: per-class results for these are not reliable.")
        L.append("")
    if a.clean:
        clean = {}
        for p in ("train", "val", "test"):
            for i in Path(a.clean, f"{p}.txt").read_text().split():
                clean[i] = p
        L.append(f"Reference: clean seed-0 split, 1-NN {nn1(C, cls, img, clean):.1%}.")
    (out / "campaign_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "campaign_summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
    print("\n".join(L))


def score(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mix = clean_mix(a)
    classes = sorted(mix)
    wt = {k: mix[k] / sum(mix.values()) for k in classes}
    names = a.names or [Path(r).name for r in a.runs]
    rows = []
    for nm, d in zip(names, a.runs):
        d = Path(d)
        ex = [r for r in read(d / "evidence_per_crop_extra.csv") if r["split"] == "test"]
        lab = np.array([r["label"] for r in ex])
        ok = np.array([r["answer"] == r["label"] for r in ex])
        okr = np.array([r["repair_answer"] == r["label"] for r in ex])
        A = np.array([r["tier"] == "A" for r in ex])
        rec = {k: ok[lab == k].mean() if (lab == k).any() else np.nan for k in classes}
        pred = np.array([r["answer"] for r in ex])
        f1 = []
        for k in classes:
            tp = ((pred == k) & (lab == k)).sum()
            p_, r_ = tp / max((pred == k).sum(), 1), tp / max((lab == k).sum(), 1)
            f1.append(2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0)
        dl = [(float(r["del_changed"]), float(r["del_ctl"])) for r in ex if r["del_changed"] != ""]
        ti = [(r["answer"] == r["label"], r["tti_answer"] == r["label"]) for r in ex if r["tti_answer"] != ""]
        rows.append({"name": nm, "n": len(ex), "acc": ok.mean(), "macro_f1": float(np.mean(f1)),
                     "std_acc": sum(wt[k] * rec[k] for k in classes if rec[k] == rec[k]) / sum(wt[k] for k in classes if rec[k] == rec[k]),
                     "repair": okr.mean(), "tierA": A.mean(), "accA": ok[A].mean(), "accB": ok[~A].mean() if (~A).any() else np.nan,
                     "del": np.mean([x for x, _ in dl]) if dl else np.nan, "ctl": np.mean([y for _, y in dl]) if dl else np.nan,
                     "tti_n": len(ti), "tti_b": np.mean([x for x, _ in ti]) if ti else np.nan,
                     "tti_a": np.mean([y for _, y in ti]) if ti else np.nan, "recall": rec})
    pct = lambda v: "-" if v != v else f"{100 * v:.1f}"
    L = ["# FIDES on campaign (temporal) splits vs clean splits", "",
         "Class-standardised accuracy = per-class recall weighted by the clean seed-0 test-class mix: it removes the effect of "
         "a different class mix in the test campaign, leaving the change in how each class is recognised.", "",
         "| Split | test crops | accuracy | class-standardised | macro-F1 | repair only | tier A share | tier A / B acc | deletion: cited / control | correction (n): before -> after |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        L.append(f"| {r['name']} | {r['n']} | {pct(r['acc'])} | {pct(r['std_acc'])} | {r['macro_f1']:.3f} | {pct(r['repair'])} | "
                 f"{pct(r['tierA'])} | {pct(r['accA'])} / {pct(r['accB'])} | {pct(r['del'])} / {pct(r['ctl'])} | "
                 f"({r['tti_n']}) {pct(r['tti_b'])} -> {pct(r['tti_a'])} |")
    L += ["", "## Recall per class", "", "| Split | " + " | ".join(classes) + " |", "| --- | " + " | ".join("---" for _ in classes) + " |"]
    for r in rows:
        L.append(f"| {r['name']} | " + " | ".join(pct(r["recall"][k]) for k in classes) + " |")
    (out / "temporal_scores.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def pooled(a):
    """Leave-one-campaign-out, pooled: every timed vessel is scored once, by the model trained WITHOUT its campaign,
    and compared on the SAME vessels with the clean block splits (mean correctness over the seeds where the vessel was
    a test vessel). Reports counts per class and campaign, per-class recall both ways with block-bootstrap CIs."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    blocks = {}
    if a.groups:
        blocks = {r["img_id"]: r["sequence"] for r in read(a.groups)}
    camp, rows = {}, {}
    for d, nm in zip(a.runs, a.names or [Path(r).name for r in a.runs]):
        for r in read(Path(d, "evidence_per_crop_extra.csv")):
            if r["split"] == "test":
                if r["crop_id"] in rows:
                    raise SystemExit(f"{r['crop_id']} is a test vessel in two held-out campaigns")
                rows[r["crop_id"]] = r
                camp[r["crop_id"]] = nm.replace("hold_", "")
    clean = defaultdict(list)
    for d in a.clean_runs:
        for r in read(Path(d, "evidence_per_crop_extra.csv")):
            if r["split"] == "test":
                clean[r["crop_id"]].append(r["answer"] == r["label"])
    ids = sorted(rows)
    paired = [i for i in ids if i in clean]
    lab = {i: rows[i]["label"] for i in ids}
    classes = sorted(set(lab.values()))
    camps = sorted(set(camp.values()))
    okT = {i: float(rows[i]["answer"] == rows[i]["label"]) for i in ids}
    okC = {i: float(np.mean(clean[i])) for i in paired}
    blk = {i: blocks.get(i.rsplit("_", 1)[0], i) for i in ids}

    rng = np.random.default_rng(0)
    bl_of = defaultdict(list)
    for i in paired:
        bl_of[blk[i]].append(i)
    ub = list(bl_of)

    def boot(stat):
        vals = []
        for _ in range(a.boot):
            pick = [j for b in rng.choice(len(ub), len(ub), replace=True) for j in bl_of[ub[b]]]
            vals.append(stat(pick))
        v = np.array(vals, float)
        return np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)

    def recall(sel, ok, k):
        s = [i for i in sel if lab[i] == k]
        return np.mean([ok[i] for i in s]) if s else np.nan

    mix = Counter(lab[i] for i in paired)
    W = {k: 1 / len(classes) for k in classes}      # macro recall: every class counts the same
    stdacc = lambda sel, ok: sum(W[k] * recall(sel, ok, k) for k in classes if recall(sel, ok, k) == recall(sel, ok, k))
    pct = lambda v: "-" if v != v else f"{100 * v:.1f}"

    L = ["# Unseen capture campaign vs clean split, on the same vessels", "",
         "Each timed vessel is scored once, by the model trained without its capture campaign (leave-one-campaign-out), "
         "and compared with how the clean block splits did on the SAME vessel (mean correctness over the seeds in "
         "which it was a test vessel). Differences are unseen-campaign minus clean, in points; 95% CIs by block bootstrap "
         f"({a.boot} replicates).", "",
         "## 1 Vessels held out, by class and campaign", "",
         "| Class | " + " | ".join(camps) + " | total | in both comparisons |",
         "| --- | " + " | ".join("---" for _ in camps) + " | --- | --- |"]
    for k in classes:
        cc = Counter(camp[i] for i in ids if lab[i] == k)
        L.append(f"| {k} | " + " | ".join(str(cc[c]) for c in camps) + f" | {sum(cc.values())} | {mix[k]} |")
    tot = Counter(camp[i] for i in ids)
    L += [f"| **all** | " + " | ".join(str(tot[c]) for c in camps) + f" | {len(ids)} | {len(paired)} |", "",
          "## 2 Recall per class: unseen campaign vs clean split (same vessels)", "",
          "| Class | vessels | unseen campaign | clean split | difference (95% CI) |", "| --- | --- | --- | --- | --- |"]
    summ = {"per_class": {}}
    for k in classes:
        t, c = recall(paired, okT, k), recall(paired, okC, k)
        lo, hi = boot(lambda s, k=k: recall(s, okT, k) - recall(s, okC, k))
        flag = " *" if mix[k] < 100 else ""
        L.append(f"| {k}{flag} | {mix[k]} | {pct(t)} | {pct(c)} | {100 * (t - c):+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}) |")
        summ["per_class"][k] = {"n": mix[k], "unseen": t, "clean": c, "diff_ci": [lo, hi]}
    acc_t, acc_c = np.mean([okT[i] for i in paired]), np.mean([okC[i] for i in paired])
    lo, hi = boot(lambda s: np.mean([okT[i] for i in s]) - np.mean([okC[i] for i in s]))
    slo, shi = boot(lambda s: stdacc(s, okT) - stdacc(s, okC))
    L += ["", "\\* fewer than 100 vessels: read with care.", "",
          "| All vessels | vessels | unseen campaign | clean split | difference (95% CI) |", "| --- | --- | --- | --- | --- |",
          f"| accuracy | {len(paired)} | {pct(acc_t)} | {pct(acc_c)} | {100 * (acc_t - acc_c):+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}) |",
          f"| macro recall (each class weighted equally) | {len(paired)} | {pct(stdacc(paired, okT))} | "
          f"{pct(stdacc(paired, okC))} | {100 * (stdacc(paired, okT) - stdacc(paired, okC)):+.1f} ({100 * slo:+.1f} to {100 * shi:+.1f}) |"]
    summ.update({"n": len(paired), "acc": [acc_t, acc_c, lo, hi]})

    # evidence properties, pooled over the held-out campaigns (all held-out vessels)
    R = [rows[i] for i in ids]
    A = [r for r in R if r["tier"] == "A"]
    B = [r for r in R if r["tier"] == "B"]
    ok = lambda rs: np.mean([r["answer"] == r["label"] for r in rs]) if rs else np.nan
    dl = [(float(r["del_changed"]), float(r["del_ctl"])) for r in R if r["del_changed"] != ""]
    ti = [(r["answer"] == r["label"], r["tti_answer"] == r["label"]) for r in R if r["tti_answer"] != ""]
    rep = np.mean([r["repair_answer"] == r["label"] for r in R])
    L += ["", "## 3 Evidence properties on unseen campaigns (all held-out vessels pooled)", "",
          "| Measure | value |", "| --- | --- |",
          f"| accuracy (FIDES) / repair only | {pct(ok(R))} / {pct(rep)} |",
          f"| tier A share; tier A / tier B accuracy | {pct(len(A) / len(R))}; {pct(ok(A))} / {pct(ok(B))} |",
          f"| deletion: cited / matched control (vessels) | {pct(np.mean([x for x, _ in dl]))} / {pct(np.mean([y for _, y in dl]))} ({len(dl)}) |",
          f"| operator correction (annotated vessels) | {pct(np.mean([x for x, _ in ti]))} -> {pct(np.mean([y for _, y in ti]))} ({len(ti)}) |"]
    (out / "campaign_pooled.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "campaign_pooled.json").write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("build", "score", "pooled"))
    ap.add_argument("--timestamps")
    ap.add_argument("--groups")
    ap.add_argument("--leak", required=True)
    ap.add_argument("--clean", required=True, help="clean seed-0 split folder (1-NN reference; test-class mix for scoring)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gap-days", type=int, default=7)
    ap.add_argument("--min-share", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--clean-runs", nargs="*", default=[], help="pooled: Step 22 outputs of the clean seeds")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    {"build": build, "score": score, "pooled": pooled}[a.action](a)


if __name__ == "__main__":
    main()
