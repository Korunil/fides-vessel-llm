#!/usr/bin/env python
"""
FIDES - Step 02c: collect the Data-section tables from Step 02 outputs
=====================================================================

Reads only files written by 02_clean_splits.py (no recomputation) and writes one
Markdown file with every number the Data section still needs:

  T1  Instances per class in train / val / test (block-based split), mean over seeds,
      with min-max across seeds and % of the class
  T2  Linear-probe recall per class: official vs block-based (mean +- std over seeds)
  T3  Sensitivity of the linking parameters: blocks, single-image blocks,
      NN within 10 indices, linear-probe accuracy (all runs with the same, final code)

Usage (from D:\\FIDES):
    python scripts\\02c_collect_tables.py --adopted D:\\FIDES\\data\\splits_A_id92 ^
        --sens D:\\FIDES\\data\\splits_w3_c85 D:\\FIDES\\data\\splits_A_id92 D:\\FIDES\\data\\splits_w10_c70 ^
        --out D:\\FIDES\\outputs\\data_section_tables.md

Pure csv/json (no numpy, no torch).
"""
import argparse
import csv
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

SPLITS = ("train", "val", "test")


def mean_sd(v):
    v = [float(x) for x in v]
    return st.mean(v), (st.pstdev(v) if len(v) > 1 else 0.0)


def pct(m, s):
    return f"{100 * m:.1f} ± {100 * s:.1f}%"


def load(folder: Path):
    summ = json.loads((folder / "summary_02.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(folder / "results_per_seed.csv", encoding="utf-8")))
    return summ, rows


def table_counts(summ):
    counts = summ.get("split_counts_crops_per_class")
    if not counts:
        return "_split_counts_crops_per_class missing: re-run 02_clean_splits.py (final version)._\n"
    clean = {k: v for k, v in counts.items() if k.startswith("clean_")}
    classes = [c for c in summ["classes"]]
    out = ["| Class | Train | Val | Test | Total | Test share of class |",
           "| --- | --- | --- | --- | --- | --- |"]
    tot_split = Counter()
    for c in classes:
        cells, test_share = [], []
        total = None
        for s in SPLITS:
            vals = [clean[k][s][c] for k in sorted(clean)]
            m = st.mean(vals)
            tot_split[s] += m
            cells.append(f"{m:,.0f}" + (f" ({min(vals):,}–{max(vals):,})" if min(vals) != max(vals) else ""))
        totals = [sum(clean[k][s][c] for s in SPLITS) for k in sorted(clean)]
        total = totals[0]
        shares = [clean[k]["test"][c] / max(1, sum(clean[k][s][c] for s in SPLITS)) for k in sorted(clean)]
        sm, ss = mean_sd(shares)
        out.append(f"| {c} | {' | '.join(cells)} | {total:,} | {100 * sm:.1f}% |")
    imgs = [f"{st.mean([clean[k][s]['(images)'] for k in sorted(clean)]):,.0f}" for s in SPLITS]
    out.append(f"| **Images** | {' | '.join(imgs)} | {sum(clean[sorted(clean)[0]][s]['(images)'] for s in SPLITS):,} | |")
    out.append(f"\nValues: mean over {len(clean)} seeds (min–max where seeds differ). Target test share: 50.0%.")
    return "\n".join(out) + "\n"


def table_recall(summ, rows):
    classes = summ["classes"]
    off = [r for r in rows if r["split"] == "official"]
    cl = [r for r in rows if r["split"] == "clean"]
    if not cl or f"recall[{classes[0]}]" not in cl[0]:
        return "_Probe recall missing (was --no-probe used?)._\n"
    out = ["| Class | Official split | Block-based split (mean ± SD) | Change (points) |",
           "| --- | --- | --- | --- |"]
    for c in classes:
        k = f"recall[{c}]"
        o = float(off[0][k])
        m, s = mean_sd([r[k] for r in cl])
        out.append(f"| {c} | {100 * o:.1f}% | {pct(m, s)} | {100 * (m - o):+.1f} |")
    for k, lab in (("probe_acc", "Accuracy"), ("probe_macro_f1", "Macro-F1")):
        o = float(off[0][k])
        m, s = mean_sd([r[k] for r in cl])
        if k == "probe_acc":
            out.append(f"| **{lab}** | {100 * o:.1f}% | {pct(m, s)} | {100 * (m - o):+.1f} |")
        else:
            out.append(f"| **{lab}** | {o:.3f} | {m:.3f} ± {s:.3f} | {m - o:+.3f} |")
    return "\n".join(out) + "\n"


def sens_row(folder: Path):
    summ, rows = load(folder)
    p = summ["params"]
    groups = list(csv.DictReader(open(folder / "groups.csv", encoding="utf-8")))
    sizes = Counter(g["sequence"] for g in groups)
    single = sum(1 for v in sizes.values() if v == 1)
    cl = [r for r in rows if r["split"] == "clean"]
    nn = mean_sd([r["frac_id_gap_le_10"] for r in cl])
    s95 = mean_sd([r["frac_sim_ge_0.95"] for r in cl])
    knn = mean_sd([r["nn1_acc"] for r in cl])
    acc = mean_sd([r["probe_acc"] for r in cl]) if "probe_acc" in cl[0] else None
    bal = max(float(r["class_balance_max_err"]) for r in cl)
    t60 = pct(*mean_sd([r["time_le_60s"] for r in cl])) if cl[0].get("time_le_60s") not in (None, "") else "—"
    tg = p.get("time_gap") or 0
    setting = f"{p['window']}; ≥ {p['tau_crop']:.2f}; ≥ {p['tau_frame']:.2f}; " + (f"{tg:g} s" if tg else "none")
    return (f"| {setting} | {len(sizes):,} | {single:,} | "
            f"{pct(*nn)} | {pct(*s95)} | {t60} | {pct(*knn)} | {pct(*acc) if acc else '—'} | {100 * bal:.1f}% |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adopted", required=True, type=Path)
    ap.add_argument("--sens", nargs="+", type=Path, default=[])
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    summ, rows = load(a.adopted)
    parts = [f"# FIDES Data-section tables\n\nAdopted split folder: `{a.adopted}`\n",
             "## T1 Instances per class and split (block-based)\n", table_counts(summ),
             "## T2 Linear-probe recall per class\n", table_recall(summ, rows)]
    off = [r for r in rows if r["split"] == "official"]
    cl = [r for r in rows if r["split"] == "clean"]
    if cl and cl[0].get("time_le_60s") not in (None, ""):
        t = ["| Test instances whose nearest train/val frame was captured within | Official split | Block-based split |",
             "| --- | --- | --- |"]
        for k, lab in (("time_le_10s", "10 s"), ("time_le_60s", "60 s"), ("time_le_300s", "5 min")):
            t.append(f"| {lab} | {100 * float(off[0][k]):.1f}% | {pct(*mean_sd([r[k] for r in cl]))} |")
        t.append(f"| (test instances with a readable capture time) | {100 * float(off[0]['time_coverage']):.1f}% | "
                 f"{pct(*mean_sd([r['time_coverage'] for r in cl]))} |")
        parts += ["## T4 Capture-time proximity of test to training frames\n", "\n".join(t) + "\n"]
    if a.sens:
        parts += ["## T3 Sensitivity to linking parameters (block-based split)\n",
                  "| Window; instance cos; frame cos; time gap | Blocks | Single-image blocks | NN within 10 indices | "
                  "NN cos ≥ 0.95 | Test within 60 s of train | 1-NN accuracy | Linear-probe accuracy | "
                  "Worst class-balance error |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        parts += [sens_row(f) for f in a.sens]
        parts.append("")
    text = "\n".join(parts)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text, encoding="utf-8")
    # Windows consoles (cp1252) cannot print symbols such as the >= sign; the file above is UTF-8.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(text)
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
