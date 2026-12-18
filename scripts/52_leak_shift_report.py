#!/usr/bin/env python
"""
FIDES - Step 52: leakage, time to the nearest training frame, and shift for every method (CPU, seconds)
======================================================================================================
Reads the per-vessel answers of Step 51 (preds_<name>.csv), the Step 22 runs of FIDES on the same splits
(evidence_per_crop.csv / evidence_per_crop_extra.csv: FIDES answer, the feature-matched repair, the evidence route
alone), the zero-shot plain answers (Step 05 JSONL) and the timestamps (Step 03), and writes leak_shift.md:

  1 Leakage   test accuracy on the official split and on the block splits (mean, SD), difference, per method
  2 Gap       accuracy by the time from each timed test image to its nearest training or validation frame (any camera),
              official split and the five block splits pooled; if leakage drives the official accuracy, accuracy falls
              with the gap and the two splits agree within a gap bin (gap_accuracy.png)
  3 Shift     pooled accuracy on unseen campaigns and unseen cameras per method, and the zero-shot model on the same
              vessels
  4 Paired    FIDES minus the DINOv2-giant probe on the same vessels (block splits, campaigns, cameras): block-bootstrap
              95% interval
  5 Route     the evidence route alone (fitted on its own; cue_only_answer) and inside FIDES (evidence_route), and its
              simulated correction (tti_cbm_before / after of the chosen mode in evidence_summary.json)

Usage (from D:\\FIDES): see RUN.md, section 11.
"""
import argparse
import bisect
import csv
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import numpy as np

BASE = ("nn1_dinov2_base", "probe_dinov2_base", "probe_dinov2_giant", "probe_llm")
RUNM = ("fides", "repair", "route_alone", "route_in_fides")
NAMES = {"nn1_dinov2_base": "1-NN, DINOv2-base", "probe_dinov2_base": "Linear probe, DINOv2-base",
         "probe_dinov2_giant": "Linear probe, DINOv2-giant", "probe_llm": "Linear probe, Qwen3-VL-2B hidden state",
         "fides": "FIDES", "repair": "Feature-matched repair (no evidence route)",
         "route_alone": "Evidence route alone (cue_only_answer)", "route_in_fides": "Evidence route inside FIDES",
         "zero_shot": "Zero-shot generation (plain)"}
BINS = [(0, 2, "0-2 s"), (2, 10, "2-10 s"), (10, 60, "10-60 s"), (60, 600, "1-10 min"), (600, 3600, "10-60 min"),
        (3600, float("inf"), "> 1 h")]


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan)
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baselines", required=True, help="Step 51 --out folder")
    ap.add_argument("--official", default="official")
    ap.add_argument("--block", nargs="+", default=["seed0", "seed1", "seed2", "seed3", "seed4"])
    ap.add_argument("--campaign", nargs="*", default=[])
    ap.add_argument("--loco", nargs="*", default=[])
    ap.add_argument("--split", action="append", default=[], help='"name=split folder" (as in Step 51; for the gap)')
    ap.add_argument("--run", action="append", default=[], help='"name=Step 22 FIDES run folder on that split"')
    ap.add_argument("--zs", help="zero-shot plain JSONL covering the test vessels (Step 05)")
    ap.add_argument("--timestamps", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    bl = Path(a.baselines)
    split_dir = dict(s.split("=", 1) for s in a.split)
    run_dir = dict(s.split("=", 1) for s in a.run)
    blk = {r["img_id"]: r.get("sequence", r["img_id"]) for r in csv.DictReader(open(a.groups, encoding="utf-8"))}

    # ------------------------------------------------------------------ answers per split: crop -> {model: answer}
    def answers(name):
        A, lab, img = {}, {}, {}
        f = bl / f"preds_{name}.csv"
        if f.exists():
            for r in csv.DictReader(open(f, encoding="utf-8")):
                lab[r["crop_id"]], img[r["crop_id"]] = r["label"], r["img_id"]
                A[r["crop_id"]] = {m: r[m] for m in BASE if r.get(m)}
        d = run_dir.get(name)
        if d and Path(d, "evidence_per_crop_extra.csv").exists():
            for r in csv.DictReader(open(Path(d, "evidence_per_crop_extra.csv"), encoding="utf-8")):
                if r["split"] != "test":
                    continue
                lab.setdefault(r["crop_id"], r["label"])
                A.setdefault(r["crop_id"], {}).update({"fides": r["answer"], "repair": r["repair_answer"],
                                                       "route_alone": r["cue_only_answer"]})
            for r in csv.DictReader(open(Path(d, "evidence_per_crop.csv"), encoding="utf-8")):
                if r["split"] == "test" and r["crop_id"] in A:
                    A[r["crop_id"]]["route_in_fides"] = r["evidence_route"]
        return A, lab, img

    zs = {}
    if a.zs and Path(a.zs).exists():
        spec = importlib.util.spec_from_file_location("zs05", Path(a.scripts) / "05_zeroshot_vlm.py")
        Z = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(Z)
        for l in open(a.zs, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                zs[r["crop_id"]] = Z.parse("plain", r.get("raw", ""))["label"] or ""

    S = {}
    for name in [a.official] + a.block + a.campaign + a.loco:
        A, lab, img = answers(name)
        if A:
            for c in A:
                if c in zs:
                    A[c]["zero_shot"] = zs[c]
            S[name] = (A, lab, img)
    if not S:
        raise SystemExit("no answers found; run Step 51 first")
    crop_img = {}
    for A, lab, img in S.values():
        crop_img.update(img)

    def acc(name, m, crops=None):
        A, lab, _ = S[name]
        cs = [c for c in (crops if crops is not None else A) if m in A.get(c, {})]
        return (np.mean([A[c][m] == lab[c] for c in cs]) if cs else np.nan), len(cs)

    models = list(BASE) + list(RUNM) + ["zero_shot"]
    pc = lambda x: "-" if x is None or np.isnan(x) else f"{100 * x:.1f}"
    L = ["# Step 52 - leakage, time to the nearest training frame, and shift, per method", ""]
    res = {}

    # ------------------------------------------------------------------ 1 leakage
    L += ["## 1 Official split versus block splits", "",
          "| Method | official | block splits (mean ± SD) | difference (points) | block test vessels per split |",
          "| --- | --- | --- | --- | --- |"]
    res["leakage"] = {}
    for m in models:
        o = acc(a.official, m) if a.official in S else (np.nan, 0)
        bs = [acc(n, m) for n in a.block if n in S]
        bv = [x for x, n_ in bs if n_ > 0]
        if np.isnan(o[0]) and not bv:
            continue
        mu, sd = (np.mean(bv), np.std(bv, ddof=1) if len(bv) > 1 else 0.0) if bv else (np.nan, np.nan)
        res["leakage"][m] = {"official": o[0], "official_n": o[1], "block": bv, "block_mean": mu}
        L.append(f"| {NAMES[m]} | {pc(o[0])} (n={o[1]}) | {pc(mu)} ± {pc(sd)} ({len(bv)} splits) | "
                 f"{'-' if np.isnan(o[0]) or np.isnan(mu) else f'{100 * (mu - o[0]):+.1f}'} | "
                 f"{', '.join(str(n_) for _, n_ in bs)} |")
    L += ["", "Check: the rows already in the paper should reproduce Table 2 (1-NN 97.2 / 78.5, DINOv2-base probe "
              "93.6 / 80.7, hidden-state probe 90.5 / 82.3, FIDES 95.8 / 83.3) and the DINOv2-giant probe 83.7 on the "
              "block splits. Zero-shot is untrained: its row compares the same model on two sets of test vessels.", ""]

    # ------------------------------------------------------------------ 2 gap
    tm = {}
    for r in csv.DictReader(open(a.timestamps, encoding="utf-8")):
        if r.get("status") in ("ok", "ok_neighbour") and r.get("datetime"):
            tm[r["img_id"]] = datetime.fromisoformat(r["datetime"]).timestamp()

    def gaps(name):
        d = split_dir.get(name)
        if not d:
            return {}
        ref = sorted(tm[i] for k in ("train", "val") for i in Path(d, f"{k}.txt").read_text().split() if i in tm)
        out = {}
        for i in Path(d, "test.txt").read_text().split():
            if i in tm and ref:
                t = tm[i]
                j = bisect.bisect_left(ref, t)
                out[i] = min(abs(t - ref[k]) for k in (j - 1, j) if 0 <= k < len(ref))
        return out

    groups_gap = {"official": [a.official], "block splits (pooled)": [n for n in a.block]}
    gap_models = [m for m in ("nn1_dinov2_base", "probe_dinov2_base", "probe_dinov2_giant", "probe_llm", "fides")
                  if any(m in v for nm in [a.official] + a.block if nm in S for v in S[nm][0].values())]
    res["gap"] = {}
    curves = {}
    L += ["## 2 Accuracy by time to the nearest training or validation frame (timed test images)", ""]
    for gname, names in groups_gap.items():
        rows = []                                           # (gap, crop, split)
        for nm in names:
            if nm not in S:
                continue
            g = gaps(nm)
            A, lab, img = S[nm]
            rows += [(g[img[c]], c, nm) for c in A if img.get(c) in g]
        if not rows:
            L.append(f"{gname}: no timed test images (split folder or timestamps missing)")
            continue
        med = np.median([r[0] for r in rows])
        L += [f"### {gname}: {len(rows)} timed test vessels, median gap {med:.0f} s", "",
              "| Gap | vessels | " + " | ".join(NAMES[m] for m in gap_models) + " |",
              "| --- | --- | " + " | ".join(["---"] * len(gap_models)) + " |"]
        res["gap"][gname] = {}
        for lo, hi, bn in BINS:
            sel = [(c, nm) for gg, c, nm in rows if lo < gg <= hi or (lo == 0 and gg == 0)]
            if not sel:
                continue
            cells = []
            for m in gap_models:
                v = [S[nm][0][c][m] == S[nm][1][c] for c, nm in sel if m in S[nm][0][c]]
                k_, n_ = sum(v), len(v)
                lo_, hi_ = wilson(k_, n_)
                cells.append(f"{pc(k_ / n_ if n_ else np.nan)} ({pc(lo_)}-{pc(hi_)})")
                res["gap"][gname].setdefault(m, []).append((bn, k_, n_))
                curves.setdefault((gname, m), []).append((bn, k_ / n_ if n_ else np.nan, n_))
            L.append(f"| {bn} | {len(sel)} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["Accuracy (%) with a Wilson 95% interval treating vessels as independent (vessels of one passage are not, "
          "so the intervals are too narrow); bins with few vessels are noisy.", ""]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        xs = {b[2]: k for k, b in enumerate(BINS)}
        col = dict(zip(gap_models, ("#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#000000")))
        for (gname, m), pts in curves.items():
            pts = [p for p in pts if p[2] >= 20]
            if not pts:
                continue
            ax.plot([xs[p[0]] for p in pts], [100 * p[1] for p in pts], marker="o" if "official" in gname else "s",
                    ls="-" if "official" in gname else "--", color=col[m], lw=1.2, ms=4,
                    label=f"{NAMES[m]}, {'official' if 'official' in gname else 'block'}")
        ax.set_xticks(range(len(BINS)))
        ax.set_xticklabels([b[2] for b in BINS], fontsize=8)
        ax.set_xlabel("Time from test image to nearest training or validation frame")
        ax.set_ylabel("Test accuracy (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, frameon=False, ncol=2)
        fig.tight_layout()
        Path(a.out).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(a.out) / "gap_accuracy.png", dpi=200)
        plt.close(fig)
        L += ["Figure: gap_accuracy.png (bins with at least 20 vessels).", ""]
    except Exception as e:
        L += [f"(figure skipped: {e})", ""]

    # ------------------------------------------------------------------ 3 shift
    L += ["## 3 Unseen campaigns and unseen cameras (pooled over held-out groups)", "",
          "| Method | unseen campaigns | unseen cameras | block splits (pooled) |", "| --- | --- | --- | --- |"]
    res["shift"] = {}

    def pooled(names, m):
        k_ = n_ = 0
        for nm in names:
            if nm in S:
                A, lab, _ = S[nm]
                v = [A[c][m] == lab[c] for c in A if m in A[c]]
                k_ += sum(v)
                n_ += len(v)
        return (k_ / n_ if n_ else np.nan), n_

    for m in models:
        c_, l_, b_ = pooled(a.campaign, m), pooled(a.loco, m), pooled(a.block, m)
        if c_[1] == 0 and l_[1] == 0:
            continue
        res["shift"][m] = {"campaign": c_, "loco": l_, "block": b_}
        L.append(f"| {NAMES[m]} | {pc(c_[0])} (n={c_[1]}) | {pc(l_[0])} (n={l_[1]}) | {pc(b_[0])} (n={b_[1]}) |")
    L += ["", "Check: FIDES should give 77.1 (7,870 vessels) and 82.4 (8,872 vessels); the repair 80.8 and 83.6. The "
              "zero-shot n shows how many of the vessels its JSONL covers.", ""]

    # ------------------------------------------------------------------ 4 paired FIDES - giant probe
    L += ["## 4 FIDES minus the DINOv2-giant probe, same vessels", "",
          "| Set | vessels | FIDES | giant probe | difference (points) | 95% CI (block bootstrap) |", "| --- | --- | --- | --- | --- | --- |"]
    res["paired"] = {}
    for lab_, names in (("block splits", a.block), ("unseen campaigns", a.campaign), ("unseen cameras", a.loco)):
        units = []                                          # per split: (diff per crop, block ids)
        for nm in names:
            if nm not in S:
                continue
            A, lab, img = S[nm]
            cs = [c for c in A if "fides" in A[c] and "probe_dinov2_giant" in A[c]]
            if not cs:
                continue
            f_ = np.array([A[c]["fides"] == lab[c] for c in cs], float)
            g_ = np.array([A[c]["probe_dinov2_giant"] == lab[c] for c in cs], float)
            b = np.array([str(blk.get(img.get(c, crop_img.get(c, c)), c)) for c in cs])
            units.append((f_, g_, b))
        if not units:
            continue
        F = np.concatenate([u[0] for u in units])
        Gg = np.concatenate([u[1] for u in units])
        idxs = [{x: np.where(u[2] == x)[0] for x in np.unique(u[2])} for u in units]
        bt = []
        for _ in range(a.boot):
            fs = gs = 0.0
            n_ = 0
            for u, ix in zip(units, idxs):
                keys = list(ix)
                rows = np.concatenate([ix[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
                fs += u[0][rows].sum()
                gs += u[1][rows].sum()
                n_ += len(rows)
            bt.append((fs - gs) / n_)
        ci = (np.percentile(bt, 2.5), np.percentile(bt, 97.5))
        res["paired"][lab_] = {"n": int(len(F)), "fides": F.mean(), "giant": Gg.mean(), "ci": ci}
        L.append(f"| {lab_} | {len(F)} | {pc(F.mean())} | {pc(Gg.mean())} | {100 * (F.mean() - Gg.mean()):+.1f} | "
                 f"{100 * ci[0]:+.1f} to {100 * ci[1]:+.1f} |")
    L.append("")

    # ------------------------------------------------------------------ 5 evidence route alone: correction
    L += ["## 5 Evidence route alone: simulated correction (chosen mode, annotated test vessels)", "",
          "| Split | evidence route alone before -> after | FIDES before -> after |", "| --- | --- | --- |"]
    res["route_correction"] = {}
    for nm in [a.official] + a.block + a.campaign + a.loco:
        d = run_dir.get(nm)
        if not d or not Path(d, "evidence_summary.json").exists():
            continue
        s = json.loads(Path(d, "evidence_summary.json").read_text(encoding="utf-8"))
        mode = next((m for m in s.get("modes", []) if m.get("name") == s.get("chosen")), {})
        b0, b1 = mode.get("tti_cbm_before", np.nan), mode.get("tti_cbm_after", np.nan)
        f0, f1 = s.get("tti", {}).get("routed_before", np.nan), s.get("tti", {}).get("routed_after", np.nan)
        res["route_correction"][nm] = (b0, b1, f0, f1)
        L.append(f"| {nm} | {pc(b0)} -> {pc(b1)} | {pc(f0)} -> {pc(f1)} |")
    for lab_, names in (("block mean", a.block), ("campaigns mean", a.campaign), ("cameras mean", a.loco)):
        v = [res["route_correction"][n] for n in names if n in res["route_correction"]]
        if v:
            m_ = np.nanmean(np.array(v, float), 0)
            L.append(f"| {lab_} (unweighted) | {pc(m_[0])} -> {pc(m_[1])} | {pc(m_[2])} -> {pc(m_[3])} |")
    L += ["", "Which accuracy the paper calls 'evidence route alone' (71.8%): compare the block means of "
              "'Evidence route alone (cue_only_answer)' and 'Evidence route inside FIDES' in section 1."]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "leak_shift.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "leak_shift.json").write_text(json.dumps(res, indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o)),
                                         encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
