#!/usr/bin/env python
"""
FIDES - Step 15: collect results over split seeds (and the official split) into one table (CPU)
================================================================================================
Each run folder holds the JSON summaries written by Steps 10 (cbm/), 13 (one_model/) and 11 (layers/).
Clean-split seeds are averaged (mean +- SD); any run named 'official' is listed separately.

Usage (from D:\\FIDES):
  python scripts\\15_split_summary.py --out D:\\FIDES\\outputs\\split_summary.md ^
      --runs D:\\FIDES\\outputs\\seeds\\seed0 D:\\FIDES\\outputs\\seeds\\seed1 ... D:\\FIDES\\outputs\\official
"""
import argparse
import json
from pathlib import Path

import numpy as np


def short(name):
    for pre, s in (("product", "DINOv2 x CBM (weighted mix)"), ("CBM+probe", "DINOv2 x CBM (stacked)"),
                   ("CBM (cues", "CBM, cues only"), ("probe", "DINOv2 probe"), ("hidden probe", "hidden-state probe"),
                   ("ONE MODEL", "ONE MODEL: hidden x CBM"), ("two models", None), ("DINOv2 probe", None),
                   ("CBM, cues", None), ("hidden x DINOv2", "hidden x DINOv2"),
                   ("hidden x CBM x", "hidden x CBM x DINOv2")):
        if name.startswith(pre):
            return s
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    table, cites, layers, feats = {}, {}, {}, {}
    for r in a.runs:
        run = Path(r).name
        for sub, fn in (("cbm", "cbm_summary.json"), ("one_model", "one_model_summary.json")):
            f = Path(r, sub, fn)
            if not f.exists():
                print(f"missing {f}")
                continue
            j = json.loads(f.read_text(encoding="utf-8"))
            for n, v in j["systems"].items():
                s = short(n)
                if s:
                    table.setdefault(s, {})[run] = v
            if "citations" in j:
                cites.setdefault(sub, {})[run] = j["citations"]
            if "hidden_feature" in j:
                feats[run] = j["hidden_feature"]
        f = Path(r, "layers", "layer_probe_summary.json")
        if f.exists():
            layers[run] = json.loads(f.read_text(encoding="utf-8"))
    readout = {}
    for r in a.runs:
        f = Path(r, "readout", "readout_summary.json")
        if f.exists():
            readout[Path(r).name] = json.loads(f.read_text(encoding="utf-8"))["steps"]
    runs = [Path(r).name for r in a.runs]
    clean = [r for r in runs if r != "official"]

    def ms(vals):
        vals = [v for v in vals if v is not None]
        return f"{np.mean(vals):.1%} ± {np.std(vals, ddof=1) if len(vals) > 1 else 0:.1%}" if vals else "-"

    L = ["# Results over splits", "", f"Clean-split runs: {', '.join(clean)}" +
         ("; official split listed separately." if "official" in runs else "."), "",
         "## Test accuracy", "", "| System | mean ± SD (clean) | " + " | ".join(runs) + " |", "|" + " --- |" * (len(runs) + 2)]
    for s, d in table.items():
        L.append(f"| {s} | {ms([d[r]['acc'] for r in clean if r in d])} | " +
                 " | ".join(f"{d[r]['acc']:.1%}" if r in d else "-" for r in runs) + " |")
    L += ["", "## Macro-F1", "", "| System | mean ± SD (clean) | " + " | ".join(runs) + " |", "|" + " --- |" * (len(runs) + 2)]
    for s, d in table.items():
        vals = [d[r]["f1"] for r in clean if r in d]
        L.append(f"| {s} | {np.mean(vals):.3f} ± {np.std(vals, ddof=1) if len(vals) > 1 else 0:.3f} | " +
                 " | ".join(f"{d[r]['f1']:.3f}" if r in d else "-" for r in runs) + " |")
    if feats:
        L += ["", "Hidden feature chosen on validation per run: " + ", ".join(f"{r} {k}" for r, k in feats.items()) + "."]
    for sub, d in cites.items():
        L += ["", f"## Explanations ({sub}): cited cues on the annotated crops that fall in each test split", "",
              "| Run | annotated test crops | per crop | supported | hallucinated |", "| --- | --- | --- | --- | --- |"]
        for r in runs:
            if r in d:
                c = d[r]
                L.append(f"| {r} | {c['n_crops']} | {c['per_crop']:.2f} | {c['supported']:.0%} | {c['hallucinated']:.0%} |")
    if layers:
        keys = sorted({k for j in layers.values() for k in j["layers"]},
                      key=lambda s: (s.split("_")[0], int(s.split("L")[1])))
        L += ["", "## Layer probe (test accuracy)", "", "| Feature | " + " | ".join(layers) + " |", "|" + " --- |" * (len(layers) + 1)]
        L.append("| DINOv2 probe | " + " | ".join(f"{j['dinov2']:.1%}" for j in layers.values()) + " |")
        L.append("| VLM generated answer (600) | " + " | ".join(
            f"{j['vlm_generated_600']:.1%}" if j.get("vlm_generated_600") is not None else "-" for j in layers.values()) + " |")
        for k in keys:
            L.append(f"| {k} | " + " | ".join(f"{j['layers'][k]:.1%}" if k in j["layers"] else "-" for j in layers.values()) + " |")
    if readout:
        names = [st["step"] for st in next(iter(readout.values()))]
        L += ["", "## Knows vs says: readout gap (full test split)", "", "| Step | mean ± SD | " + " | ".join(readout) + " |",
              "|" + " --- |" * (len(readout) + 2)]
        for i, nm in enumerate(names):
            vals = [st[i]["test"] for st in readout.values() if i < len(st)]
            L.append(f"| {nm} | {np.mean(vals):.1%} ± {np.std(vals, ddof=1) if len(vals) > 1 else 0:.1%} | " +
                     " | ".join(f"{st[i]['test']:.1%}" if i < len(st) else "-" for st in readout.values()) + " |")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
