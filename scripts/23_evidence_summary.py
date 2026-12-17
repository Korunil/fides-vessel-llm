#!/usr/bin/env python
"""
FIDES - Step 23: FIDES over splits (reads each run's evidence_summary.json; CPU, seconds).
Usage:  python scripts\\23_evidence_summary.py --out D:\\FIDES\\outputs\\seeds\\evidence_summary.md --runs <run folders>
A run folder holds evidence\\evidence_summary.json (Step 22). Mean +- SD over the clean seeds; the official split separately.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROWS = [("Cue bottleneck only (test)", lambda j: j["cbm_only_test"]),
        ("Repair only (test)", lambda j: j["repair_only_test"]),
        ("FIDES operating point (test)", lambda j: j["op"]["test"]),
        ("FIDES operating point (600-sample)", lambda j: j["op"]["s600"]),
        ("Evidence route = answer", lambda j: j["op"]["agree_test"]),
        ("Tier A accuracy (evidence gives the answer)", lambda j: j.get("tier_a_acc", np.nan)),
        ("Tier B accuracy (residual overrules)", lambda j: j.get("tier_b_acc", np.nan)),
        ("Deletion: answer changes", lambda j: j["deletion_flip"]),
        ("Deletion control: answer changes", lambda j: j["deletion_flip_control"]),
        ("Mean ablation: answer changes", lambda j: j.get("ablation", np.nan)),
        ("Mean ablation control: answer changes", lambda j: j.get("ablation_control", np.nan)),
        ("Sufficiency: answer kept", lambda j: j["sufficiency"]),
        ("Citations supported", lambda j: j["citations"]["P"] / max(1, sum(j["citations"].values()))),
        ("Citations hallucinated", lambda j: j["citations"]["A"] / max(1, sum(j["citations"].values()))),
        ("Intervention: before", lambda j: j["tti"].get("routed_before", np.nan)),
        ("Intervention: after", lambda j: j["tti"].get("routed_after", np.nan)),
        ("AURC confidence", lambda j: j["abstention"]["aurc_conf"]),
        ("AURC combined", lambda j: j["abstention"]["aurc_comb"]),
        ("Accuracy at 80% coverage", lambda j: j["abstention"]["acc@0.8"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    runs = {}
    for r in a.runs:
        f = Path(r, "evidence", "evidence_summary.json")
        if f.exists():
            runs[Path(r).name] = json.loads(f.read_text(encoding="utf-8"))
    seeds = [n for n in runs if n.startswith("seed")]
    L = ["# FIDES over splits", "", "| Measure | " + " | ".join(runs) + " | clean seeds mean +- SD |",
         "| --- | " + " | ".join("---" for _ in runs) + " | --- |"]
    for name, f in ROWS:
        vals = {n: f(j) for n, j in runs.items()}
        sv = np.array([vals[n] for n in seeds], float)
        fmt = (lambda v: f"{v:.3f}") if "AURC" in name else (lambda v: "-" if v != v else f"{v:.1%}")
        ms = f"{fmt(np.nanmean(sv))} +- {np.nanstd(sv) * (1 if 'AURC' in name else 100):.{3 if 'AURC' in name else 1}f}" if len(sv) else "-"
        L.append(f"| {name} | " + " | ".join(fmt(vals[n]) for n in runs) + f" | {ms} |")
    L += ["", "Chosen per split: " + "; ".join(f"{n}: mode {j.get('chosen', 'soft')}, cues {j['cue_layer']}, residual {j['residual']}, l2 {j['op_l2r']}"
                                               for n, j in runs.items())]
    curves = [j["curve"] for n, j in runs.items() if n in seeds and "curve" in j]
    if curves:
        L += ["", "## Accuracy vs evidence dial (clean seeds, mean; residual penalty)", "",
              "| residual l2 | Test | 600 | tier A share | tier A acc | tier B acc | intervention after |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for i, c0 in enumerate(curves[0]):
            if not all(len(c) > i and c[i]["l2r"] == c0["l2r"] for c in curves):
                continue
            m = lambda k: np.nanmean([c[i][k] for c in curves])
            L.append(f"| {c0['l2r']} | {m('test'):.1%} | {m('s600'):.1%} | {m('tierA_share'):.1%} | {m('tierA_acc'):.1%} | "
                     f"{m('tierB_acc'):.1%} | {m('tti_after'):.1%} |")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
