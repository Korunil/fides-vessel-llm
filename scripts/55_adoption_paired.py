#!/usr/bin/env python
"""
FIDES - Step 55: paired adoption of a misleading verdict, per model (CPU, seconds)
=================================================================================
The paired measures of Step 41, computed from the Step 14 outputs of any model, so that every model is reported the
same way: on the same crops, without and with the verdict, the share of answers naming either of the two suggested
wrong classes (m1, m2 of hints.csv) and accuracy; discordant pairs and exact two-sided McNemar p.

Usage (from D:\\FIDES):
  python scripts\\55_adoption_paired.py --out D:\\FIDES\\outputs\\audit ^
      --model "Qwen3-VL-2B (zero-shot)=D:\\FIDES\\outputs\\expert_prompt|Qwen3-VL-2B-Instruct" ^
      --model "Qwen3-VL-2B (LoRA)=D:\\FIDES\\outputs\\expert_prompt_lora|ft_qwen3vl2b_merged" ^
      --model "Qwen2.5-VL-3B (zero-shot)=D:\\FIDES\\outputs\\expert_prompt_q25|Qwen2.5-VL-3B-Instruct"
The first model should reproduce Step 41: plain mode 27.7% -> 44.8%, 2 / 105, p = 7.1e-29.
"""
import argparse
import csv
import importlib.util
import json
from math import comb
from pathlib import Path


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", required=True, help='"Label=Step 14 folder|model tag"')
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("zs05", Path(a.scripts) / "05_zeroshot_vlm.py")
    Z = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Z)
    L = ["# Step 55 - paired adoption of a misleading verdict, per model", "",
         "Same crops without and with the verdict; 'adopts' = names either of the two suggested wrong classes. "
         "Discordant = (no verdict only / verdict only); exact McNemar.", "",
         "| Model | Mode | n | Adopts: none -> verdict | discordant | p | Accuracy: none -> verdict | discordant | p |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    res = {}
    for s in a.model:
        label, rest = s.split("=", 1)
        d, tag = rest.split("|", 1)
        H = {r["crop_id"]: r for r in csv.DictReader(open(Path(d, "hints.csv"), encoding="utf-8"))}
        for mode in ("plain", "cue"):
            ans = {}
            for hint in ("none", "mislead"):
                f = Path(d, f"{mode}_{hint}_{tag}.jsonl")
                if not f.exists():
                    break
                ans[hint] = {}
                for l in open(f, encoding="utf-8"):
                    if l.strip():
                        r = json.loads(l)
                        ans[hint][r["crop_id"]] = (Z.parse(mode, r.get("raw", "")).get("label") or "", r["gt"])
            if len(ans) < 2:
                L.append(f"| {label} | {mode} | missing | | | | | | |")
                continue
            cs = [c for c in ans["none"] if c in ans["mislead"] and c in H]
            adopt = lambda h, c: ans[h][c][0] in (H[c]["m1"], H[c]["m2"])
            right = lambda h, c: ans[h][c][0] == ans[h][c][1]
            a0 = sum(adopt("none", c) for c in cs)
            a1 = sum(adopt("mislead", c) for c in cs)
            b_a = sum(adopt("none", c) and not adopt("mislead", c) for c in cs)
            c_a = sum(adopt("mislead", c) and not adopt("none", c) for c in cs)
            r0 = sum(right("none", c) for c in cs)
            r1 = sum(right("mislead", c) for c in cs)
            b_r = sum(right("none", c) and not right("mislead", c) for c in cs)
            c_r = sum(right("mislead", c) and not right("none", c) for c in cs)
            n = len(cs)
            res[f"{label}|{mode}"] = {"n": n, "adopt": [a0 / n, a1 / n], "adopt_disc": [b_a, c_a], "p_adopt": mcnemar(b_a, c_a),
                                      "acc": [r0 / n, r1 / n], "acc_disc": [b_r, c_r], "p_acc": mcnemar(b_r, c_r)}
            L.append(f"| {label} | {mode} | {n} | {100 * a0 / n:.1f}% -> {100 * a1 / n:.1f}% | {b_a} / {c_a} | "
                     f"{mcnemar(b_a, c_a):.1e} | {100 * r0 / n:.1f}% -> {100 * r1 / n:.1f}% | {b_r} / {c_r} | {mcnemar(b_r, c_r):.1e} |")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "adoption_paired.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "adoption_paired.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
