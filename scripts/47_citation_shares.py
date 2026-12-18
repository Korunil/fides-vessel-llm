#!/usr/bin/env python
"""
FIDES - Step 47: shares of cited features annotated present / absent / not visible, on the same annotated test crops
(CPU, seconds)
=====================================================================================================================
For free-text answers (one or more JSONL files of Step 05 / Step 14) and FIDES (Step 22 evidence_per_crop.csv of the
same split), on the crops that every source answered: citations of annotated cues, the share annotated present (P),
absent (A) and not visible (N), and the absent share among decidable citations only, A / (P + A). Counting follows
Step 36 (only the sixteen cues; a cue not annotated on that crop is not counted).

Usage (from D:\\FIDES):
  python scripts\\47_citation_shares.py --out D:\\FIDES\\outputs\\citation_shares ^
      --zs "Zero-shot free text=D:\\FIDES\\outputs\\expert_prompt\\cue_none_Qwen3-VL-2B-Instruct.jsonl" ^
      --zs "LoRA free text=D:\\FIDES\\outputs\\zeroshot\\cue_ft_qwen3vl2b_merged.jsonl" ^
      --per-crop D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3\\evidence_per_crop.csv --ann D:\\FIDES\\annotations\\test300
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zs", action="append", required=True, help='"Label=path to free-text JSONL"')
    ap.add_argument("--per-crop", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("zs05", Path(a.scripts) / "05_zeroshot_vlm.py")
    Z = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Z)
    items, ann = Z.read_ann_folder(a.ann)
    cues16 = list(Z.VERIFY_Q)
    annotated = {it["crop_id"] for it in items if any(ann.get((it["crop_id"], c)) in ("P", "A") for c in cues16)}
    src = {}
    for s in a.zs:
        label, path = s.split("=", 1)
        d = {}
        for l in open(path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                r.update(Z.parse("cue", r.get("raw", "")))
                d[r["crop_id"]] = [c for c in Z.cue_ids(r.get("cues", [])) if c in cues16]
        src[label] = d
    src["FIDES"] = {r["crop_id"]: (r["cited"].split() if r["cited"] else [])
                    for r in csv.DictReader(open(a.per_crop, encoding="utf-8")) if r["split"] == "test"}
    common = sorted(c for c in annotated if all(c in d for d in src.values()))
    L = ["# Step 47 - cited features by annotation status, on the same annotated test crops", "",
         f"Annotated test crops: {len(annotated)}; answered by every source: {len(common)}.", "",
         "| Source | citations | present (P) | absent (A) | not visible (N) | absent among decidable, A / (P + A) |",
         "| --- | --- | --- | --- | --- | --- |"]
    res = {"common_crops": len(common)}
    for label, d in src.items():
        v = [ann.get((c, q)) for c in common for q in d[c]]
        v = [x for x in v if x in ("P", "A", "N")]
        n, nP, nA, nN = len(v), v.count("P"), v.count("A"), v.count("N")
        res[label] = {"citations": n, "P": nP, "A": nA, "N": nN}
        L.append(f"| {label} | {n} | {100 * nP / n:.1f}% | {100 * nA / n:.1f}% | {100 * nN / n:.1f}% | "
                 f"{100 * nA / (nP + nA):.1f}% |")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "citation_shares.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "citation_shares.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
