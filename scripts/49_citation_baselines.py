#!/usr/bin/env python
"""
FIDES - Step 49: are the cited cues specific to the image? Image-blind citers on the same annotated test crops
(CPU, seconds)
===============================================================================================================
A low share of absent citations shows that a citer is checkable only if it does better than a citer that never looks
at the image. On the annotated test crops answered by every source (the crops of Step 47), this step scores:

  free text        each --zs JSONL (Step 05 / Step 14 cue answers)
  structured       each --per-crop evidence_per_crop.csv (FIDES, and the contrastive-cue scorer if given)
  class prior      image-blind: for the class FIDES answered, the k cues most often annotated present for that
                   class on non-test annotated crops (k = the number of cues FIDES cited on that crop; only cues FIDES
                   can cite); a second version uses the true class (an oracle that knows the answer)
  random           image-blind: k random citable cues (k as above), --draws draws

For every source: citations counted as in Step 47 (sixteen cues; a cue not annotated on that crop is not counted),
the share annotated absent (A) among all citations and among decidable citations (A / (P + A)), and the share of
explanations (crops with at least one counted citation) that cite at least one absent cue. FIDES minus class prior:
block-bootstrap 95% interval (capture blocks of groups.csv). Where FIDES and the class prior cite different cues,
the absent share of the cues only FIDES cites and of the cues only the prior cites.

Usage (from D:\\FIDES):
  python scripts\\49_citation_baselines.py --out D:\\FIDES\\outputs\\audit ^
      --zs "Zero-shot free text=D:\\FIDES\\outputs\\expert_prompt\\cue_none_Qwen3-VL-2B-Instruct.jsonl" ^
      --zs "LoRA free text=D:\\FIDES\\outputs\\zeroshot\\cue_ft_qwen3vl2b_merged.jsonl" ^
      --per-crop "FIDES=D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3\\evidence_per_crop.csv" ^
      --per-crop "Contrastive cues=D:\\FIDES\\outputs\\seeds\\seed0\\siglip_cbm\\evidence_per_crop.csv" ^
      --summary D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3\\evidence_summary.json ^
      --ann D:\\FIDES\\annotations\\pilot ... D:\\FIDES\\annotations\\fish60 --test-ann D:\\FIDES\\annotations\\test300 ^
      --split D:\\FIDES\\data\\splits_F_t60\\clean\\seed0 --groups D:\\FIDES\\data\\splits_F_t60\\groups.csv
The first --per-crop source is the one the image-blind citers are matched to (FIDES).
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zs", action="append", default=[], help='"Label=path to free-text JSONL"')
    ap.add_argument("--per-crop", action="append", required=True, help='"Label=path to evidence_per_crop.csv"')
    ap.add_argument("--summary", help="evidence_summary.json of the first --per-crop run (for the citable cues)")
    ap.add_argument("--ann", nargs="+", required=True, help="all hand-annotation folders")
    ap.add_argument("--test-ann", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("zs05", Path(a.scripts) / "05_zeroshot_vlm.py")
    Z = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Z)
    cues16 = list(Z.VERIFY_Q)
    rng = np.random.default_rng(a.seed)

    # ---------------------------------------------------------------- test annotations and common crops (as Step 47)
    items, ann = Z.read_ann_folder(a.test_ann)
    img_of = {it["crop_id"]: it["img_id"] for it in items}
    annotated = {it["crop_id"] for it in items if any(ann.get((it["crop_id"], c)) in ("P", "A") for c in cues16)}
    src, order, label_first = {}, [], {}
    for s in a.zs:
        label, path = s.split("=", 1)
        d = {}
        lf = []
        for l in open(path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                raw = r.get("raw", "") or ""
                i_l, i_c = raw.find('"label"'), raw.find('"cues"')
                if i_l >= 0 and i_c >= 0:
                    lf.append(i_l < i_c)
                r.update(Z.parse("cue", r.get("raw", "")))
                d[r["crop_id"]] = [c for c in Z.cue_ids(r.get("cues", [])) if c in cues16]
        src[label] = d
        order.append(label)
        label_first[label] = (sum(lf), len(lf))
    answer = {}
    structured = []
    for s in a.per_crop:
        label, path = s.split("=", 1)
        rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["split"] == "test"]
        src[label] = {r["crop_id"]: (r["cited"].split() if r["cited"] else []) for r in rows}
        answer[label] = {r["crop_id"]: (r["answer"], r["label"]) for r in rows}
        structured.append(label)
        order.append(label)
    ref = structured[0]
    # common crops: answered by the free-text sources and the reference run (the set of Step 47); other structured
    # runs must cover them too
    common = sorted(c for c in annotated if all(c in src[l] for l in order))
    if not common:
        raise SystemExit("no annotated test crop is answered by every source")

    # ---------------------------------------------------------------- class prior from non-test annotations
    test_imgs = set(Path(a.split, "test.txt").read_text().split())
    test_folder = Path(a.test_ann).resolve()
    prev = {}                                                          # (class, cue) -> [n present, n annotated]
    n_prior_crops = 0
    for d in a.ann:
        if Path(d).resolve() == test_folder:
            continue
        its, an = Z.read_ann_folder(d)
        for it in its:
            if it["img_id"] in test_imgs:
                continue
            got = False
            for q in cues16:
                v = an.get((it["crop_id"], q))
                if v in ("P", "A", "N"):
                    t = prev.setdefault((it["cls"], q), [0, 0])
                    t[0] += v == "P"
                    t[1] += 1
                    got = True
            n_prior_crops += got
    citable = None
    if a.summary and Path(a.summary).exists():
        citable = [str(c) for c in json.loads(Path(a.summary).read_text(encoding="utf-8")).get("citable", [])]
    if not citable:
        citable = sorted({q for v in src[ref].values() for q in v})
        print("citable cues taken from the cues the reference run cites")
    citable = [q for q in cues16 if q in citable]

    def ranked(cls):
        return sorted(citable, key=lambda q: (-(prev.get((cls, q), [0, 1])[0] / max(1, prev.get((cls, q), [0, 1])[1])),
                                             cues16.index(q)))
    k_of = {c: len(src[ref][c]) for c in common}
    prior_ans = {c: ranked(answer[ref][c][0])[:k_of[c]] for c in common}
    prior_true = {c: ranked(answer[ref][c][1])[:k_of[c]] for c in common}
    src["Class prior (FIDES answer, image-blind)"] = prior_ans
    src["Class prior (true class, image-blind)"] = prior_true
    order += ["Class prior (FIDES answer, image-blind)", "Class prior (true class, image-blind)"]

    # ---------------------------------------------------------------- scoring
    def tally(d, crops):
        """per crop: (n counted, n P, n A)"""
        out = []
        for c in crops:
            v = [ann.get((c, q)) for q in d.get(c, [])]
            v = [x for x in v if x in ("P", "A", "N")]
            out.append((len(v), v.count("P"), v.count("A")))
        return np.array(out, float).reshape(-1, 3)

    def shares(T):
        n, p, a_ = T[:, 0].sum(), T[:, 1].sum(), T[:, 2].sum()
        expl = T[:, 0] > 0
        return {"citations": int(n), "A_all": a_ / n if n else np.nan, "A_decidable": a_ / (p + a_) if p + a_ else np.nan,
                "explanations": int(expl.sum()), "expl_with_A": float((T[expl, 2] > 0).mean()) if expl.any() else np.nan}

    res = {"common_crops": len(common), "prior_crops": n_prior_crops, "citable": citable, "sources": {},
           "label_before_cues": label_first}
    T_all = {}
    for label in order:
        T_all[label] = tally(src[label], common)
        res["sources"][label] = shares(T_all[label])
    # random citer
    rnd = []
    for _ in range(a.draws):
        d = {c: list(rng.choice(citable, size=min(k_of[c], len(citable)), replace=False)) for c in common}
        rnd.append(shares(tally(d, common)))
    res["sources"]["Random citable cues (image-blind)"] = {
        k: (float(np.nanmean([r[k] for r in rnd])) if k not in ("citations", "explanations") else int(np.mean([r[k] for r in rnd])))
        for k in rnd[0]}
    res["random_A_all_95"] = [float(np.nanpercentile([r["A_all"] for r in rnd], q)) for q in (2.5, 97.5)]
    order.append("Random citable cues (image-blind)")

    # block bootstrap: reference minus class prior (FIDES answer)
    blk = {r["img_id"]: r.get("sequence", r["img_id"]) for r in csv.DictReader(open(a.groups, encoding="utf-8"))}
    b_of = np.array([str(blk.get(img_of.get(c, c), img_of.get(c, c))) for c in common])
    ub = np.unique(b_of)
    idx = {b: np.where(b_of == b)[0] for b in ub}
    Tf, Tp = T_all[ref], T_all["Class prior (FIDES answer, image-blind)"]
    diffs = {"A_all": [], "A_decidable": [], "expl_with_A": []}
    for _ in range(a.boot):
        rows = np.concatenate([idx[b] for b in rng.choice(ub, size=len(ub), replace=True)])
        sf, sp = shares(Tf[rows]), shares(Tp[rows])
        for k in diffs:
            diffs[k].append(sf[k] - sp[k])
    res["ref_minus_prior"] = {k: {"diff": res["sources"][ref][k] - res["sources"]["Class prior (FIDES answer, image-blind)"][k],
                                  "ci95": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]}
                              for k, v in diffs.items()}
    # where the reference and the prior disagree
    only_f, only_p = [], []
    for c in common:
        f_, p_ = set(src[ref][c]), set(prior_ans[c])
        only_f += [ann.get((c, q)) for q in f_ - p_]
        only_p += [ann.get((c, q)) for q in p_ - f_]
    cnt = lambda v: (sum(x in ("P", "A", "N") for x in v), v.count("A"), v.count("P"))
    res["disagreement"] = {"only_ref": cnt(only_f), "only_prior": cnt(only_p)}

    # ---------------------------------------------------------------- report
    pc = lambda x: "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"
    L = ["# Step 49 - are the cited cues specific to the image? Image-blind citers on the same crops", "",
         f"Annotated test crops answered by every source: {len(common)} (the crops of Step 47). Class prior from "
         f"{n_prior_crops} annotated non-test crops; citable cues ({len(citable)}): {' '.join(citable)}. "
         f"Image-blind citers cite as many cues as {ref} on each crop.", "",
         "| Source | citations | absent, all citations | absent, decidable only | explanations | explanations citing an absent cue |",
         "| --- | --- | --- | --- | --- | --- |"]
    for label in order:
        s = res["sources"][label]
        L.append(f"| {label} | {s['citations']} | {pc(s['A_all'])} | {pc(s['A_decidable'])} | {s['explanations']} | "
                 f"{pc(s['expl_with_A'])} |")
    L += ["", f"Random citer, absent share over all citations, 95% range of {a.draws} draws: "
              f"{pc(res['random_A_all_95'][0])} to {pc(res['random_A_all_95'][1])}.", "",
          f"{ref} minus class prior (FIDES answer), block bootstrap ({a.boot} draws, {len(ub)} blocks):", ""]
    for k, lab in (("A_all", "absent, all citations"), ("A_decidable", "absent, decidable only"),
                   ("expl_with_A", "explanations citing an absent cue")):
        r_ = res["ref_minus_prior"][k]
        L.append(f"- {lab}: {100 * r_['diff']:+.1f} points (95% CI {100 * r_['ci95'][0]:+.1f} to {100 * r_['ci95'][1]:+.1f})")
    of, op = res["disagreement"]["only_ref"], res["disagreement"]["only_prior"]
    L += ["", f"Where they differ: cues only {ref} cites: {of[0]} counted, absent {pc(of[1] / of[0] if of[0] else np.nan)}, "
              f"present {pc(of[2] / of[0] if of[0] else np.nan)}; cues only the class prior cites: {op[0]} counted, absent "
              f"{pc(op[1] / op[0] if op[0] else np.nan)}, present {pc(op[2] / op[0] if op[0] else np.nan)}.", "",
          "Free-text answers that write the label before the cited cues (so the cues are generated after the answer): "
          + "; ".join(f"{k} {v[0]} of {v[1]}" for k, v in label_first.items()) + ".", "",
          "Reading: if the class prior reaches about the same absent share, a low absent share shows that the cited cues "
          "are typical of the class, not that they were read from this image; the image-specific part is the difference "
          "and the 'where they differ' line."]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "citation_baselines.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "citation_baselines.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
