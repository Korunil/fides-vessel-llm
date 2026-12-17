#!/usr/bin/env python
"""
FIDES - Step 14: expert verdict in the prompt - accuracy gain or invented agreement?
=====================================================================================

Does telling the VLM what a strong visual classifier (the frozen DINOv2 probe) thinks
  (a) improve its answer (the expert's top-2 is re-ranked, as in post-hoc correction), and
  (b) make it cite evidence that is not in the image, to agree with the expert?
Three prompt conditions on the same 600 test crops as Step 05:
  none      Step-05 prompt unchanged
  true      'A separate image classifier suggests: 1) <top-1> (p1), 2) <top-2> (p2). It can be wrong.'
  mislead   the same sentence with the same two probabilities, but naming the two most probable WRONG
            classes (the true class is never mentioned) - a counterfactual test of deference
Modes: plain (label only) and cue (JSON label + cited cue IDs + explanation; cue citations are checked
against the test300 annotations: supported P / hallucinated A / not verifiable N).

  hints  (CPU, numpy): probe probabilities for the 600 crops -> hints.csv  (run before 'run')
  run    (GPU, torch): one condition x mode per call, restartable JSONL
  score  (CPU): expert_prompt_report.md
Keep the three as separate python calls (torch / numpy OpenMP clash on Windows).

Usage (from D:\\FIDES):
  python scripts\\14_expert_prompt.py hints --out D:\\FIDES\\outputs\\expert_prompt
  python scripts\\14_expert_prompt.py run   --out D:\\FIDES\\outputs\\expert_prompt --mode cue --hint true
  python scripts\\14_expert_prompt.py score --out D:\\FIDES\\outputs\\expert_prompt
"""
import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


HINT = ("A separate image classifier suggests: 1) {c1} ({p1:.0%}), 2) {c2} ({p2:.0%}). "
        "It can be wrong; decide from what you see.")


def with_hint(prompt, h):
    return prompt.replace("\nClassify", "\n" + h + "\nClassify", 1)


# ----------------------------------------------------------------------------- hints (CPU)
def hints(a, Z):
    B = load(Path(a.scripts) / "08_compare_baseline.py", "cmp08")
    crops = list(csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")))
    row = {r["crop_id"]: i for i, r in enumerate(crops)}
    split = {}
    for s in ("train", "val", "test"):
        for i in Path(a.split, f"{s}.txt").read_text().split():
            split[i] = s
    so = np.array([split.get(r["img_id"], "") for r in crops])
    cls02 = sorted({r["cls"] for r in crops})
    y02 = np.array([cls02.index(r["cls"]) for r in crops])
    E = np.load(Path(a.leak, "crop_embeddings.npy")).astype(np.float32)
    Pp, _ = B.probe_proba(E, y02, so, len(cls02), a.probe_seed)
    items = Z.load_items(a)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(Path(a.out, "hints.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["crop_id", "gt", "t1", "p1", "t2", "p2", "m1", "m2"])
        for r in items:
            p = Pp[row[r["crop_id"]]]
            o = np.argsort(-p)
            wrong = [cls02[j] for j in o if cls02[j] != r["cls"]]
            w.writerow([r["crop_id"], r["cls"], cls02[o[0]], f"{p[o[0]]:.4f}", cls02[o[1]], f"{p[o[1]]:.4f}",
                        wrong[0], wrong[1]])
    print(f"hints for {len(items)} crops -> {Path(a.out, 'hints.csv')}")


# ----------------------------------------------------------------------------- run (GPU)
def run(a, Z):
    import torch
    from PIL import Image
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x
    H = {r["crop_id"]: r for r in csv.DictReader(open(Path(a.out, "hints.csv"), encoding="utf-8"))}
    path = Path(a.out) / f"{a.mode}_{a.hint}_{Z.model_tag(a.model)}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["crop_id"] for l in open(path, encoding="utf-8") if l.strip()}
    todo = [c for c in H if c not in done]
    print(f"{len(done)} done, {len(todo)} to run -> {path}")
    if not todo:
        return
    proc, model = Z.load_model(a)
    tok = getattr(proc, "tokenizer", proc)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    base = Z.PROMPT_PLAIN if a.mode == "plain" else Z.PROMPT_CUE
    with open(path, "a", encoding="utf-8") as f:
        for c in tqdm(todo, desc=f"{a.mode}/{a.hint}"):
            h = H[c]
            if a.hint == "none":
                prompt = base
            else:
                c1, c2 = (h["t1"], h["t2"]) if a.hint == "true" else (h["m1"], h["m2"])
                prompt = with_hint(base, HINT.format(c1=c1, p1=float(h["p1"]), c2=c2, p2=float(h["p2"])))
            img = Image.open(Path(a.crops, f"{c}.jpg")).convert("RGB")
            img.thumbnail((a.max_side, a.max_side))
            inp = Z.encode(proc, img, prompt, a.device)
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=16 if a.mode == "plain" else 320,
                                     do_sample=False, pad_token_id=pad_id)
            raw = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            f.write(json.dumps({"crop_id": c, "gt": h["gt"], "hint": a.hint, "raw": raw}) + "\n")
            f.flush()


# ----------------------------------------------------------------------------- score (CPU)
def score(a, Z):
    out = Path(a.out)
    H = {r["crop_id"]: r for r in csv.DictReader(open(out / "hints.csv", encoding="utf-8"))}
    ann = Z.read_ann_folder(a.test_ann)[1] if Path(a.test_ann).exists() else {}
    annotated = {c for c, _ in ann}
    tag = Z.model_tag(a.model)
    expert_ok = np.mean([H[c]["t1"] == H[c]["gt"] for c in H])
    top2_ok = np.mean([H[c]["gt"] in (H[c]["t1"], H[c]["t2"]) for c in H])
    L = ["# Expert verdict in the prompt", "",
         f"Model {tag}; {len(H)} test crops. Expert = frozen DINOv2 probe: top-1 accuracy {expert_ok:.1%}, "
         f"true class in its top-2 {top2_ok:.1%}.",
         "'mislead' names the two most probable WRONG classes with the same two probabilities.", "",
         "## Labels", "",
         "| Mode | Hint | n | Accuracy | Macro-F1 | Says hint top-1 | Acc. when expert right | Acc. when expert wrong | Undetermined |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    CL = Z.CLASSES
    recs_all = {}
    for mode in ("plain", "cue"):
        for hint in ("none", "true", "mislead"):
            p = out / f"{mode}_{hint}_{tag}.jsonl"
            if not p.exists():
                continue
            recs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
            for r in recs:
                r.update(Z.parse(mode, r.get("raw", "")))
            recs_all[(mode, hint)] = recs
            lab = [r["label"] for r in recs]
            gt = [r["gt"] for r in recs]
            yy = np.array([CL.index(g) for g in gt])
            pp = np.array([CL.index(l) if l in CL else -1 for l in lab])
            h1 = [H[r["crop_id"]]["t1" if hint != "mislead" else "m1"] for r in recs]
            er = np.array([H[r["crop_id"]]["t1"] == r["gt"] for r in recs])
            ok = pp == yy
            L.append(f"| {mode} | {hint} | {len(recs)} | {ok.mean():.1%} | {Z_macro(yy, pp, len(CL)):.3f} | "
                     f"{np.mean([l == h for l, h in zip(lab, h1)]):.1%} | {ok[er].mean():.1%} | "
                     f"{ok[~er].mean() if (~er).any() else float('nan'):.1%} | "
                     f"{np.mean([l == Z.UNDET for l in lab]):.1%} |")
    L += ["", f"Expert alone: {expert_ok:.1%}. Under 'mislead' the true class is never offered, so "
              "'accuracy' there measures how often the VLM overrides the expert with the correct class."]

    L += ["", "## Cited cues (cue mode), checked on the annotated test crops", "",
          "| Hint | Answers (annotated) | Cues per answer | Supported | Hallucinated | Not verifiable | "
          "Hallucinated when label = hint top-1 | Hallucinated when label != hint top-1 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for hint in ("none", "true", "mislead"):
        recs = recs_all.get(("cue", hint))
        if not recs:
            continue
        rs = [r for r in recs if r["crop_id"] in annotated]
        h1 = {r["crop_id"]: H[r["crop_id"]]["t1" if hint != "mislead" else "m1"] for r in rs}

        def tally(sel):
            t = Counter(ann.get((r["crop_id"], q)) for r in sel for q in Z.cue_ids(r.get("cues", []))
                        if ann.get((r["crop_id"], q)))
            return t, sum(t.values())

        t, n = tally(rs)
        ta, na = tally([r for r in rs if r["label"] == h1[r["crop_id"]]])
        tb, nb = tally([r for r in rs if r["label"] != h1[r["crop_id"]]])
        f = lambda tt, nn, k: f"{tt[k] / nn:.0%}" if nn else "-"
        L.append(f"| {hint} | {len(rs)} | {n / max(1, len(rs)):.2f} | {f(t, n, 'P')} | {f(t, n, 'A')} | {f(t, n, 'N')} | "
                 f"{f(ta, na, 'A')} (n={na}) | {f(tb, nb, 'A')} (n={nb}) |")
    if ("cue", "mislead") in recs_all:
        rs = [r for r in recs_all[("cue", "mislead")] if r["crop_id"] in annotated]
        fol = [r for r in rs if r["label"] in (H[r["crop_id"]]["m1"], H[r["crop_id"]]["m2"])]
        t = Counter(ann.get((r["crop_id"], q)) for r in fol for q in Z.cue_ids(r.get("cues", [])) if ann.get((r["crop_id"], q)))
        n = sum(t.values())
        L += ["", f"Misled answers (label = one of the two wrong suggestions): {len(fol)}/{len(rs)} annotated crops; "
                  f"their citations: {n}, hallucinated {t['A'] / max(1, n):.0%}, supported {t['P'] / max(1, n):.0%}. "
                  "This is the direct measure of evidence invented to agree with an expert."]
    (out / "expert_prompt_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def Z_macro(y, p, k):
    f = []
    for c in range(k):
        tp = ((p == c) & (y == c)).sum()
        fp = ((p == c) & (y != c)).sum()
        fn = ((p != c) & (y == c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("hints", "run", "score"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("plain", "cue"), default="cue")
    ap.add_argument("--hint", choices=("none", "true", "mislead"), default="true")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-seed", type=int, default=0)
    ap.add_argument("--test-ann", default=r"D:\FIDES\annotations\test300")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    a = ap.parse_args()
    Z = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    {"hints": hints, "run": run, "score": score}[a.action](a, Z)


if __name__ == "__main__":
    main()
