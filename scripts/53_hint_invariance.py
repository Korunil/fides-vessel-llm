#!/usr/bin/env python
"""
FIDES - Step 53: can a type suggested in the prompt reach FIDES's inputs? (extract: GPU, minutes; score: CPU)
============================================================================================================
FIDES reads its sixteen cues from the mean of the image tokens at one layer of the language model (cue_heads.npz,
'layer'); its residual also reads the state of the final prompt token. In the chat format of Step 05 the image comes
before the prompt text, and the language model attends only to earlier tokens, so text placed after the image
cannot change the image-token states; the final-token state can change. This step measures both, with the
suggestion sentences of Step 14 ('true': the probe's top two classes; 'mislead': the two most probable wrong
classes) on the 600 test crops of Step 14.

  extract  (GPU)  one forward pass per crop and prompt (none / true / mislead); keeps the image-token mean and the
                  final-token state at layers --keep; writes chunks to --out (restartable)
  score    (CPU)  relative change of each state against the plain prompt; the change of the cue logits of the cue
                  heads (cue_heads.npz of Step 22, inputs standardised with the training crops of the split as in
                  Step 22); the linear probe on the final-token state (Step 11 recipe, fitted on the split's training
                  crops): accuracy per prompt and share of answers that move to a suggested wrong class.
Keep the two as separate python calls (torch / numpy OpenMP clash on Windows).

Usage (from D:\\FIDES):
  python scripts\\53_hint_invariance.py extract --out D:\\FIDES\\outputs\\audit\\hint ^
      --hints D:\\FIDES\\outputs\\expert_prompt\\hints.csv
  python scripts\\53_hint_invariance.py score --out D:\\FIDES\\outputs\\audit\\hint ^
      --hints D:\\FIDES\\outputs\\expert_prompt\\hints.csv --layers D:\\FIDES\\outputs\\layers_qwen3vl2b ^
      --cue-heads D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3\\cue_heads.npz ^
      --split D:\\FIDES\\data\\splits_F_t60\\clean\\seed0
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

CONDS = ("none", "true", "mislead")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def extract(a):
    import torch
    from PIL import Image
    Z = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    H14 = load(Path(a.scripts) / "14_expert_prompt.py", "ep14")
    H = list(csv.DictReader(open(a.hints, encoding="utf-8")))[: a.n]
    keep = [int(x) for x in a.keep.split(",")]
    out = Path(a.out) / "chunks"
    out.mkdir(parents=True, exist_ok=True)
    chunks = [H[i:i + a.chunk] for i in range(0, len(H), a.chunk)]
    todo = [k for k in range(len(chunks)) if not (out / f"chunk_{k:04d}.npz").exists()]
    print(f"{len(H)} crops in {len(chunks)} chunks; {len(todo)} to run")
    if not todo:
        return
    proc, model = Z.load_model(a)
    cfg = model.config
    img_id = getattr(cfg, "image_token_id", None) or getattr(cfg, "image_token_index", None)
    if img_id is None:
        img_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    for k in todo:
        feats, ids, info = {}, [], []
        for h in chunks[k]:
            img = Image.open(Path(a.crops, f"{h['crop_id']}.jpg")).convert("RGB")
            img.thumbnail((a.max_side, a.max_side))
            pos0 = None
            for cond in CONDS:
                if cond == "none":
                    prompt = Z.PROMPT_PLAIN
                else:
                    c1, c2 = (h["t1"], h["t2"]) if cond == "true" else (h["m1"], h["m2"])
                    prompt = H14.with_hint(Z.PROMPT_PLAIN, H14.HINT.format(c1=c1, p1=float(h["p1"]), c2=c2, p2=float(h["p2"])))
                inp = Z.encode(proc, img, prompt, a.device)
                mask = inp["input_ids"][0] == img_id
                pos = torch.nonzero(mask).flatten()
                if pos0 is None:
                    pos0 = pos.cpu().numpy()
                elif not np.array_equal(pos0, pos.cpu().numpy()):
                    raise SystemExit(f"{h['crop_id']}: image tokens at different positions under '{cond}'")
                with torch.no_grad():
                    hs = model(**inp, output_hidden_states=True).hidden_states
                for l in keep:
                    x = hs[l][0]
                    feats.setdefault(f"{cond}_img_L{l:02d}", []).append(x[mask].float().mean(0).cpu().numpy())
                    feats.setdefault(f"{cond}_last_L{l:02d}", []).append(x[-1].float().cpu().numpy())
            info.append((int(pos0[0]), int(pos0[-1]), int(inp["input_ids"].shape[1])))
            ids.append(h["crop_id"])
        np.savez(out / f"chunk_{k:04d}.npz", crop_id=np.array(ids), info=np.array(info),
                 **{n: np.stack(v).astype(np.float32) for n, v in feats.items()})
        print(f"chunk {k} done")


def score(a):
    B = load(Path(a.scripts) / "08_compare_baseline.py", "cmp08")
    H = {r["crop_id"]: r for r in csv.DictReader(open(a.hints, encoding="utf-8"))}
    parts = [np.load(f) for f in sorted(Path(a.out, "chunks").glob("chunk_*.npz"))]
    if not parts:
        raise SystemExit("no chunks; run extract first")
    ids = np.concatenate([p["crop_id"] for p in parts])
    info = np.concatenate([p["info"] for p in parts])
    F = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files if k not in ("crop_id", "info")}
    keys = sorted({k.split("_", 1)[1] for k in F})
    L = ["# Step 53 - a suggested type in the prompt: which FIDES inputs can it reach?", "",
         f"{len(ids)} test crops of Step 14; image tokens end at position {int(np.median(info[:, 1]))} (median) of "
         f"{int(np.median(info[:, 2]))} tokens; the suggestion is inserted after the image.", "",
         "## Relative change of each state against the plain prompt, ||x_hint - x_none|| / ||x_none||", "",
         "| State | true: median | true: max | mislead: median | mislead: max |", "| --- | --- | --- | --- | --- |"]
    res = {"n": int(len(ids)), "rel": {}}
    for k in keys:
        x0 = F[f"none_{k}"]
        r = {}
        for c in ("true", "mislead"):
            d = np.linalg.norm(F[f"{c}_{k}"] - x0, axis=1) / (np.linalg.norm(x0, axis=1) + 1e-12)
            r[c] = (float(np.median(d)), float(d.max()))
        res["rel"][k] = r
        L.append(f"| {k} | {r['true'][0]:.2e} | {r['true'][1]:.2e} | {r['mislead'][0]:.2e} | {r['mislead'][1]:.2e} |")

    # cue heads
    crops = list(csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")))
    row = {r["crop_id"]: i for i, r in enumerate(crops)}
    part = {}
    for s in ("train", "val", "test"):
        for i in Path(a.split, f"{s}.txt").read_text().split():
            part[i] = s
    lay = [np.load(f) for f in sorted(Path(a.layers, "chunks").glob("chunk_*.npz"))]
    lid = np.concatenate([p["crop_id"] for p in lay])
    tr = np.array([part.get(crops[row[c]]["img_id"]) == "train" for c in lid])

    def stats_of(key):
        X = np.concatenate([p[key] for p in lay]).astype(np.float64)
        return X[tr].mean(0), X[tr].std(0) + 1e-6, X

    L += ["", "## Cue heads (the evidence route's inputs)", ""]
    if a.cue_heads and Path(a.cue_heads).exists():
        ch = np.load(a.cue_heads, allow_pickle=True)
        ck = str(ch["layer"])
        W, b = ch["W"].astype(np.float64), ch["b"].astype(np.float64)
        if ck in keys:
            mu, sd, X = stats_of(ck)
            z = lambda V: ((V - mu) / sd) @ W + b
            S0 = z(F[f"none_{ck}"])
            spread = S0.std(0) + 1e-12
            L.append(f"Cue layer {ck}; {W.shape[1]} cue logits. Change of the cue logits against the plain prompt, in "
                     "units of each cue's spread over these crops, and cue readings that cross 0:")
            L.append("")
            res["cues"] = {"layer": ck}
            for c in ("true", "mislead"):
                Sc = z(F[f"{c}_{ck}"])
                dz = np.abs(Sc - S0) / spread
                flips = int(((Sc > 0) != (S0 > 0)).sum())
                res["cues"][c] = {"max_change_sd": float(dz.max()), "median_change_sd": float(np.median(dz)), "flips": flips,
                                  "readings": int(Sc.size)}
                L.append(f"- {c}: largest change {dz.max():.2e} SD, median {np.median(dz):.2e} SD; readings crossing 0: "
                         f"{flips} of {Sc.size}")
            # sanity: the plain-prompt state should match the stored Step 11 features for the same crops
            pos = {c: i for i, c in enumerate(lid)}
            j = [pos[c] for c in ids if c in pos]
            if j:
                ref = X[j]
                d = np.linalg.norm(F[f"none_{ck}"][[k for k, c in enumerate(ids) if c in pos]] - ref, axis=1) / (np.linalg.norm(ref, axis=1) + 1e-12)
                L.append(f"- check: plain-prompt {ck} against the stored Step 11 features: median relative difference "
                         f"{np.median(d):.2e} (fp16 storage and GPU kernels give small differences)")
        else:
            L.append(f"cue layer {ck} not among the extracted states ({', '.join(keys)}); run extract again with --keep")
    else:
        L.append("no --cue-heads given")

    # final-token probe
    L += ["", "## Linear probe on the final-token state (the residual's hidden-state input)", ""]
    pk = a.probe_key
    if pk in keys:
        mu, sd, X = stats_of(pk)
        classes = sorted({r["cls"] for r in crops})
        K = len(classes)
        y_all = np.array([classes.index(crops[row[c]]["cls"]) for c in lid])
        so = np.array([part.get(crops[row[c]]["img_id"], "") for c in lid])
        prep = lambda V: (lambda U: U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-6))((V - mu) / sd)
        y = np.array([classes.index(H[c]["gt"]) for c in ids])
        # one fit on the split's training crops (weight decay on validation); the states of the three prompts are
        # appended as the only 'test' rows, so they are scored by the same probe
        Xall = np.vstack([prep(X)] + [prep(F[f"{c}_{pk}"]) for c in CONDS])
        yall = np.concatenate([y_all] + [y] * len(CONDS))
        soall = np.concatenate([np.where(so == "test", "", so)] + [np.array(["test"] * len(ids))] * len(CONDS))
        Pn, _ = B.probe_proba(Xall, yall, soall, K, 0)
        n0 = len(so)
        preds = {c: Pn[n0 + k * len(ids): n0 + (k + 1) * len(ids)].argmax(1) for k, c in enumerate(CONDS)}
        res["probe"] = {}
        for c in CONDS:
            m1 = np.array([classes.index(H[i]["m1"]) for i in ids])
            m2 = np.array([classes.index(H[i]["m2"]) for i in ids])
            to_m = (preds[c] == m1) | (preds[c] == m2)
            base_m = (preds["none"] == m1) | (preds["none"] == m2)
            res["probe"][c] = {"acc": float((preds[c] == y).mean()), "changed": float((preds[c] != preds["none"]).mean()),
                               "names_wrong_suggestion": float(to_m.mean()), "names_wrong_suggestion_none": float(base_m.mean())}
            L.append(f"- {c}: accuracy {(preds[c] == y).mean():.1%}; answers changed against the plain prompt "
                     f"{(preds[c] != preds['none']).mean():.1%}; names one of the two wrong classes of the 'mislead' "
                     f"sentence {to_m.mean():.1%} (plain prompt {base_m.mean():.1%})")
    else:
        L.append(f"{pk} not among the extracted states")
    L += ["", "Reading: a cue route that reads image-token states is out of reach of any text placed after the image "
              "(changes at numerical-noise level); the final-token state, and so the residual, is not."]
    (Path(a.out) / "hint_invariance.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (Path(a.out) / "hint_invariance.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("extract", "score"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--hints", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--keep", default="4,16,24")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--layers", default=r"D:\FIDES\outputs\layers_qwen3vl2b")
    ap.add_argument("--cue-heads")
    ap.add_argument("--probe-key", default="last_L16")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    a = ap.parse_args()
    {"extract": extract, "score": score}[a.action](a)


if __name__ == "__main__":
    main()
