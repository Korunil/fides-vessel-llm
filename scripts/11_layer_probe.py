#!/usr/bin/env python
"""
FIDES - Step 11: where does the class information live inside the VLM?  (layer-by-layer probe)
================================================================================================

  extract (GPU, torch): one forward pass per crop with the Step-05 'plain' prompt (no generation).
          From the language model's hidden states it keeps, every --every layers (0 = the projected
          visual tokens entering the LLM):
            img  = mean over the image tokens   (what the LLM holds about the picture)
            last = the final prompt token       (the state right before the answer is generated)
          Saved in chunks of 500 crops (fp16), restartable.
  probe   (CPU, numpy only - run separately from extract, see the OpenMP note in the project record):
          the same linear probe as Steps 02/08 (train split, weight decay on val) on every layer and
          pooling, scored on the full test split and on the 600 crops the VLM answered in Step 05.
          Reference lines: the frozen DINOv2 probe and the VLM's own generated answers.

Outputs (in --out): chunks/, layer_probe_report.md, layer_probe.png
Usage (from D:\\FIDES):
  python scripts\\11_layer_probe.py extract --model Qwen/Qwen3-VL-2B-Instruct --out D:\\FIDES\\outputs\\layers_qwen3vl2b
  python scripts\\11_layer_probe.py probe   --out D:\\FIDES\\outputs\\layers_qwen3vl2b ^
         --vlm-answers D:\\FIDES\\outputs\\zeroshot\\plain_Qwen3-VL-2B-Instruct.jsonl
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def all_split_crops(a):
    ids = set()
    for s in ("train", "val", "test"):
        ids |= set(Path(a.split, f"{s}.txt").read_text().split())
    return [r for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")) if r["img_id"] in ids]


# ----------------------------------------------------------------------------- extract (GPU)
def extract(a):
    import torch
    from PIL import Image
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x
    Z = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    out = Path(a.out) / "chunks"
    out.mkdir(parents=True, exist_ok=True)
    rows = all_split_crops(a)
    chunks = [rows[i:i + a.chunk] for i in range(0, len(rows), a.chunk)]
    todo = [k for k in range(len(chunks)) if not (out / f"chunk_{k:04d}.npz").exists()]
    print(f"{len(rows)} crops in {len(chunks)} chunks; {len(todo)} chunks to run")
    if not todo:
        return
    proc, model = Z.load_model(a)
    cfg = model.config
    img_id = getattr(cfg, "image_token_id", None) or getattr(cfg, "image_token_index", None)
    if img_id is None:
        img_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    print(f"image token id {img_id}")
    for k in tqdm(todo, desc="chunks"):
        feats, ids = {}, []
        for r in chunks[k]:
            img = Image.open(Path(a.crops, f"{r['crop_id']}.jpg")).convert("RGB")
            img.thumbnail((a.max_side, a.max_side))
            inp = Z.encode(proc, img, Z.PROMPT_PLAIN, a.device)
            with torch.no_grad():
                hs = model(**inp, output_hidden_states=True).hidden_states
            mask = inp["input_ids"][0] == img_id
            if not mask.any():
                raise SystemExit("no image tokens found in the input; check the image token id")
            layers = list(range(0, len(hs), a.every))
            if layers[-1] != len(hs) - 1:
                layers.append(len(hs) - 1)
            for l in layers:
                h = hs[l][0]
                feats.setdefault(f"img_L{l:02d}", []).append(h[mask].float().mean(0).cpu().numpy().astype(np.float16))
                feats.setdefault(f"last_L{l:02d}", []).append(h[-1].float().cpu().numpy().astype(np.float16))
            ids.append(r["crop_id"])
        np.savez(out / f"chunk_{k:04d}.npz", crop_id=np.array(ids), **{n: np.stack(v) for n, v in feats.items()})


# ----------------------------------------------------------------------------- probe (CPU)
def probe(a):
    B = load(Path(a.scripts) / "08_compare_baseline.py", "cmp08")
    crops = list(csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")))
    row = {r["crop_id"]: i for i, r in enumerate(crops)}
    split = {}
    for s in ("train", "val", "test"):
        for i in Path(a.split, f"{s}.txt").read_text().split():
            split[i] = s
    split_of = np.array([split.get(r["img_id"], "") for r in crops])
    classes = sorted({r["cls"] for r in crops})
    y = np.array([classes.index(r["cls"]) for r in crops])
    K = len(classes)

    files = sorted(Path(a.out, "chunks").glob("chunk_*.npz"))
    if not files:
        raise SystemExit("no chunks found; run extract first")
    parts = [np.load(f) for f in files]
    keys = [k for k in parts[0].files if k != "crop_id"]
    ids = np.concatenate([p["crop_id"] for p in parts])
    have = np.zeros(len(crops), bool)
    have[[row[c] for c in ids]] = True
    so = np.where(have, split_of, "")                 # crops without features take no part
    t = so == "test"
    print(f"features for {have.sum()} crops; test {t.sum()}")

    sub = None
    if a.vlm_answers and Path(a.vlm_answers).exists():
        Z = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
        recs = [json.loads(l) for l in open(a.vlm_answers, encoding="utf-8") if l.strip()]
        sub = np.array([row[r["crop_id"]] for r in recs if r["crop_id"] in row and have[row[r["crop_id"]]]])
        vlm_ok = np.mean([Z.parse("plain", r.get("raw", ""))["label"] == r["gt"] for r in recs])

    def score(P):
        pred = P.argmax(1)
        res = [(pred[t] == y[t]).mean(), B.macro_f1(y[t], pred[t], K)]
        if sub is not None:
            res += [(pred[sub] == y[sub]).mean()]
        return res

    E = np.load(Path(a.leak, "crop_embeddings.npy")).astype(np.float32)
    P_dino, _ = B.probe_proba(E, y, so, K, a.probe_seed)
    ref = score(P_dino)

    results = {}
    for k in keys:
        X = np.zeros((len(crops), parts[0][k].shape[1]), np.float32)
        X[[row[c] for c in ids]] = np.concatenate([p[k] for p in parts]).astype(np.float32)
        tr = so == "train"
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        X = (X - mu) / sd
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6   # same scale as the L2-normalised DINOv2 input
        P, wd = B.probe_proba(X, y, so, K, a.probe_seed)
        results[k] = score(P) + [wd]
        print(f"  {k}: test {results[k][0]:.1%}" + (f", 600-crop {results[k][2]:.1%}" if sub is not None else ""))

    L = ["# Layer-by-layer linear probe of the VLM's hidden states", "",
         f"Features: {a.out} ({have.sum()} crops). Split: {a.split}. Same probe as Steps 02/08 (train split, "
         "weight decay chosen on val); hidden states z-scored on train, then L2-normalised.",
         "img = mean over image tokens; last = final prompt token (state before the answer). Layer 0 = visual "
         "tokens as they enter the language model.", "",
         "| Features | Layer | Test accuracy | Macro-F1 | 600-crop accuracy | weight decay |", "| --- | --- | --- | --- | --- | --- |"]
    L.append(f"| DINOv2 probe (reference) | - | {ref[0]:.1%} | {ref[1]:.3f} | "
             f"{'-' if sub is None else f'{ref[2]:.1%}'} | - |")
    if sub is not None:
        L.append(f"| VLM generated answer (Step 05) | - | - | - | {vlm_ok:.1%} | - |")
    for k in sorted(keys, key=lambda s: (s.split('_')[0], int(s.split('L')[1]))):
        r = results[k]
        pool, lay = k.split("_")
        L.append(f"| {pool} | {int(lay[1:])} | {r[0]:.1%} | {r[1]:.3f} | {'-' if sub is None else f'{r[2]:.1%}'} | {r[-1]} |")
    rdir = Path(a.report_out or a.out)
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "layer_probe_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (rdir / "layer_probe_summary.json").write_text(json.dumps({
        "split": str(a.split), "dinov2": ref[0], "vlm_generated_600": (vlm_ok if sub is not None else None),
        "layers": {k: results[k][0] for k in keys}}, indent=1), encoding="utf-8")
    print("\n".join(L))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for pool, lab in (("img", "image tokens (mean)"), ("last", "final prompt token")):
            ks = sorted([k for k in keys if k.startswith(pool)], key=lambda s: int(s.split("L")[1]))
            ax.plot([int(k.split("L")[1]) for k in ks], [results[k][0] for k in ks], marker="o", label=lab)
        ax.axhline(ref[0], ls="--", c="grey", label="DINOv2 probe")
        if sub is not None:
            ax.axhline(vlm_ok, ls=":", c="firebrick", label="VLM generated answer (600 crops)")
        ax.set_xlabel("Language-model layer (0 = visual tokens entering the LLM)")
        ax.set_ylabel("Linear-probe test accuracy")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(rdir / "layer_probe.png", dpi=200)
    except Exception as e:
        print(f"  figure skipped: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("extract", "probe"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--every", type=int, default=4, help="keep every N-th layer (plus the last)")
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--report-out", help="probe: folder for the report (default: --out); use one per split")
    ap.add_argument("--vlm-answers", help="Step-05 plain JSONL of the same model (reference line)")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--probe-seed", type=int, default=0)
    a = ap.parse_args()
    extract(a) if a.action == "extract" else probe(a)


if __name__ == "__main__":
    main()
