#!/usr/bin/env python
"""
FIDES - Step 21: logit lens - at which layer do the model's own word vectors turn the hidden state into 'bulk'?
==============================================================================================================
  export (torch; separate call, loads the model once): from the model file, the output word vectors of the class-name first tokens
          (Step 16 meta.json) and the final RMSNorm weight -> lens_weights.npz. No GPU needed.
  lens   (CPU, numpy): for every saved final-prompt-token hidden state (Step 11: last_L00 ... last_L28) applies the
          model's final RMSNorm and word vectors ('what its words would say if it stopped here'), and compares,
          per layer: accuracy of that word readout, share of 'bulk', agreement with the model's real first-token
          choice (Step 16), and the linear-probe accuracy at the same layer (Step 11: 'what it knows').
          For the last layer the saved state may already be normalised; both readings are tried and the one that
          matches the model's real choice is used (reported).
Usage (from D:\\FIDES):
  python scripts\\21_logit_lens.py export --out D:\\FIDES\\outputs\\lens_qwen3vl2b --readout D:\\FIDES\\outputs\\readout_qwen3vl2b
  python scripts\\21_logit_lens.py lens   --out D:\\FIDES\\outputs\\lens_qwen3vl2b --readout D:\\FIDES\\outputs\\readout_qwen3vl2b ^
         --layers D:\\FIDES\\outputs\\layers_qwen3vl2b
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


def export(a):
    import torch
    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLM
    meta = json.loads((Path(a.readout) / "meta.json").read_text(encoding="utf-8"))
    model = AutoVLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map=a.device)
    E = model.get_output_embeddings().weight.detach()[meta["token_ids"]].float().cpu().numpy()
    norm = None
    for n, m in model.named_modules():
        if n.endswith("language_model.norm") or n == "model.norm" or n.endswith(".model.norm"):
            norm = m
    if norm is None:
        raise SystemExit("final norm not found")
    w = norm.weight.detach().float().cpu().numpy()
    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out) / "lens_weights.npz", E=E, norm_w=w, eps=eps, token_ids=np.array(meta["token_ids"]),
             owner=np.array(meta["owner"]))
    print(f"exported {E.shape[0]} word vectors and final norm (eps {eps})")


def lens(a):
    Z = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    CL, K = Z.CLASSES, len(Z.CLASSES)
    lw = np.load(Path(a.out) / "lens_weights.npz")
    E, w, eps, owner = lw["E"].astype(np.float64), lw["norm_w"].astype(np.float64), float(lw["eps"]), lw["owner"]
    # model's real forced choice (Step 16)
    parts = [np.load(f) for f in sorted((Path(a.readout) / "chunks").glob("chunk_*.npz"))]
    rid = np.concatenate([p["crop_id"] for p in parts])
    LP = np.concatenate([p["cand_lp"] for p in parts]).astype(np.float64)
    real = np.stack([np.logaddexp.reduce(LP[:, owner == k], axis=1) for k in range(K)], 1).argmax(1)
    realpos = {c: i for i, c in enumerate(rid)}
    lay = [np.load(f) for f in sorted(Path(a.layers, "chunks").glob("chunk_*.npz"))]
    ids = np.concatenate([p["crop_id"] for p in lay])
    keep = np.array([c in realpos for c in ids])
    crops = {r["crop_id"]: r for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8"))}
    split = {}
    for s in ("train", "val", "test"):
        for i in Path(a.split, f"{s}.txt").read_text().split():
            split[i] = s
    te = np.array([split.get(crops[c]["img_id"]) == "test" for c in ids]) & keep
    y = np.array([CL.index(crops[c]["cls"]) for c in ids])
    rc = np.array([real[realpos[c]] if c in realpos else -1 for c in ids])
    probe = {}
    pf = Path(a.layers) / "layer_probe_summary.json"
    if a.probe_summary:
        pf = Path(a.probe_summary)
    if pf.exists():
        probe = json.loads(pf.read_text(encoding="utf-8"))["layers"]

    def read(H, normalise):
        if normalise:
            H = H / np.sqrt((H ** 2).mean(1, keepdims=True) + eps) * w
        lg = H @ E.T
        return np.stack([np.logaddexp.reduce(lg[:, owner == k], axis=1) for k in range(K)], 1)   # all spellings of a class

    keys = sorted([k for k in lay[0].files if k.startswith("last_")], key=lambda s: int(s.split("L")[1]))
    last = keys[-1]
    rows = []
    for k in keys:
        H = np.concatenate([p[k] for p in lay]).astype(np.float64)
        opts = [True] if k != last else [True, False]
        best = None
        for nz in opts:
            S = read(H, nz)
            agr = (S.argmax(1)[te] == rc[te]).mean()
            if best is None or agr > best[0]:
                best = (agr, S, nz)
        agr, S, nz = best
        p = S.argmax(1)
        srt = np.argsort(-S, 1)
        rank = np.array([int(np.where(srt[i] == y[i])[0][0]) + 1 for i in range(len(y))])
        rows.append((int(k.split("L")[1]), (p[te] == y[te]).mean(), (p[te] == CL.index("bulk cargo carrier")).mean(),
                     (p[te] == CL.index("ore carrier")).mean(), agr, rank[te].mean(), probe.get(k), nz))
    L = ["# Logit lens: what the model's own words would say at each layer, vs what it knows", "",
         f"Final-prompt-token hidden states (Step 11), final RMSNorm + output word vectors of the class-name first tokens; "
         f"test split {te.sum()} crops. 'Knows' = linear probe at the same layer (Step 11).", "",
         "| Layer | Word readout accuracy | says 'bulk' | says 'ore' | agrees with the model's real choice | mean rank of the true class (1-6) | Linear probe ('knows') |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for l, acc, bulk, ore, agr, rk, pr, nz in rows:
        L.append(f"| {l}{'' if nz else ' (saved state already normalised)'} | {acc:.1%} | {bulk:.0%} | {ore:.0%} | {agr:.0%} | "
                 f"{rk:.2f} | {'-' if pr is None else f'{pr:.1%}'} |")
    (Path(a.out) / "logit_lens_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.8))
        xs = [r[0] for r in rows]
        ax.plot(xs, [r[1] for r in rows], marker="o", label="what its words would say (logit lens)")
        if all(r[6] is not None for r in rows):
            ax.plot(xs, [r[6] for r in rows], marker="o", label="what it knows (linear probe)")
        ax.plot(xs, [r[2] for r in rows], ls="--", label="share answering 'bulk'")
        ax.set_xlabel("Language-model layer")
        ax.set_ylabel("Share of test crops")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(Path(a.out) / "logit_lens.png", dpi=200)
    except Exception as e:
        print(f"  figure skipped: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("export", "lens"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--readout", required=True, help="Step-16 folder of the same model")
    ap.add_argument("--layers", help="Step-11 folder of the same model (lens)")
    ap.add_argument("--probe-summary", help="layer_probe_summary.json (default: <layers>/layer_probe_summary.json)")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--device", default="cuda", help="export: where to load the model (cpu needs ~2 bytes x params of RAM)")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    a = ap.parse_args()
    export(a) if a.action == "export" else lens(a)


if __name__ == "__main__":
    main()
