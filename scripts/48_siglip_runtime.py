#!/usr/bin/env python
"""
FIDES - Step 48: runtime and GPU memory of the contrastive-cue baseline (SigLIP cues + DINOv2-giant residual) (GPU)
==================================================================================================================
Per vessel, batch size 1, on the same test crops and with the same timing rules as Step 31 (image loading and
preprocessing included, CUDA-synchronised, the first --warmup crops not timed): SigLIP image embedding scored
against the sixteen cue statements (text embeddings computed once), the DINOv2-giant CLS embedding (224 px), and
the linear evidence route and residual (small matrix products; random weights of the right size, timing only).
Only these two models are loaded, so the peak memory is that of the baseline alone.

Usage (from D:\\FIDES):
  python scripts\\48_siglip_runtime.py --out D:\\FIDES\\outputs\\runtime_siglip --n 100
Outputs: runtime_siglip.md, runtime_siglip.json
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--siglip", default="google/siglip-so400m-patch14-384")
    ap.add_argument("--dino-model", default="facebook/dinov2-giant")
    ap.add_argument("--dino-res", type=int, default=224)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    a = ap.parse_args()
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    Z = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    S43 = load(Path(a.scripts) / "43_siglip_cues.py", "s43")
    items = Z.load_items(a)
    rng = np.random.default_rng(0)
    items = [items[i] for i in rng.permutation(len(items))[: a.n + a.warmup]]   # the crops Step 31 times
    dev = a.device
    cuda = dev.startswith("cuda") and torch.cuda.is_available()
    sync = lambda: torch.cuda.synchronize() if cuda else None
    gb = lambda b: b / 1024 ** 3
    dt = torch.float16 if cuda else torch.float32

    base = torch.cuda.memory_allocated() if cuda else 0
    proc = AutoProcessor.from_pretrained(a.siglip)
    sig = AutoModel.from_pretrained(a.siglip, torch_dtype=dt).to(dev).eval()
    sync()
    m_sig = (torch.cuda.memory_allocated() - base) if cuda else 0
    dino = AutoModel.from_pretrained(a.dino_model, torch_dtype=dt).to(dev).eval()
    sync()
    m_dino = (torch.cuda.memory_allocated() - base) - m_sig if cuda else 0
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    cues = list(S43.STATEMENTS)
    feat = lambda o: (o if torch.is_tensor(o) else o.pooler_output).float()
    with torch.no_grad():
        t = proc(text=[S43.STATEMENTS[c] for c in cues], padding="max_length", max_length=64, truncation=True,
                 return_tensors="pt").to(dev)
        tf = feat(sig.get_text_features(**t))
        tf = tf / tf.norm(dim=-1, keepdim=True)
        scale, bias = sig.logit_scale.exp().float(), sig.logit_bias.float()
    K, Q, dd = 6, len(cues), int(getattr(dino.config, "hidden_size", 1536))
    Wc, Wr = rng.normal(size=(Q, K)) * 0.1, rng.normal(size=(dd, K)) * 0.01

    def run(r):
        im = Image.open(Path(a.crops, f"{r['crop_id']}.jpg")).convert("RGB")
        im.thumbnail((a.max_side, a.max_side))
        px = proc(images=[im], return_tensors="pt")["pixel_values"].to(dev, dt)
        vf = feat(sig.get_image_features(pixel_values=px))
        vf = vf / vf.norm(dim=-1, keepdim=True)
        logit = (vf @ tf.T * scale + bias)[0].cpu().numpy()
        c = im.copy()
        c.thumbnail((a.dino_res, a.dino_res))
        canvas = Image.new("RGB", (a.dino_res, a.dino_res), (124, 116, 104))
        canvas.paste(c, ((a.dino_res - c.width) // 2, (a.dino_res - c.height) // 2))
        x = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev)
        x = ((x - mean) / std).to(dt)
        cls = dino(pixel_values=x).last_hidden_state[0, 0].float().cpu().numpy()
        cue_p = 1 / (1 + np.exp(-logit))
        z = (cue_p - 0.5) @ Wc + cls @ Wr
        return int(np.argmax(z))

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    ts = []
    with torch.no_grad():
        for i, r in enumerate(items):
            sync()
            t0 = time.perf_counter()
            run(r)
            sync()
            if i >= a.warmup:
                ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    res = {"n": len(ts), "median_ms": 1000 * float(np.median(ts)), "p90_ms": 1000 * float(np.percentile(ts, 90)),
           "peak_gb": gb(torch.cuda.max_memory_allocated()) if cuda else None,
           "weights_gb": {"siglip": gb(m_sig), "dino": gb(m_dino)},
           "gpu": torch.cuda.get_device_name(0) if cuda else "cpu", "siglip": a.siglip, "dino": a.dino_model}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = ["# Step 48 - runtime of the contrastive-cue baseline (SigLIP cues + DINOv2-giant residual)", "",
         f"{res['gpu']}; {a.siglip} and {a.dino_model} ({dt}); {len(ts)} test crops after {a.warmup} warm-up crops, "
         "batch size 1, image loading and preprocessing included; only these two models loaded.", "",
         "| Pipeline | median | 90th percentile | peak GPU memory | weights (SigLIP / DINOv2-giant) |",
         "| --- | --- | --- | --- | --- |",
         f"| SigLIP cues + DINOv2-giant, class and cited cues | {res['median_ms']:.0f} ms | {res['p90_ms']:.0f} ms | "
         f"{res['peak_gb']:.2f} GB | {res['weights_gb']['siglip']:.2f} / {res['weights_gb']['dino']:.2f} GB |"]
    (out / "runtime_siglip.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "runtime_siglip.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
