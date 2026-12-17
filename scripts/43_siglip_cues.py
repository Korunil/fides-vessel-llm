#!/usr/bin/env python
"""
FIDES - Step 43: contrastive cue scores (SigLIP) for an LLM-free concept-bottleneck baseline (GPU)
===================================================================================================
Scores every vessel crop against the sixteen cue statements with a contrastive vision-language model (SigLIP),
one image-text logit per crop and cue. No class name appears in any statement (they restate the Step-05 questions).

Output (in --out):
  siglip_cues.jsonl   Step-05 "verify" format {"crop_id", "cue", "p_yes", "logit"}, so Step 22 can read it with
                      --verify. p_yes = sigmoid(logit - median logit of that cue over all crops): a label-free shift
                      that keeps values away from Step 22's 1e-4 clipping; Step 22's Platt calibration then refits
                      scale and offset on the annotations, so the shift does not affect the results.
  siglip_cues.npz     raw logits (crops x cues), crop ids, cue ids, statements
  siglip_report.md    model, statements, timing per vessel (batch 1, after warm-up)

Then (CPU), on each block split, run Step 22 with the SAME arguments as the FIDES run, except:
  --verify <out>\\siglip_cues.jsonl --direct-cues --res-dino-only --out <new folder>
(--direct-cues: the SigLIP scores are the cue scores, no distillation into LLM states; --res-dino-only: residual on
the DINOv2 embedding alone. The LLM then plays no part in the decision.)

Usage (from D:\\FIDES, 311env):
  python scripts\\43_siglip_cues.py --out D:\\FIDES\\outputs\\siglip
Requires torch, transformers (SigLIP support), Pillow. First run downloads the model from Hugging Face.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

# The sixteen cues as statements, restating the Step-05 yes/no questions (VERIFY_Q); no class names.
STATEMENTS = {
    "H1": "a photo of a vessel whose hull has a long parallel mid-body, box-like as on a cargo ship",
    "H2": "a photo of a vessel with a low freeboard, the hull sitting low in the water",
    "H4": "a photo of a small craft with a short hull",
    "S1": "a photo of a vessel with its accommodation and bridge at the aft end",
    "S2": "a photo of a vessel with its wheelhouse forward or midship on a short hull",
    "S3": "a photo of a vessel with a long superstructure with several decks",
    "S4": "a photo of a vessel with rows of passenger windows along the superstructure",
    "G3": "a photo of a vessel with a self-unloading boom or conveyor",
    "G4": "a photo of a vessel whose cargo area is visible and free of cranes, derricks or booms",
    "C1": "a photo of a vessel with containers on board",
    "C2": "a photo of a vessel with containers stowed in regular bays across the cargo area",
    "C3": "a photo of a vessel with hatch covers fitted over the cargo holds",
    "C4": "a photo of a vessel with an open cargo hold without hatch covers",
    "L1": "a photo of a vessel with a heap of sand, coal or ore in or above the hold",
    "F1": "a photo of a vessel with fishing gear such as a gantry, net drum, outriggers or trawl booms",
    "F2": "a photo of a vessel with racks of large lamps on frames",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage", help="folder with crop_index.csv")
    ap.add_argument("--model", default="google/siglip-so400m-patch14-384")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--time-n", type=int, default=100, help="crops timed one at a time (batch 1) after warm-up")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu"
    dt = torch.float16 if dev.startswith("cuda") else torch.float32

    ids = [r["crop_id"] for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8"))]
    cues = list(STATEMENTS)
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model, torch_dtype=dt).to(dev).eval()
    print(f"{a.model} on {dev}; {len(ids)} crops x {len(cues)} cues")

    with torch.no_grad():
        t = proc(text=[STATEMENTS[c] for c in cues], padding="max_length", max_length=64, truncation=True,
                 return_tensors="pt").to(dev)
        feat = lambda o: (o if torch.is_tensor(o) else o.pooler_output).float()   # tensor in most versions
        tf = feat(model.get_text_features(**t))
        tf = tf / tf.norm(dim=-1, keepdim=True)
        scale, bias = model.logit_scale.exp().float(), model.logit_bias.float()

        def score(imgs):
            px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev, dt)
            vf = feat(model.get_image_features(pixel_values=px))
            vf = vf / vf.norm(dim=-1, keepdim=True)
            return (vf @ tf.T * scale + bias).cpu().numpy()

        L = np.zeros((len(ids), len(cues)), np.float32)
        t0 = time.time()
        for s in range(0, len(ids), a.batch):
            chunk = ids[s: s + a.batch]
            L[s: s + len(chunk)] = score([Image.open(Path(a.crops, f"{c}.jpg")).convert("RGB") for c in chunk])
            if (s // a.batch) % 20 == 0:
                print(f"  {s + len(chunk)}/{len(ids)} ({time.time() - t0:.0f} s)")

        # latency per vessel, batch 1 (image load + preprocessing + forward), after warm-up
        tn = ids[: a.time_n]
        for c in tn[:5]:
            score([Image.open(Path(a.crops, f"{c}.jpg")).convert("RGB")])
        ts = []
        for c in tn:
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            score([Image.open(Path(a.crops, f"{c}.jpg")).convert("RGB")])
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            ts.append(1000 * (time.perf_counter() - t1))
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.startswith("cuda") else float("nan")

    med = np.median(L, 0)
    with open(out / "siglip_cues.jsonl", "w", encoding="utf-8") as fh:
        for i, c in enumerate(ids):
            for j, q in enumerate(cues):
                p = float(1 / (1 + np.exp(-(L[i, j] - med[j]))))
                fh.write(json.dumps({"crop_id": c, "cue": q, "p_yes": p, "logit": float(L[i, j])}) + "\n")
    np.savez(out / "siglip_cues.npz", logits=L, crop_id=np.array(ids), cues=np.array(cues),
             statements=np.array([STATEMENTS[q] for q in cues]), median=med)
    R = [f"# Step 43 - SigLIP cue scores", "", f"Model: `{a.model}` ({dt}, {dev}); {len(ids)} crops x {len(cues)} cues.",
         f"Latency per vessel (batch 1, image load + preprocessing + forward, {len(ts)} crops after warm-up): "
         f"median {np.median(ts):.0f} ms, mean {np.mean(ts):.0f} ms; peak GPU memory {peak:.2f} GB.", "",
         "| Cue | Statement | median logit |", "| --- | --- | --- |"]
    R += [f"| {q} | {STATEMENTS[q]} | {med[j]:.2f} |" for j, q in enumerate(cues)]
    (out / "siglip_report.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print("\n".join(R))


if __name__ == "__main__":
    main()
