#!/usr/bin/env python
"""
FIDES - Step 31: runtime and GPU memory of each way of getting an answer (GPU)
==============================================================================
Measures, on the same crops and the same GPU, per-crop latency (image load + preprocessing + model, CUDA-synchronised)
and peak GPU memory of:

  free_plain     the model writes the class name (Step 05 plain prompt, up to 16 new tokens)
  free_cue       the model writes JSON with class, cited features and an explanation (Step 05 cue prompt, up to 320)
  teacher_16     the 16 label-free yes/no questions asked one by one (16 forward passes, Step 05 verify)
  fides_er       ONE forward pass with hidden states -> cue heads + evidence route + residual (+ DINOv2-g CLS if
                 --dino-model is given) -> class decided; the answer text is then generated with the chosen class
                 forced at the first token (as Step 18), up to 16 new tokens
  fides_er_core  fides_er without writing the text (decision + cited cues only)
  fides_er_no_dino  fides_er_core without the DINOv2 forward (the cost of that component)

The heads are small matrix products; their weights are taken from Step 22's cue_heads.npz when given, otherwise random
weights of the right size are used (timing only: no accuracy is measured here). Models stay loaded; the first
--warmup crops are not timed. Run with the GPU otherwise idle.

Usage (from D:\\FIDES):
  python scripts\\31_runtime.py --out D:\\FIDES\\outputs\\runtime --n 100 ^
      --cue-heads D:\\FIDES\\outputs\\seeds\\seed0\\evidence_v3\\cue_heads.npz --dino-model facebook/dinov2-giant
Outputs: runtime_report.md, runtime_summary.json, runtime_per_crop.csv
"""
import argparse
import csv
import importlib.util
import json
import platform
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
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--dino-model", default="", help="e.g. facebook/dinov2-giant (the residual's image features); empty = skip")
    ap.add_argument("--dino-res", type=int, default=224)
    ap.add_argument("--cue-heads", default="", help="Step 22 cue_heads.npz (optional)")
    ap.add_argument("--n", type=int, default=100, help="timed crops (taken from the Step 05 test sample)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--pipelines", nargs="+", default=["fides_er_core", "fides_er_no_dino", "fides_er", "free_plain", "teacher_16", "free_cue"])
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    a = ap.parse_args()
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModel, LogitsProcessor, LogitsProcessorList

    Z = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = Z.load_items(a)
    rng = np.random.default_rng(0)
    items = [items[i] for i in rng.permutation(len(items))[: a.n + a.warmup]]
    dev = a.device
    cuda = dev.startswith("cuda") and torch.cuda.is_available()
    sync = lambda: torch.cuda.synchronize() if cuda else None
    gb = lambda b: b / 1024 ** 3
    reset_peak = lambda: torch.cuda.reset_peak_memory_stats() if cuda else None
    allocated = lambda: torch.cuda.memory_allocated() if cuda else 0
    peak = lambda: torch.cuda.max_memory_allocated() if cuda else 0

    reset_peak()
    base = allocated()
    proc, model = Z.load_model(a)
    sync()
    mem_vlm = allocated() - base
    tok = getattr(proc, "tokenizer", proc)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    cfg = model.config
    img_tok = getattr(cfg, "image_token_id", None) or getattr(cfg, "image_token_index", None)
    if img_tok is None:
        img_tok = tok.convert_tokens_to_ids("<|image_pad|>")
    yes_no = Z.yes_no_ids(tok)

    # class first tokens (as Step 16)
    tids, owner = [], []
    for k, name in enumerate(Z.CLASSES):
        for v in (name, name.capitalize(), " " + name, " " + name.capitalize()):
            t = tok.encode(v, add_special_tokens=False)[0]
            if t not in tids:
                tids.append(t)
                owner.append(k)
    K = len(Z.CLASSES)
    Q = len(Z.VERIFY_Q)

    dino, mem_dino = None, 0
    if a.dino_model:
        before = allocated()
        dino = AutoModel.from_pretrained(a.dino_model, dtype=torch.float16).to(dev).eval()
        sync()
        mem_dino = allocated() - before
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    # head weights: real cue heads when given, other heads random of the right size
    hd = int(getattr(getattr(cfg, "text_config", cfg), "hidden_size", 2048))
    cue_layer, Wq, bq = "img_L16", rng.normal(size=(hd, Q)) * 0.01, np.zeros(Q)
    if a.cue_heads and Path(a.cue_heads).exists():
        ch = np.load(a.cue_heads, allow_pickle=True)
        cue_layer, Wq, bq = str(ch["layer"]), ch["W"], ch["b"]
    res_layers = ["img_L04", "last_L16", "last_L24"]
    dd = int(getattr(dino.config, "hidden_size", 1536)) if dino is not None else 0
    Wc, Wr = rng.normal(size=(Q, K)) * 0.1, rng.normal(size=(len(res_layers) * hd + K + dd, K)) * 0.01
    need = sorted({int(s[-2:]) for s in [cue_layer] + res_layers})

    def image(r):
        im = Image.open(Path(a.crops, f"{r['crop_id']}.jpg")).convert("RGB")
        im.thumbnail((a.max_side, a.max_side))
        return im

    def dino_cls(im):
        res = a.dino_res
        c = im.copy()
        c.thumbnail((res, res))
        canvas = Image.new("RGB", (res, res), (124, 116, 104))
        canvas.paste(c, ((res - c.width) // 2, (res - c.height) // 2))
        x = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev)
        x = ((x - mean) / std).half()
        return dino(pixel_values=x).last_hidden_state[0, 0].float().cpu().numpy()

    class Force(LogitsProcessor):
        def __init__(self, start, k):
            self.start, self.k = start, k

        def __call__(self, input_ids, scores):
            if input_ids.shape[1] != self.start:
                return scores
            allowed = [tids[j] for j in range(len(tids)) if owner[j] == self.k]
            best = max(allowed, key=lambda t: float(scores[0, t]))
            new = torch.full_like(scores, float("-inf"))
            new[0, best] = 0.0
            return new

    def fides(r, write_text, use_dino=True):
        im = image(r)
        inp = Z.encode(proc, im, Z.PROMPT_PLAIN, dev)
        out_ = model(**inp, output_hidden_states=True)
        hs = out_.hidden_states
        mask = inp["input_ids"][0] == img_tok
        feat = {}
        for l in need:
            h = hs[min(l, len(hs) - 1)][0]                 # min() only matters for tiny test models
            feat[f"img_L{l:02d}"] = h[mask].float().mean(0)
            feat[f"last_L{l:02d}"] = h[-1].float()
        lp = torch.log_softmax(out_.logits[0, -1].float(), -1)
        words = np.array([float(torch.logsumexp(lp[[tids[j] for j in range(len(tids)) if owner[j] == k]], 0)) for k in range(K)])
        F = {k: v.cpu().numpy() for k, v in feat.items()}
        cue_p = 1 / (1 + np.exp(-(F[cue_layer] @ Wq + bq)))
        xr = np.concatenate([F[k] for k in res_layers] + [words] + ([dino_cls(im)] if dino is not None and use_dino else [np.zeros(dd)] if dino is not None else []))
        E = (cue_p - 0.5) @ Wc
        logits = E + xr @ Wr
        k_star = int(np.argmax(logits))
        cited = np.argsort(-(cue_p * Wc[:, k_star]))[:3]
        res = {"class": Z.CLASSES[k_star], "cues": [list(Z.VERIFY_Q)[j] for j in cited]}
        if write_text:
            fp = Force(inp["input_ids"].shape[1], k_star)
            gen = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id,
                                 logits_processor=LogitsProcessorList([fp]))
            res["text"] = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return json.dumps(res)

    def free(r, prompt, max_new):
        inp = Z.encode(proc, image(r), prompt, dev)
        gen = model.generate(**inp, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id)
        return int(gen.shape[1] - inp["input_ids"].shape[1])

    def teacher(r):
        im = image(r)
        for q in Z.VERIFY_Q.values():
            inp = Z.encode(proc, im, Z.PROMPT_VERIFY.format(q=q), dev)
            lg = model(**inp).logits[0, -1].float()
            pr = torch.softmax(lg, -1)
            _ = float(pr[yes_no["yes"]].sum())
        return Q

    run = {"fides_er_core": lambda r: fides(r, False), "fides_er": lambda r: fides(r, True),
           "fides_er_no_dino": lambda r: fides(r, False, use_dino=False),
           "free_plain": lambda r: free(r, Z.PROMPT_PLAIN, 16), "free_cue": lambda r: free(r, Z.PROMPT_CUE, 320),
           "teacher_16": teacher}
    res, per, errors = {}, [], {}
    for p in a.pipelines:
        reset_peak()
        ts, extra = [], []
        try:
            with torch.no_grad():
                for i, r in enumerate(items):
                    sync()
                    t0 = time.perf_counter()
                    e = run[p](r)
                    sync()
                    dt = time.perf_counter() - t0
                    if i >= a.warmup:
                        ts.append(dt)
                        extra.append(e)
                        per.append({"pipeline": p, "crop_id": r["crop_id"], "seconds": f"{dt:.4f}"})
        except Exception as ex:                      # keep the other pipelines' numbers
            errors[p] = f"{type(ex).__name__}: {ex}"[:200]
            print(f"{p}: FAILED - {errors[p]}")
            if cuda:
                torch.cuda.empty_cache()
            continue
        ts = np.array(ts)
        res[p] = {"n": len(ts), "median_s": float(np.median(ts)), "p90_s": float(np.percentile(ts, 90)),
                  "mean_s": float(ts.mean()), "crops_per_s": float(1 / ts.mean()),
                  "peak_gb": gb(peak()),
                  "mean_new_tokens": float(np.mean(extra)) if p.startswith("free") else None}
        print(f"{p}: median {res[p]['median_s'] * 1000:.0f} ms, p90 {res[p]['p90_s'] * 1000:.0f} ms, "
              f"peak {res[p]['peak_gb']:.2f} GB")
        if p == "fides_er" and extra:
            print("  example output:", extra[0])

    gpu = torch.cuda.get_device_name(0) if cuda else "cpu"
    total = torch.cuda.get_device_properties(0).total_memory if cuda else 0
    info = {"gpu": gpu, "gpu_memory_gb": gb(total), "torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "model": a.model, "four_bit": bool(a.four_bit), "dino": a.dino_model,
            "weights_gb": {"vlm": gb(mem_vlm), "dino": gb(mem_dino)}, "max_side": a.max_side,
            "cue_heads": bool(a.cue_heads and Path(a.cue_heads).exists())}
    names = {"fides_er_core": "FIDES, decision + cited cues (one pass)",
             "fides_er_no_dino": "FIDES core without the DINOv2 image features", "fides_er": "FIDES, with the answer written",
             "free_plain": "Free generation, class name", "free_cue": "Free generation, JSON with cues + explanation",
             "teacher_16": "16 label-free yes/no questions (one pass each)"}
    L = ["# Runtime and GPU memory", "",
         f"{gpu} ({info['gpu_memory_gb']:.1f} GB); {a.model}{' 4-bit' if a.four_bit else ' bf16'}"
         f"{'; DINOv2 ' + a.dino_model + ' fp16' if a.dino_model else ''}; torch {torch.__version__}, transformers "
         f"{transformers.__version__}. {a.n} test crops timed after {a.warmup} warm-up crops, batch size 1, crops resized "
         f"to fit {a.max_side} px. Times include image loading and preprocessing.", "",
         f"Model weights in GPU memory: VLM {info['weights_gb']['vlm']:.2f} GB"
         + (f", DINOv2 {info['weights_gb']['dino']:.2f} GB" if a.dino_model else "") + ".", "",
         "| Pipeline | median per crop | 90th percentile | crops / s | peak GPU memory | new tokens |",
         "| --- | --- | --- | --- | --- | --- |"]
    for p in a.pipelines:
        if p not in res:
            L.append(f"| {names[p]} | failed: {errors.get(p, '')} | | | | |")
            continue
        r = res[p]
        nt = "" if r["mean_new_tokens"] is None else f"{r['mean_new_tokens']:.0f}"
        L.append(f"| {names[p]} | {r['median_s'] * 1000:.0f} ms | {r['p90_s'] * 1000:.0f} ms | {r['crops_per_s']:.1f} | "
                 f"{r['peak_gb']:.2f} GB | {nt} |")
    if "fides_er_core" in res and "teacher_16" in res:
        L += ["", f"FIDES (decision + cues) takes {res['fides_er_core']['median_s'] / res['teacher_16']['median_s']:.0%} of the "
                  "time needed to ask the 16 cue questions one by one."]
    if not info["cue_heads"]:
        L += ["", "Cue-head weights were random (no --cue-heads): timing only."]
    (out / "runtime_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "runtime_summary.json").write_text(json.dumps({"info": info, "pipelines": res, "errors": errors}, indent=1), encoding="utf-8")
    with open(out / "runtime_per_crop.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["pipeline", "crop_id", "seconds"])
        w.writeheader()
        w.writerows(per)
    print("\n".join(L))


if __name__ == "__main__":
    main()
