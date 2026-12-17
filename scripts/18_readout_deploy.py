#!/usr/bin/env python
"""
FIDES - Step 18: the readout repair applied DURING generation (GPU) - does the model now write the right class?
==============================================================================================================
For each of the 600 Step-05 test crops: one forward pass gives the hidden feature the repair uses (Step 17
export); the repair's 6 corrections are added to the model's own class scores at the FIRST generated token,
the class with the highest corrected score is chosen, and its most likely spelling is the only allowed first
token. Everything after the first token is the model's own free generation (it must complete the class name
itself). No other behaviour of the model is changed.

  run    (GPU)   -> repaired_<model>.jsonl (restartable)
  score  (CPU)   -> deploy_report.md: accuracy of the generated TEXT, parse rate, whether the completion matches
                    the chosen first token, examples
Usage (from D:\\FIDES):
  python scripts\\18_readout_deploy.py run   --repair D:\\FIDES\\outputs\\readout_qwen3vl2b\\explore\\repair.npz --out D:\\FIDES\\outputs\\readout_qwen3vl2b\\deploy
  python scripts\\18_readout_deploy.py score --out D:\\FIDES\\outputs\\readout_qwen3vl2b\\deploy
"""
import argparse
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


def run(a, Z):
    import torch
    from PIL import Image
    from transformers import LogitsProcessor, LogitsProcessorList
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x
    rp = np.load(a.repair)
    layer, pool = int(rp["layer"]), str(rp["pool"])
    W, b, mu, sd = rp["W"], rp["b"], rp["mu"], rp["sd"]
    tids, owner, K = rp["token_ids"].tolist(), rp["owner"].tolist(), int(rp["K"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"repaired_{Z.model_tag(a.model)}.jsonl"
    done = {json.loads(l)["crop_id"] for l in open(path, encoding="utf-8") if l.strip()} if path.exists() else set()
    items = [r for r in Z.load_items(a) if r["crop_id"] not in done]
    print(f"repair from {pool} layer {layer}; {len(done)} done, {len(items)} to run -> {path}")
    if not items:
        return
    proc, model = Z.load_model(a)
    tok = getattr(proc, "tokenizer", proc)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    cfg = model.config
    img_id = getattr(cfg, "image_token_id", None) or getattr(cfg, "image_token_index", None)

    class Repair(LogitsProcessor):
        def __init__(self, start, delta):
            self.start, self.delta, self.info = start, delta, {}

        def __call__(self, input_ids, scores):
            if input_ids.shape[1] != self.start:
                return scores
            lp = torch.log_softmax(scores[0].float(), -1)
            cls = []
            for k in range(K):
                t = [tids[j] for j in range(len(tids)) if owner[j] == k]
                cls.append(float(torch.logsumexp(lp[t], 0)) + float(self.delta[k]))
            k_star = int(np.argmax(cls))
            allowed = [tids[j] for j in range(len(tids)) if owner[j] == k_star]
            best_tok = max(allowed, key=lambda t: float(lp[t]))
            self.info = {"chosen": k_star, "native": int(np.argmax(np.array(cls) - self.delta)), "scores": cls}
            new = torch.full_like(scores, float("-inf"))
            new[0, best_tok] = 0.0
            return new

    with open(path, "a", encoding="utf-8") as f:
        for r in tqdm(items, desc="repaired"):
            img = Image.open(Path(a.crops, f"{r['crop_id']}.jpg")).convert("RGB")
            img.thumbnail((a.max_side, a.max_side))
            inp = Z.encode(proc, img, Z.PROMPT_PLAIN, a.device)
            with torch.no_grad():
                hs = model(**inp, output_hidden_states=True).hidden_states[layer][0]
                if pool == "last":
                    h = hs[-1]
                else:
                    h = hs[inp["input_ids"][0] == img_id].mean(0)
                x = (h.float().cpu().numpy() - mu) / sd
                x = x / (np.linalg.norm(x) + 1e-6)
                delta = x @ W + b
                rp_ = Repair(inp["input_ids"].shape[1], delta)
                gen = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id,
                                     logits_processor=LogitsProcessorList([rp_]))
            raw = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            f.write(json.dumps({"crop_id": r["crop_id"], "gt": r["cls"], "raw": raw,
                                "chosen": Z.CLASSES[rp_.info["chosen"]], "native": Z.CLASSES[rp_.info["native"]]}) + "\n")
            f.flush()


def score(a, Z):
    out = Path(a.out)
    path = out / f"repaired_{Z.model_tag(a.model)}.jsonl"
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    for r in recs:
        r["label"] = Z.parse("plain", r["raw"])["label"]
    CL = Z.CLASSES
    ok = np.array([r["label"] == r["gt"] for r in recs])
    parsed = np.array([r["label"] in CL for r in recs])
    consistent = np.array([r["label"] == r["chosen"] for r in recs])
    nat = np.array([r["native"] == r["gt"] for r in recs])
    L = ["# Readout repair applied during generation", "", f"{len(recs)} test crops; model {Z.model_tag(a.model)}.", "",
         "| Measure | Value |", "| --- | --- |",
         f"| Accuracy of the generated text | {ok.mean():.1%} |",
         f"| Generated text parses to one of the 6 classes | {parsed.mean():.1%} |",
         f"| Completion matches the repaired first-token choice | {consistent.mean():.1%} |",
         f"| Model's own forced choice at the first token (no repair) | {nat.mean():.1%} |", "",
         "## Recall per class (generated text)", "", "| Class | n | Recall |", "| --- | --- | --- |"]
    for c in CL:
        m = np.array([r["gt"] == c for r in recs])
        L.append(f"| {c} | {m.sum()} | {ok[m].mean():.0%} |")
    L += ["", "Examples of generated answers: " + "; ".join(f"'{r['raw'].strip()}'" for r in recs[:12]) + ".",
          "Most frequent generated strings: " + ", ".join(f"'{s}' {n}" for s, n in Counter(r["raw"].strip() for r in recs).most_common(8)) + "."]
    (out / "deploy_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("run", "score"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--repair", help="repair.npz from Step 17 (run)")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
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
    Z = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    run(a, Z) if a.action == "run" else score(a, Z)


if __name__ == "__main__":
    main()
