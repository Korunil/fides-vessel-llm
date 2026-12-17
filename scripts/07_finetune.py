#!/usr/bin/env python
"""
FIDES - Step 07: LoRA fine-tuning of a VLM on the block-based TRAIN split
=========================================================================

Two tasks in one run (same prompts as Step 05, so evaluation is like-for-like):
  plain : every train crop -> its SeaShips class name.
  cue   : train crops with pilot cue annotations -> JSON
          {"label": class, "cues": [cues annotated P], "explanation": templated sentence}
          (only annotated-present cues are used, so targets contain no invented cue).
The test split is never used. Model selection: label accuracy on a val subset.
Output: <out>/best_adapter and <out>/merged (full model, usable by 05_zeroshot_vlm.py --model).

Requirements: transformers >= 4.49, peft (pip install peft); optional bitsandbytes for --4bit.

Usage (from D:\\FIDES):
  python scripts\\07_finetune.py --out D:\\FIDES\\outputs\\ft_qwen3b
  # then evaluate exactly like the zero-shot baseline:
  python scripts\\05_zeroshot_vlm.py run   --mode plain --model D:\\FIDES\\outputs\\ft_qwen3b\\merged --out D:\\FIDES\\outputs\\zeroshot
  python scripts\\05_zeroshot_vlm.py run   --mode cue   --model D:\\FIDES\\outputs\\ft_qwen3b\\merged --out D:\\FIDES\\outputs\\zeroshot
"""
import argparse
import csv
import importlib.util
import json
import random
from pathlib import Path


def load05(scripts_dir):
    spec = importlib.util.spec_from_file_location("zs05", Path(scripts_dir) / "05_zeroshot_vlm.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cue_targets(pilot_dirs, Z):
    """crop_id -> list of cue IDs annotated P (only cues present in the FIDES vocabulary)."""
    out = {}
    for d in pilot_dirs:
        d = Path(d)
        key = {r.get("pilot_id") or r.get("ann_id"): r["crop_id"]
               for r in csv.DictReader(open(d / ("pilot_key.csv" if (d / "pilot_key.csv").exists() else "key.csv"),
                                            encoding="utf-8"))}
        fn = next((p for p in (d / "pilot_cues_filled.csv", d / "cues_filled.csv", d / "pilot_cues.csv")
                   if p.exists()), None)
        if fn is None:
            print(f"  no cue file in {d}; skipped")
            continue
        n_used = 0
        for r in csv.DictReader(open(fn, encoding="utf-8-sig")):
            pid = r.get("pilot_id") or r.get("ann_id")
            vals = [(r.get(c) or "").strip().upper() for c in Z.CUES if c in r]
            if not vals or not all(v in ("P", "A", "N") for v in vals):
                continue  # unfilled or incomplete row: not used
            n_used += 1
            cues = [c for c in Z.CUES if (r.get(c) or "").strip().upper() == "P"]
            out[key[pid]] = cues
        print(f"  cue annotations from {fn}: {n_used} rows used")
    return out


def explanation(label, cues, Z):
    if not cues:
        return f"No distinctive cargo or fishing features are visible; overall form suggests a {label}."
    return "Visible: " + "; ".join(Z.CUES[c] for c in cues) + f". This indicates a {label}."


def build_examples(a, Z):
    split = Path(a.split)
    ids = {s: set((split / f"{s}.txt").read_text().split()) for s in ("train", "val")}
    crops = list(csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")))
    cues = cue_targets(a.pilots, Z)
    train, val = [], []
    for r in crops:
        if r["img_id"] in ids["train"]:
            train.append({"crop_id": r["crop_id"], "prompt": Z.PROMPT_PLAIN, "target": r["cls"]})
            if r["crop_id"] in cues:
                c = cues[r["crop_id"]]
                tgt = json.dumps({"label": r["cls"], "cues": c, "explanation": explanation(r["cls"], c, Z)})
                for _ in range(a.cue_repeat):  # few cue examples: repeat them
                    train.append({"crop_id": r["crop_id"], "prompt": Z.PROMPT_CUE, "target": tgt})
        elif r["img_id"] in ids["val"]:
            val.append(r)
    rng = random.Random(a.seed)
    rng.shuffle(train)
    rng.shuffle(val)
    n_cue = sum(e["prompt"] == Z.PROMPT_CUE for e in train)
    return train, val[: a.val_n], n_cue


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    ap.add_argument("--pilots", nargs="+", default=[r"D:\FIDES\annotations\pilot", r"D:\FIDES\annotations\pilot2"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--cue-repeat", type=int, default=3)
    ap.add_argument("--val-n", type=int, default=150)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="build examples and stop")
    a = ap.parse_args()

    Z = load05(a.scripts)
    train, val, n_cue = build_examples(a, Z)
    print(f"Train examples: {len(train)} ({n_cue} cue-task, {len(train) - n_cue} label-task); val crops: {len(val)}")
    if a.dry_run:
        return

    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLM
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x

    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(a.model)
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dkey = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    kw = {dkey: torch.bfloat16, "device_map": "cuda"}
    if a.four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoVLM.from_pretrained(a.model, **kw)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])  # LLM layers only
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    total = a.epochs * len(train) // a.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * max(0.0, 1 - s / max(1, total)))

    def image(cid):
        im = Image.open(Path(a.crops, f"{cid}.jpg")).convert("RGB")
        im.thumbnail((a.max_side, a.max_side))
        return im

    def encode(ex):
        img = image(ex["crop_id"])
        user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ex["prompt"]}]}]
        full = user + [{"role": "assistant", "content": [{"type": "text", "text": ex["target"]}]}]
        p_txt = proc.apply_chat_template(user, add_generation_prompt=True)
        f_txt = proc.apply_chat_template(full, add_generation_prompt=False)
        n_prompt = proc(text=[p_txt], images=[img], return_tensors="pt")["input_ids"].shape[1]
        inp = proc(text=[f_txt], images=[img], return_tensors="pt")
        labels = inp["input_ids"].clone()
        labels[:, :n_prompt] = -100  # loss on the answer only
        inp["labels"] = labels
        return inp.to("cuda")

    def val_acc():
        model.eval()
        ok = 0
        for r in val:
            img = image(r["crop_id"])
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Z.PROMPT_PLAIN}]}]
            inp = proc(text=[proc.apply_chat_template(msgs, add_generation_prompt=True)], images=[img],
                       return_tensors="pt").to("cuda")
            with torch.no_grad():
                g = model.generate(**inp, max_new_tokens=12, do_sample=False)
            ans = proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            ok += Z.norm_label(ans) == r["cls"]
        model.train()
        return ok / max(1, len(val))

    log = open(out / "train_log.txt", "a", encoding="utf-8")
    best = val_acc()
    print(f"val label accuracy before training: {best:.1%}")
    log.write(f"epoch 0 val_acc {best:.4f}\n")
    model.train()
    step = 0
    for ep in range(1, a.epochs + 1):
        running = 0.0
        for i, ex in enumerate(tqdm(train, desc=f"epoch {ep}")):
            loss = model(**encode(ex)).loss / a.accum
            loss.backward()
            running += loss.item()
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0:
                    log.write(f"epoch {ep} step {step} loss {running / 50:.4f}\n")
                    log.flush()
                    running = 0.0
        acc = val_acc()
        print(f"epoch {ep}: val label accuracy {acc:.1%}")
        log.write(f"epoch {ep} val_acc {acc:.4f}\n")
        log.flush()
        if acc >= best:
            best = acc
            model.save_pretrained(out / "best_adapter")
    log.close()

    # merge best adapter into a full bf16 model for evaluation with 05/06
    from peft import PeftModel
    del model, opt
    torch.cuda.empty_cache()
    base = AutoVLM.from_pretrained(a.model, **{dkey: torch.bfloat16}, device_map="cpu")
    if (out / "best_adapter").exists():
        merged = PeftModel.from_pretrained(base, out / "best_adapter").merge_and_unload()
    else:
        print("No epoch beat the untrained model on val; saving the base model unchanged.")
        merged = base
    merged.save_pretrained(out / "merged")
    proc.save_pretrained(out / "merged")
    print(f"Best val label accuracy {best:.1%}; merged model -> {out / 'merged'}")


if __name__ == "__main__":
    main()
