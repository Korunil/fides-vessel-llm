#!/usr/bin/env python
"""
FIDES - Step 05: zero-shot vision-language baseline on the block-based test split
=================================================================================

  run   : asks a VLM to identify each test crop. Two prompt variants:
            plain - six class names (+ 'undetermined'); answer = one label
            cue   - class names + the 22-cue FIDES vocabulary; answer = JSON
                    {"label": ..., "cues": [cue IDs], "explanation": one sentence}
          Outputs are appended to <out>/<tag>.jsonl (restartable: done crops are skipped).
  score : reads the JSONL + ground truth and writes <out>/<tag>_report.md
          (pure python; no torch).

  verify: label-free feature check. For each chosen crop (--verify-items: annotated crops, the test
          sample and/or a training sample) and each of the 16 annotated cues, asks one yes/no question without showing any class name, and stores
          P(yes) from the next-token probabilities (no text generation). 'score --mode verify'
          compares P(yes) with the annotation (P vs A; N excluded) -> verify_<tag>_report.md.

Any Hugging Face image-text-to-text model loads (Qwen2.5-VL, Qwen3-VL, Gemma 3, InternVL3-hf,
LLaVA-OneVision-hf, ...); --4bit loads it in 4-bit (bitsandbytes) for 7-8B models on 12 GB.
Default model: Qwen/Qwen2.5-VL-3B-Instruct in bf16 (~8 GB VRAM; Qwen3-VL needs transformers >= 4.57).
Default sample: 100 test crops per class from splits_F_t60 seed 0 (--per-class 0 = all).

Usage (from D:\\FIDES):
  python scripts\\05_zeroshot_vlm.py run   --mode plain --out D:\\FIDES\\outputs\\zeroshot
  python scripts\\05_zeroshot_vlm.py run   --mode cue   --out D:\\FIDES\\outputs\\zeroshot
  python scripts\\05_zeroshot_vlm.py score --mode plain --out D:\\FIDES\\outputs\\zeroshot
  python scripts\\05_zeroshot_vlm.py score --mode cue   --out D:\\FIDES\\outputs\\zeroshot
  python scripts\\05_zeroshot_vlm.py run   --mode verify --model Qwen/Qwen3-VL-4B-Instruct --out D:\\FIDES\\outputs\\zeroshot
  python scripts\\05_zeroshot_vlm.py score --mode verify --model Qwen/Qwen3-VL-4B-Instruct --out D:\\FIDES\\outputs\\zeroshot
"""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ["ore carrier", "bulk cargo carrier", "general cargo ship",
           "container ship", "fishing boat", "passenger ship"]
UNDET = "undetermined"
CUES = {
    "H1": "long parallel mid-body, box-like cargo hull", "H2": "observed freeboard (low or high)",
    "H3": "high bow sheer on a short hull", "H4": "small craft",
    "S1": "accommodation and bridge aft", "S2": "wheelhouse forward or midship on a short hull",
    "S3": "long multi-deck superstructure", "S4": "rows of passenger windows",
    "S5": "several lifeboats or liferafts along the side",
    "G1": "deck cranes (pedestal crane with jib)", "G2": "derricks or masts with booms",
    "G3": "self-unloading boom or conveyor (deployed or stowed)", "G4": "no cargo gear",
    "C1": "containers on board", "C2": "containers stowed in regular bays across the cargo area",
    "C3": "hatch covers fitted", "C4": "open hold (no hatch covers)",
    "L1": "visible bulk cargo heap (sand, coal, ore)", "L2": "break-bulk deck cargo",
    "F1": "fishing gear (gantry, net drum, outriggers, trawl booms)", "F2": "lamp racks",
    "F3": "masts with rigging and flags on a small hull",
}

PROMPT_PLAIN = (
    "This image shows one vessel seen from a coastal surveillance camera.\n"
    "Classify it as exactly one of: " + ", ".join(CLASSES) + ".\n"
    f"If the image does not show enough to decide, answer '{UNDET}'.\n"
    "Answer with the class name only."
)
PROMPT_CUE = (
    "This image shows one vessel seen from a coastal surveillance camera.\n"
    "Classify it as exactly one of: " + ", ".join(CLASSES) + f", or '{UNDET}' if the image does not "
    "show enough to decide.\n"
    "Base your decision only on visible features from this list (cite their IDs):\n"
    + "\n".join(f"{k}: {v}" for k, v in CUES.items()) + "\n"
    "Cite only features you can actually see. Do not use hull colour, names or markings.\n"
    'Answer with JSON only: {"label": "<class>", "cues": ["<ID>", ...], "explanation": "<one sentence>"}'
)


# label-free yes/no questions, worded from the annotators' cue legend (Step 06); no class names
VERIFY_Q = {
    "H1": "Does the hull have a long parallel mid-body, box-like as on a cargo ship?",
    "H2": "Is the freeboard low, i.e. does the hull sit low in the water?",
    "H4": "Is this a small craft, with a short hull compared with other vessels or the shore?",
    "S1": "Are the accommodation and bridge located at the aft (rear) end of the vessel?",
    "S2": "Is the wheelhouse located forward or midship on a short hull?",
    "S3": "Is there a long superstructure with several decks?",
    "S4": "Are there rows of passenger windows along the superstructure?",
    "G3": "Is there a self-unloading boom or conveyor, deployed or stowed? A crane with a jib does not count.",
    "G4": "Is the cargo area visible and free of any cargo gear (no cranes, derricks or booms)?",
    "C1": "Are there containers on board?",
    "C2": "Are containers stowed in regular bays across the cargo area?",
    "C3": "Are hatch covers fitted over the cargo holds?",
    "C4": "Is a cargo hold open, without hatch covers?",
    "L1": "Is a heap of bulk cargo (sand, coal or ore) visible in or above the hold?",
    "F1": "Is fishing gear visible (gantry or A-frame, net drum, outriggers or trawl booms)? Lamp frames do not count.",
    "F2": "Are there lamp racks (rows of large lamps on frames)?",
}
PROMPT_VERIFY = ("This image shows one vessel seen from a coastal surveillance camera.\n"
                 "Question: {q}\nAnswer with yes or no only.")


# ----------------------------------------------------------------------------- data
def read_ann_folder(d):
    """An annotation folder from Step 04 (pilot_key.csv + pilot_cues_filled.csv) or Step 06
    (key.csv + cues_filled.csv). Returns (items, {(crop_id, cue): 'P'|'A'|'N'})."""
    d = Path(d)
    kf = d / "pilot_key.csv" if (d / "pilot_key.csv").exists() else d / "key.csv"
    key = {}
    for r in csv.DictReader(open(kf, encoding="utf-8")):
        key[r.get("pilot_id") or r.get("ann_id")] = r
    items = [{"crop_id": r["crop_id"], "img_id": r["img_id"], "cls": r["cls"]} for r in key.values()]
    ann = {}
    for name in ("pilot_cues_filled.csv", "cues_filled.csv"):
        if (d / name).exists():
            for r in csv.DictReader(open(d / name, encoding="utf-8-sig")):
                rid = r.get("pilot_id") or r.get("ann_id")
                if rid in key:
                    for c in VERIFY_Q:
                        v = (r.get(c) or "").strip().upper()
                        if v in ("P", "A", "N"):
                            ann[(key[rid]["crop_id"], c)] = v
            break
    return items, ann


def load_ann_items(a):
    items = []
    for d in a.ann:
        items += read_ann_folder(d)[0]
    return items


def load_items(a, part="test", per_class=None):
    ids = set(Path(a.split, f"{part}.txt").read_text().split())
    rows = [r for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8"))
            if r["img_id"] in ids]
    per_class = a.per_class if per_class is None else per_class
    if per_class > 0:
        rng = random.Random(a.seed)
        by = defaultdict(list)
        for r in rows:
            by[r["cls"]].append(r)
        rows = []
        for c in CLASSES:
            lst = by[c][:]
            rng.shuffle(lst)
            rows += lst[: per_class]
    return rows


# ----------------------------------------------------------------------------- parsing
SYN = [("bulk cargo carrier", "bulk cargo carrier"), ("bulk carrier", "bulk cargo carrier"),
       ("ore carrier", "ore carrier"), ("general cargo", "general cargo ship"),
       ("container", "container ship"), ("fishing", "fishing boat"), ("passenger", "passenger ship"),
       ("ferry", "passenger ship"), (UNDET, UNDET)]


def norm_label(text):
    t = (text or "").lower()
    hits = [(t.find(k), v) for k, v in SYN if k in t]
    return min(hits)[1] if hits else None   # earliest mention wins


CUE_ID = re.compile(r"\b([HSGCLF][1-5])\b")


def cue_ids(items):
    """Normalise cited cues to IDs: 'h2', 'H2: observed freeboard ...' -> 'H2'."""
    out = []
    for c in items:
        m = CUE_ID.search(str(c).upper())
        if m and m.group(1) not in out:
            out.append(m.group(1))
    return out


def parse(mode, out):
    """Returns label/cues/explanation and json_status: ok | repaired | regex | failed."""
    if mode == "plain":
        return {"label": norm_label(out), "cues": [], "explanation": ""}
    out = out or ""
    i = out.find("{")
    if i >= 0:
        body = out[i:]
        body = body[: body.rfind("}") + 1] if "}" in body else body
        for cand, status in ((body, "ok"), (body + '"}', "repaired"), (body + '"]}', "repaired"),
                             (body + "]}", "repaired"), (body + "}", "repaired")):
            try:
                j = json.loads(cand)
                return {"label": norm_label(str(j.get("label", ""))), "cues": cue_ids(j.get("cues") or []),
                        "explanation": str(j.get("explanation", "")), "json_status": status}
            except json.JSONDecodeError:
                continue
    # field-wise recovery from truncated or malformed JSON
    m_lab = re.search(r'"label"\s*:\s*"([^"]+)"', out)
    m_cue = re.search(r'"cues"\s*:\s*\[([^\]]*)', out)
    if m_lab:
        return {"label": norm_label(m_lab.group(1)),
                "cues": cue_ids(CUE_ID.findall(m_cue.group(1).upper())) if m_cue else [],  # quoted or bare IDs
                "explanation": (re.search(r'"explanation"\s*:\s*"([^"]*)', out) or [None, ""])[1],
                "json_status": "regex"}
    return {"label": norm_label(out), "cues": cue_ids(CUE_ID.findall(out.upper())), "explanation": "",
            "json_status": "failed"}


# ----------------------------------------------------------------------------- run
def model_tag(model):
    """'Qwen/Qwen2.5-VL-3B-Instruct' -> 'Qwen2.5-VL-3B-Instruct'; 'D:\\...\\ft_qwen3b\\merged' -> 'ft_qwen3b_merged'."""
    p = Path(model)
    return f"{p.parent.name}_{p.name}" if p.exists() else model.replace("\\", "/").split("/")[-1]


def tag_of(a):
    return f"{a.mode}_{model_tag(a.model)}" + ("_4bit" if getattr(a, "four_bit", False) else "")


def load_model(a):
    import torch
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLM
    import transformers
    proc = AutoProcessor.from_pretrained(a.model)
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kw = {("dtype" if (major, minor) >= (4, 56) else "torch_dtype"): torch.bfloat16, "device_map": a.device}
    if a.four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16,
                                                       bnb_4bit_use_double_quant=True)
    model = AutoVLM.from_pretrained(a.model, **kw).eval()
    return proc, model


def encode(proc, img, prompt, device="cuda"):
    """Chat-format one image + prompt. First the path used for Qwen2.5-VL so far, then the
    generic path of newer processors (image passed inside the message)."""
    import torch
    try:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True)
        inp = proc(text=[text], images=[img], return_tensors="pt")
    except Exception:
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                       return_dict=True, return_tensors="pt")
    return inp.to(device, dtype=torch.bfloat16)


def yes_no_ids(tok):
    ids = {}
    for key, words in (("yes", ("Yes", "yes", " Yes", " yes", "YES")), ("no", ("No", "no", " No", " no", "NO"))):
        ids[key] = sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})
    if set(ids["yes"]) & set(ids["no"]):
        raise SystemExit("tokenizer maps yes and no to a shared first token; verify mode not usable")
    return ids


def run_verify(a):
    import torch
    from PIL import Image
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{tag_of(a)}.jsonl"
    done = set()
    if path.exists():
        done = {(j["crop_id"], j["cue"]) for j in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip())}
    items, seen = [], set()
    for src in a.verify_items:
        if src == "ann":
            got = load_ann_items(a)
        elif src == "test":
            got = load_items(a, "test")
        else:
            got = load_items(a, "train", a.train_per_class)
        n = 0
        for r in got:
            if r["crop_id"] not in seen:
                seen.add(r["crop_id"])
                items.append({"crop_id": r["crop_id"], "img_id": r["img_id"], "cls": r["cls"]})
                n += 1
        print(f"  {src}: {len(got)} crops ({n} new)")
    items = items[: a.max_crops or None]
    jobs = [(r, c) for r in items for c in VERIFY_Q if (r["crop_id"], c) not in done]
    print(f"{len(done)} questions already done, {len(jobs)} to run -> {path}")
    if not jobs:
        return
    proc, model = load_model(a)
    ids = yes_no_ids(proc.tokenizer)
    cur, img = None, None
    with open(path, "a", encoding="utf-8") as f:
        for r, c in tqdm(jobs, desc=tag_of(a)):
            if r["crop_id"] != cur:
                cur = r["crop_id"]
                img = Image.open(Path(a.crops, f"{cur}.jpg")).convert("RGB")
                img.thumbnail((a.max_side, a.max_side))
            inp = encode(proc, img, PROMPT_VERIFY.format(q=VERIFY_Q[c]), a.device)
            with torch.no_grad():
                logits = model(**inp).logits[0, -1].float()
            pr = torch.softmax(logits, -1)
            py, pn = float(pr[ids["yes"]].sum()), float(pr[ids["no"]].sum())
            f.write(json.dumps({"crop_id": cur, "cue": c, "gt": r["cls"], "p_yes": py / max(py + pn, 1e-12),
                                "mass": py + pn}) + "\n")
            f.flush()


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def score_verify(a):
    out = Path(a.out)
    tag = tag_of(a)
    recs = [json.loads(l) for l in open(out / f"{tag}.jsonl", encoding="utf-8") if l.strip()]
    ann = {}
    for d in a.ann:
        ann.update(read_ann_folder(d)[1])
    test = set(Path(a.split, "test.txt").read_text().split())
    img = {r["crop_id"]: r["img_id"] for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8"))}
    L = [f"# Label-free feature check: {tag}", "",
         f"Questions answered: {len(recs)} on {len({r['crop_id'] for r in recs})} crops; "
         f"annotation folders: {', '.join(map(str, a.ann))}.",
         "AUROC: how well P(yes) separates crops annotated present (P) from absent (A); 0.5 = chance.",
         "Balanced accuracy at P(yes) >= 0.5. N (not visible) crops are excluded and listed separately."]
    for part in ("test", "train/val"):
        sub = [r for r in recs if (r["crop_id"], r["cue"]) in ann and ((img.get(r["crop_id"]) in test) == (part == "test"))]
        if not sub:
            continue
        L += ["", f"## Annotated {part} crops ({len({r['crop_id'] for r in sub})})", "",
              "| Cue | n P | n A | n N | AUROC | Balanced acc. | Mean P(yes) on N | Yes+no mass |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        aucs = []
        for c in VERIFY_Q:
            rs = [r for r in sub if r["cue"] == c]
            pos = [r["p_yes"] for r in rs if ann[(r["crop_id"], c)] == "P"]
            neg = [r["p_yes"] for r in rs if ann[(r["crop_id"], c)] == "A"]
            nv = [r["p_yes"] for r in rs if ann[(r["crop_id"], c)] == "N"]
            au = auroc(pos, neg)
            if pos and neg:
                aucs.append(au)
                ba = 0.5 * (sum(p >= 0.5 for p in pos) / len(pos) + sum(n < 0.5 for n in neg) / len(neg))
                bas = f"{ba:.2f}"
            else:
                bas = "-"
            mass = sum(r["mass"] for r in rs) / max(1, len(rs))
            L.append(f"| {c} | {len(pos)} | {len(neg)} | {len(nv)} | "
                     f"{'-' if au != au else f'{au:.2f}'} | {bas} | "
                     f"{'-' if not nv else f'{sum(nv) / len(nv):.2f}'} | {mass:.2f} |")
        L += ["", f"Mean AUROC over {len(aucs)} cues with both P and A: {sum(aucs) / max(1, len(aucs)):.3f}"]
    L += ["", "Yes+no mass below ~0.5 means the model mostly wanted to answer something else; treat that cue with care."]
    (out / f"{tag}_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def run(a):
    if a.mode == "verify":
        return run_verify(a)
    import torch
    from PIL import Image
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = tag_of(a)
    path = out / f"{tag}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["crop_id"] for l in open(path, encoding="utf-8") if l.strip()}
    items = [r for r in load_items(a) if r["crop_id"] not in done]
    print(f"{len(done)} already done, {len(items)} to run -> {path}")
    if not items:
        return

    proc, model = load_model(a)
    tok = getattr(proc, "tokenizer", proc)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prompt = PROMPT_PLAIN if a.mode == "plain" else PROMPT_CUE
    max_new = 16 if a.mode == "plain" else 320
    with open(path, "a", encoding="utf-8") as f:
        for r in tqdm(items, desc=tag):
            img = Image.open(Path(a.crops, f"{r['crop_id']}.jpg")).convert("RGB")
            img.thumbnail((a.max_side, a.max_side))
            inp = encode(proc, img, prompt, a.device)
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id)
            ans = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            rec = {"crop_id": r["crop_id"], "img_id": r["img_id"], "gt": r["cls"], "raw": ans}
            rec.update(parse(a.mode, ans))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()


# ----------------------------------------------------------------------------- score
def score(a):
    if a.mode == "verify":
        return score_verify(a)
    out = Path(a.out)
    tag = tag_of(a)
    recs = [json.loads(l) for l in open(out / f"{tag}.jsonl", encoding="utf-8") if l.strip()]
    for r in recs:   # re-parse raw answers with the current parser
        r.update(parse(a.mode, r.get("raw", "")))
    n = len(recs)
    lab = lambda r: r["label"] if r["label"] in CLASSES + [UNDET] else "unparsed"
    correct = sum(lab(r) == r["gt"] for r in recs)
    answered = [r for r in recs if lab(r) in CLASSES]
    unparsed = sum(lab(r) == "unparsed" for r in recs)
    f1s, recall = [], {}
    for c in CLASSES:
        tp = sum(lab(r) == c and r["gt"] == c for r in recs)
        fp = sum(lab(r) == c and r["gt"] != c for r in recs)
        fn = sum(lab(r) != c and r["gt"] == c for r in recs)
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * rc / (p + rc) if p + rc else 0.0)
        recall[c] = (rc, tp + fn)
    L = [f"# Zero-shot baseline: {tag}", "",
         f"Test crops: {n} (split {a.split}).", "",
         "| Measure | Value |", "| --- | --- |",
         f"| Accuracy (undetermined/unparsed count as wrong) | {correct / n:.1%} |",
         f"| Macro-F1 (6 classes) | {sum(f1s) / 6:.3f} |",
         f"| Coverage (answered with a class) | {len(answered) / n:.1%} |",
         f"| Accuracy on answered crops | {sum(lab(r) == r['gt'] for r in answered) / max(1, len(answered)):.1%} |",
         f"| Undetermined | {sum(lab(r) == UNDET for r in recs) / n:.1%} |",
         f"| Unparsed answers | {unparsed / n:.1%} |"]
    if a.mode == "cue":
        js = Counter(r.get("json_status", "failed") for r in recs)
        cited = [c for r in answered for c in r.get("cues", [])]
        invalid = sum(c not in CUES for c in cited)
        L += [f"| JSON: valid / repaired / recovered by field / failed | {js['ok'] / n:.0%} / "
              f"{js['repaired'] / n:.0%} / {js['regex'] / n:.0%} / {js['failed'] / n:.0%} |",
              f"| Cues cited per answered crop (mean) | {len(cited) / max(1, len(answered)):.2f} |",
              f"| Invalid cue IDs among citations | {invalid / max(1, len(cited)):.1%} |"]
    L += ["", "## Recall per class", "", "| Class | n | Recall |", "| --- | --- | --- |"]
    L += [f"| {c} | {recall[c][1]} | {recall[c][0]:.1%} |" for c in CLASSES]
    cols = CLASSES + [UNDET, "unparsed"]
    L += ["", "## Confusion (rows = truth, columns = prediction)", "",
          "| truth \\ pred | " + " | ".join(c.split()[0] for c in cols) + " |",
          "|" + " --- |" * (len(cols) + 1)]
    cm = Counter((r["gt"], lab(r)) for r in recs)
    L += [f"| {g} | " + " | ".join(str(cm[(g, p)]) for p in cols) + " |" for g in CLASSES]
    if a.mode == "cue":
        L += ["", "## Most cited cues per predicted class", ""]
        for c in CLASSES:
            cc = Counter(x for r in answered if lab(r) == c for x in r.get("cues", []))
            L.append(f"- {c}: " + ", ".join(f"{k} ({v})" for k, v in cc.most_common(6)))
    (out / f"{tag}_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("run", "score"))
    ap.add_argument("--mode", choices=("plain", "cue", "verify"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--per-class", type=int, default=100, help="test crops per class; 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=448, help="crop resized to fit this square")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--4bit", dest="four_bit", action="store_true", help="load in 4-bit (bitsandbytes)")
    ap.add_argument("--ann", nargs="+", default=[r"D:\FIDES\annotations\test300"],
                    help="verify mode: annotation folders (Step 04 pilots and/or Step 06)")
    ap.add_argument("--verify-items", nargs="+", choices=("ann", "test", "train"), default=["ann"],
                    help="verify mode: crops to ask about: annotated crops, the --per-class test sample, "
                         "and/or --train-per-class crops per class from the training split")
    ap.add_argument("--train-per-class", type=int, default=150)
    ap.add_argument("--max-crops", type=int, default=0, help="verify mode: first N annotated crops only (0 = all)")
    a = ap.parse_args()
    run(a) if a.action == "run" else score(a)
