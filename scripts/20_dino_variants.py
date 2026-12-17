#!/usr/bin/env python
"""
FIDES - Step 20: is the ceiling the encoder? DINOv2 at higher resolution and larger sizes
=========================================================================================
  extract (GPU, torch): embeds every crop of the split files with each variant (size:resolution), letterboxed
          to a square, ImageNet normalisation; keeps the CLS token and the mean of the patch tokens.
  probe   (CPU, numpy): the same linear probe as Steps 02/08 for every variant and pooling; scores on the FULL
          test split (fair comparison), the 600-crop sample, and - as a secondary column only - the hard crops
          of Step 19 (selected because the current models fail them, so any other model tends to look better
          there: regression to the mean). McNemar against base:224 CLS on the full test split.
          Also writes each variant as an array aligned to crop_index.csv for Step 19 (--dino).
Usage (from D:\\FIDES):
  python scripts\\20_dino_variants.py extract --out D:\\FIDES\\outputs\\dino_variants
  python scripts\\20_dino_variants.py probe   --out D:\\FIDES\\outputs\\dino_variants ^
         --hard D:\\FIDES\\outputs\\readout_qwen3vl2b\\complex\\hard_crops.csv
"""
import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def crops_in_splits(a):
    ids = set()
    for s in ("train", "val", "test"):
        ids |= set(Path(a.split, f"{s}.txt").read_text().split())
    return [r for r in csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")) if r["img_id"] in ids]


def extract(a):
    import torch
    from PIL import Image
    from transformers import AutoModel
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x
    rows = crops_in_splits(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    for v in a.variants:
        size, res = v.split(":")
        res = int(res)
        f = out / f"{size}_{res}.npz"
        if f.exists():
            print(f"{f} exists, skipped")
            continue
        model = AutoModel.from_pretrained(f"facebook/dinov2-{size}", dtype=torch.float16).to(a.device).eval()
        cls_, mp_ = [], []

        def letterbox(p):
            im = Image.open(Path(a.crops, f"{p}.jpg")).convert("RGB")
            im.thumbnail((res, res))
            canvas = Image.new("RGB", (res, res), (124, 116, 104))
            canvas.paste(im, ((res - im.width) // 2, (res - im.height) // 2))
            return torch.from_numpy(np.asarray(canvas)).permute(2, 0, 1).float() / 255.0

        bs = a.batch if size != "giant" else max(4, a.batch // 4)
        for i in tqdm(range(0, len(rows), bs), desc=v):
            x = torch.stack([letterbox(r["crop_id"]) for r in rows[i:i + bs]])
            x = ((x - mean) / std).to(a.device, torch.float16)
            with torch.no_grad():
                h = model(pixel_values=x).last_hidden_state.float()
            cls_.append(h[:, 0].cpu().numpy())
            mp_.append(h[:, 1:].mean(1).cpu().numpy())
        np.savez(f, crop_id=np.array([r["crop_id"] for r in rows]), cls=np.concatenate(cls_).astype(np.float16),
                 mean=np.concatenate(mp_).astype(np.float16))
        del model
        torch.cuda.empty_cache()


def probe(a):
    B = load(Path(a.scripts) / "08_compare_baseline.py", "cmp08")
    Z = load(Path(a.scripts) / "05_zeroshot_vlm.py", "zs05")
    crops = list(csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")))
    row = {r["crop_id"]: i for i, r in enumerate(crops)}
    split = {}
    for s in ("train", "val", "test"):
        for i in Path(a.split, f"{s}.txt").read_text().split():
            split[i] = s
    so = np.array([split.get(r["img_id"], "") for r in crops])
    classes = sorted({r["cls"] for r in crops})
    y = np.array([classes.index(r["cls"]) for r in crops])
    K = len(classes)
    te = so == "test"
    s600 = np.zeros(len(crops), bool)
    s600[[row[r["crop_id"]] for r in Z.load_items(a)]] = True
    hard = np.zeros(len(crops), bool)
    if a.hard and Path(a.hard).exists():
        hard[[row[r["crop_id"]] for r in csv.DictReader(open(a.hard, encoding="utf-8"))]] = True
    res, preds = [], {}
    for f in sorted(Path(a.out).glob("*_*.npz")):
        d = np.load(f)
        idx = np.array([row[c] for c in d["crop_id"]])
        for pool in ("cls", "cls+mean"):
            X = np.zeros((len(crops), d["cls"].shape[1] * (2 if pool == "cls+mean" else 1)), np.float32)
            V = d["cls"].astype(np.float32) if pool == "cls" else np.hstack([d["cls"], d["mean"]]).astype(np.float32)
            X[idx] = V
            X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
            have = np.zeros(len(crops), bool)
            have[idx] = True
            P, wd = B.probe_proba(X, y, np.where(have, so, ""), K, a.probe_seed)
            p = P.argmax(1)
            name = f"{f.stem.replace('_', ':')} {pool}"
            preds[name] = p
            res.append((name, X.shape[1], (p[te] == y[te]).mean(), B.macro_f1(y[te], p[te], K), (p[s600] == y[s600]).mean(),
                        (p[hard] == y[hard]).mean() if hard.any() else float("nan"), wd))
            np.save(Path(a.out) / f"emb_{f.stem}_{pool.replace('+', '_')}.npy", X.astype(np.float16))
            print(f"  {name}: test {res[-1][2]:.1%}")
    ref = "base:224 cls"
    L = ["# DINOv2 variants: resolution, size, pooling", "",
         f"Same linear probe as Steps 02/08 (train split, weight decay on val). Full test split {te.sum()} crops; "
         f"600-crop sample; hard crops of Step 19 ({hard.sum()}) shown as a SECONDARY column only (selected for failing "
         "the current models, so they favour any other model).", "",
         "| Variant | Dims | Test accuracy | Macro-F1 | 600-crop | Hard crops | McNemar vs base:224 cls (only variant / only ref, p) |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, dims, acc, f1, a6, ah, wd in res:
        mc = "-"
        if ref in preds and name != ref:
            pa, pb = preds[name] == y, preds[ref] == y
            b_, c_ = int((pa & ~pb & te).sum()), int((pb & ~pa & te).sum())
            mc = f"{b_} / {c_}, p = {B.mcnemar_exact(b_, c_):.2g}"
        L.append(f"| {name} | {dims} | {acc:.1%} | {f1:.3f} | {a6:.1%} | {ah:.1%} | {mc} |")
    L += ["", "Arrays aligned to crop_index.csv (for Step 19 --dino): emb_<variant>_<pool>.npy in this folder."]
    (Path(a.out) / "dino_variants_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("extract", "probe"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="+", default=["base:224", "base:448", "large:224", "large:448", "giant:224"])
    ap.add_argument("--hard")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-seed", type=int, default=0)
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops")
    ap.add_argument("--scripts", default=r"D:\FIDES\scripts")
    a = ap.parse_args()
    extract(a) if a.action == "extract" else probe(a)


if __name__ == "__main__":
    main()
