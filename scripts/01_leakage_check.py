#!/usr/bin/env python
"""
FIDES - Step 01: SeaShips7000 split-leakage check
=================================================

Question this script answers:
    Do the official SeaShips7000 test images (and ship crops) have near-duplicates
    in the official train/trainval split? If yes, reported accuracy on SeaShips is
    partly memorisation, and FIDES must also report on a leakage-free split.

What it does:
    1. Finds the Pascal VOC root (extracts the .zip in --data if not yet extracted).
    2. Reads ImageSets/Main/{train,val,trainval,test}.txt and Annotations/*.xml.
    3. Crops every ship box (5% padding) and saves crops to --crops (reused later).
    4. Embeds every crop and every full frame with DINOv2 (L2-normalised CLS).
    5. For each test item, finds its nearest neighbour in trainval (and val vs train).
    6. Writes: summary.json, per-item nearest-neighbour CSVs, similarity histograms,
       a montage of pairs at several similarity levels (to calibrate the threshold
       by eye), and the embeddings (.npy) for the next step (group-aware split).

Usage (Windows, from D:\\FIDES):
    python scripts\\01_leakage_check.py --data D:\\FIDES\\data\\SeaShips7000 --out D:\\FIDES\\outputs\\leakage --crops D:\\FIDES\\data\\crops
    # parse-only sanity check, no GPU / no model download:
    python scripts\\01_leakage_check.py --data D:\\FIDES\\data\\SeaShips7000 --out D:\\FIDES\\outputs\\leakage --crops D:\\FIDES\\data\\crops --dry-run

Requirements:
    pip install torch --index-url https://download.pytorch.org/whl/cu121
    pip install transformers pillow numpy matplotlib tqdm
    (DINOv2-base is downloaded once from Hugging Face, ~350 MB.)
"""
import argparse
import csv
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    def tqdm(x, **kw):
        return x

SPLITS = ("train", "val", "trainval", "test")
THRESHOLDS = (0.80, 0.85, 0.90, 0.95, 0.98)
MONTAGE_BANDS = (0.99, 0.95, 0.90, 0.85, 0.80, 0.70)


# --------------------------------------------------------------------------- #
# Dataset discovery and parsing
# --------------------------------------------------------------------------- #
def find_voc_root(data_dir: Path):
    for jp in data_dir.rglob("JPEGImages"):
        if jp.is_dir() and (jp.parent / "Annotations").is_dir():
            return jp.parent
    return None


def ensure_extracted(data_dir: Path) -> Path:
    root = find_voc_root(data_dir)
    if root:
        return root
    zips = sorted(data_dir.glob("*.zip"))
    if not zips:
        sys.exit(f"No VOC folder and no .zip found in {data_dir}")
    for z in zips:
        target = data_dir / z.stem
        print(f"Extracting {z.name} -> {target} ...")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(target)
    root = find_voc_root(data_dir)
    if not root:
        sys.exit("Extracted the zip, but found no folder containing JPEGImages + Annotations.")
    return root


def read_split(root: Path, name: str):
    f = root / "ImageSets" / "Main" / f"{name}.txt"
    if not f.exists():
        return None
    return [ln.split()[0] for ln in f.read_text().splitlines() if ln.strip()]


def parse_xml(path: Path):
    r = ET.parse(path).getroot()
    objs = []
    for o in r.findall("object"):
        bb = o.find("bndbox")
        x1, y1, x2, y2 = (int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
        objs.append({
            "cls": (o.findtext("name") or "").strip(),
            "box": (x1, y1, x2, y2),
            "difficult": int(o.findtext("difficult") or 0),
            "truncated": int(o.findtext("truncated") or 0),
        })
    return objs


def numeric_id(s: str):
    m = re.findall(r"\d+", s)
    return int(m[-1]) if m else None


# --------------------------------------------------------------------------- #
# Cropping
# --------------------------------------------------------------------------- #
def build_crops(root: Path, ids, crops_dir: Path, pad=0.05):
    """Crop every box of every image in `ids`. Returns list of crop records."""
    img_index = {p.stem: p for p in (root / "JPEGImages").iterdir()
                 if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    crops_dir.mkdir(parents=True, exist_ok=True)
    records, missing = [], []
    for img_id in tqdm(ids, desc="Cropping"):
        xml = root / "Annotations" / f"{img_id}.xml"
        if img_id not in img_index or not xml.exists():
            missing.append(img_id)
            continue
        objs = parse_xml(xml)
        need = [k for k in range(len(objs)) if not (crops_dir / f"{img_id}_{k}.jpg").exists()]
        im = Image.open(img_index[img_id]).convert("RGB") if need else None
        W, H = im.size if im else (None, None)
        for k, o in enumerate(objs):
            out = crops_dir / f"{img_id}_{k}.jpg"
            x1, y1, x2, y2 = o["box"]
            if im is not None and k in need:
                pw, ph = int((x2 - x1) * pad), int((y2 - y1) * pad)
                c = im.crop((max(0, x1 - pw), max(0, y1 - ph), min(W, x2 + pw), min(H, y2 + ph)))
                c.save(out, quality=95)
            records.append({
                "crop_id": f"{img_id}_{k}", "img_id": img_id, "cls": o["cls"],
                "w": x2 - x1, "h": y2 - y1, "area": (x2 - x1) * (y2 - y1),
                "difficult": o["difficult"], "truncated": o["truncated"],
                "crop_path": str(out), "img_path": str(img_index[img_id]),
            })
    return records, missing, img_index


# --------------------------------------------------------------------------- #
# Embedding (DINOv2)
# --------------------------------------------------------------------------- #
def letterbox(im: Image.Image, size: int):
    w, h = im.size
    s = size / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), (124, 116, 104))
    canvas.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2))
    return canvas


def embed(paths, model_name, device, bs, mode):
    """mode='crop' -> letterbox to 224x224; mode='frame' -> resize to 392x224 (keeps 16:9)."""
    import torch
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(model_name)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()

    feats = []
    for i in tqdm(range(0, len(paths), bs), desc=f"Embedding {mode}s"):
        imgs = []
        for p in paths[i:i + bs]:
            im = Image.open(p).convert("RGB")
            imgs.append(letterbox(im, 224) if mode == "crop" else im.resize((392, 224), Image.BICUBIC))
        x = proc(images=imgs, return_tensors="pt", do_resize=False, do_center_crop=False)["pixel_values"]
        with torch.no_grad():
            out = model(pixel_values=x.to(device, dtype))
        f = torch.nn.functional.normalize(out.pooler_output.float(), dim=-1)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats).astype(np.float32)


# --------------------------------------------------------------------------- #
# Nearest-neighbour analysis
# --------------------------------------------------------------------------- #
def nearest(q: np.ndarray, r: np.ndarray, chunk=2048):
    idx = np.empty(len(q), dtype=np.int64)
    sim = np.empty(len(q), dtype=np.float32)
    for s in range(0, len(q), chunk):
        S = q[s:s + chunk] @ r.T
        idx[s:s + chunk] = S.argmax(1)
        sim[s:s + chunk] = S[np.arange(len(S)), idx[s:s + chunk]]
    return idx, sim


def analyse(q_recs, r_recs, q_emb, r_emb, key):
    """key = 'crop_id' or 'img_id'. Returns (rows, summary)."""
    idx, sim = nearest(q_emb, r_emb)
    rows = []
    for i, (j, s) in enumerate(zip(idx, sim)):
        q, r = q_recs[i], r_recs[j]
        qn, rn = numeric_id(q["img_id"]), numeric_id(r["img_id"])
        rows.append({
            "query": q[key], "query_img": q["img_id"], "query_cls": q.get("cls", ""),
            "nn": r[key], "nn_img": r["img_id"], "nn_cls": r.get("cls", ""),
            "sim": round(float(s), 4),
            "same_cls": int(q.get("cls", "") == r.get("cls", "")) if "cls" in q else "",
            "id_gap": abs(qn - rn) if qn is not None and rn is not None else "",
            "query_path": q.get("crop_path", q.get("img_path")),
            "nn_path": r.get("crop_path", r.get("img_path")),
        })
    summ = {
        "n_query": len(q_recs), "n_ref": len(r_recs),
        "sim_mean": float(sim.mean()), "sim_median": float(np.median(sim)),
        "frac_sim_ge": {f"{t:.2f}": float((sim >= t).mean()) for t in THRESHOLDS},
    }
    gaps = np.array([r["id_gap"] for r in rows if r["id_gap"] != ""], dtype=float)
    if len(gaps):
        summ["id_gap_median"] = float(np.median(gaps))
        summ["frac_id_gap_le_10"] = float((gaps <= 10).mean())
    if key == "crop_id":
        same = np.array([r["same_cls"] for r in rows])
        summ["knn1_class_accuracy"] = float(same.mean())
        per = {}
        for c in sorted({r["query_cls"] for r in rows}):
            m = np.array([r["query_cls"] == c for r in rows])
            per[c] = {"n": int(m.sum()), "knn1_acc": float(same[m].mean()),
                      "frac_sim_ge_0.95": float((sim[m] >= 0.95).mean())}
        summ["per_class"] = per
    return rows, summ, sim


def write_csv(rows, path: Path):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_hist(sims: dict, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for name, s in sims.items():
        ax.hist(s, bins=60, range=(0.3, 1.0), histtype="step", linewidth=1.5, label=name)
    for t in (0.90, 0.95):
        ax.axvline(t, color="grey", linestyle=":", linewidth=1)
    ax.set_xlabel("Cosine similarity to nearest neighbour in reference split")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def montage(rows, path: Path, per_band=4, thumb=(220, 130), seed=0):
    """Pairs closest to each similarity band, for calibrating the duplicate threshold by eye."""
    rng = np.random.default_rng(seed)
    sims = np.array([r["sim"] for r in rows])
    picks = []
    for b in MONTAGE_BANDS:
        order = np.argsort(np.abs(sims - b))[: per_band * 5]
        chosen = rng.choice(order, size=min(per_band, len(order)), replace=False) if len(order) else []
        picks += [(b, rows[i]) for i in chosen]
    tw, th = thumb
    lab = 18
    W, H = 2 * tw + 10, len(picks) * (th + lab + 6)
    canvas = Image.new("RGB", (W, max(H, 1)), "white")
    d = ImageDraw.Draw(canvas)
    y = 0
    for band, r in picks:
        d.text((4, y + 2), f"band~{band:.2f}  sim={r['sim']:.3f}  test {r['query']} ({r['query_cls']})  |  "
                           f"ref {r['nn']} ({r['nn_cls']})", fill="black")
        for k, p in enumerate((r["query_path"], r["nn_path"])):
            im = Image.open(p).convert("RGB")
            im.thumbnail(thumb)
            canvas.paste(im, (k * (tw + 10), y + lab))
        y += th + lab + 6
    canvas.save(path, quality=90)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help=r"e.g. D:\FIDES\data\SeaShips7000")
    ap.add_argument("--out", required=True, type=Path, help=r"e.g. D:\FIDES\outputs\leakage")
    ap.add_argument("--crops", required=True, type=Path, help=r"e.g. D:\FIDES\data\crops")
    ap.add_argument("--model", default="facebook/dinov2-base")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--dry-run", action="store_true", help="parse + crop + split stats only (no model)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    root = ensure_extracted(a.data)
    print(f"VOC root: {root}")

    splits = {s: read_split(root, s) for s in SPLITS}
    for s, v in splits.items():
        print(f"  {s:9s}: {'MISSING' if v is None else len(v)} images")
    if splits["test"] is None:
        sys.exit("test.txt not found in ImageSets/Main")
    if splits["trainval"] is None:
        splits["trainval"] = sorted(set(splits["train"] or []) | set(splits["val"] or []))

    # ---- split sanity ----
    sets = {s: set(v) for s, v in splits.items() if v is not None}
    sanity = {
        "test_overlap_trainval_ids": len(sets["test"] & sets["trainval"]),
        "train_overlap_val_ids": len(sets.get("train", set()) & sets.get("val", set())),
        "trainval_equals_train_union_val":
            sets["trainval"] == (sets.get("train", set()) | sets.get("val", set()))
            if "train" in sets and "val" in sets else None,
    }

    all_ids = sorted(set().union(*sets.values()))
    records, missing, _ = build_crops(root, all_ids, a.crops)
    by_img = {}
    for r in records:
        by_img.setdefault(r["img_id"], []).append(r)

    split_stats = {}
    for s, ids in sets.items():
        recs = [r for i in ids for r in by_img.get(i, [])]
        areas = np.array([r["area"] for r in recs]) if recs else np.array([0])
        split_stats[s] = {
            "images": len(ids), "boxes": len(recs),
            "class_counts": dict(Counter(r["cls"] for r in recs)),
            "box_area_px_p10_p50_p90": [int(np.percentile(areas, q)) for q in (10, 50, 90)],
        }
    summary = {"voc_root": str(root), "sanity": sanity, "missing_images_or_xml": missing[:50],
               "n_missing": len(missing), "split_stats": split_stats}
    print(json.dumps({"sanity": sanity, "n_missing": len(missing)}, indent=2))

    if a.dry_run:
        (a.out / "summary_dryrun.json").write_text(json.dumps(summary, indent=2))
        print(f"Dry run done -> {a.out / 'summary_dryrun.json'}")
        return

    # ---- embeddings ----
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    crop_emb = embed([r["crop_path"] for r in records], a.model, device, a.batch, "crop")
    frame_recs = [{"img_id": i, "img_path": by_img[i][0]["img_path"]} for i in all_ids if i in by_img]
    frame_emb = embed([r["img_path"] for r in frame_recs], a.model, device, max(1, a.batch // 2), "frame")
    np.save(a.out / "crop_embeddings.npy", crop_emb)
    np.save(a.out / "frame_embeddings.npy", frame_emb)
    write_csv([{k: r[k] for k in ("crop_id", "img_id", "cls", "w", "h", "area", "difficult", "truncated")}
               for r in records], a.out / "crop_index.csv")
    write_csv([{"img_id": r["img_id"]} for r in frame_recs], a.out / "frame_index.csv")

    crop_pos = {r["crop_id"]: i for i, r in enumerate(records)}
    frame_pos = {r["img_id"]: i for i, r in enumerate(frame_recs)}

    def subset(ids, level):
        if level == "crop":
            recs = [r for i in ids for r in by_img.get(i, [])]
            return recs, crop_emb[[crop_pos[r["crop_id"]] for r in recs]]
        recs = [frame_recs[frame_pos[i]] for i in ids if i in frame_pos]
        return recs, frame_emb[[frame_pos[r["img_id"]] for r in recs]]

    comparisons = [("test", "trainval")]
    if "train" in sets and "val" in sets:
        comparisons.append(("val", "train"))

    results, crop_sims, frame_sims = {}, {}, {}
    for qs, rs in comparisons:
        tag = f"{qs}_vs_{rs}"
        for level, key, store in (("crop", "crop_id", crop_sims), ("frame", "img_id", frame_sims)):
            qr, qe = subset(sorted(sets[qs]), level)
            rr, re_ = subset(sorted(sets[rs]), level)
            rows, summ, sim = analyse(qr, rr, qe, re_, key)
            write_csv(rows, a.out / f"nn_{level}_{tag}.csv")
            results[f"{level}:{tag}"] = summ
            store[tag] = sim
            if level == "crop" and qs == "test":
                montage(rows, a.out / f"montage_crop_{tag}.jpg")
            if level == "frame" and qs == "test":
                montage(rows, a.out / f"montage_frame_{tag}.jpg", thumb=(320, 180))

    plot_hist(crop_sims, a.out / "hist_crop_nn_similarity.png", "Ship crops: nearest-neighbour similarity")
    plot_hist(frame_sims, a.out / "hist_frame_nn_similarity.png", "Full frames: nearest-neighbour similarity")

    summary["model"] = a.model
    summary["results"] = results
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== Leakage summary ===")
    for k, v in results.items():
        line = f"{k:28s} median sim={v['sim_median']:.3f}  >=0.95: {v['frac_sim_ge']['0.95']:.1%}"
        if "knn1_class_accuracy" in v:
            line += f"  1-NN class acc={v['knn1_class_accuracy']:.1%}"
        if "frac_id_gap_le_10" in v:
            line += f"  NN within 10 IDs={v['frac_id_gap_le_10']:.1%}"
        print(line)
    print(f"\nAll outputs in {a.out}")


if __name__ == "__main__":
    main()
