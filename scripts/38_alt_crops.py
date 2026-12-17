#!/usr/bin/env python
"""FIDES - Step 38: alternative crop folders for two robustness tests (CPU, minutes).

  jitter   imprecise boxes, as a detector would supply: for every crop whose image is in the TEST list of --split,
           each box edge is moved independently by a uniform random amount of up to +-LEVEL of the box width
           (left/right) or height (top/bottom); the crop is then cut with the usual 5% padding. All other crops are
           copied unchanged, so a model trained on the usual crops is tested on jittered test crops.
  context  the target in its surroundings: every crop is cut from a box enlarged by FACTOR around the target
           (clipped to the frame), and the target box is drawn on it, so the model sees which vessel is meant and
           what surrounds it (a proof of concept for the overlap challenge; train, validation and test alike).

The crop file names (<crop_id>.jpg) are those of Step 01, so Steps 11, 16 and 20 run unchanged with --crops pointing
to the new folder (and their own --out), and Step 22 then runs on those features.

Usage (from D:\\FIDES):
  python scripts\\38_alt_crops.py jitter  --level 0.10 --out D:\\FIDES\\data\\crops_jitter10
  python scripts\\38_alt_crops.py jitter  --level 0.20 --out D:\\FIDES\\data\\crops_jitter20
  python scripts\\38_alt_crops.py context --factor 2.0 --out D:\\FIDES\\data\\crops_context2
"""
import argparse
import csv
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PAD = 0.05


def boxes(xml):
    out = []
    for o in ET.parse(xml).getroot().findall("object"):
        b = o.find("bndbox")
        out.append(tuple(int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax")))
    return out


def voc_root(data):
    """Folder holding JPEGImages and Annotations under --data (the release extracts into a subfolder)."""
    d = Path(data)
    if (d / "JPEGImages").is_dir():
        return d
    for p in d.rglob("JPEGImages"):
        if p.is_dir() and (p.parent / "Annotations").is_dir():
            return p.parent
    raise SystemExit(f"no JPEGImages/Annotations folder under {d}")


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("jitter", "context"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", type=float, default=0.10, help="jitter: maximum edge shift, share of box size")
    ap.add_argument("--factor", type=float, default=2.0, help="context: enlargement of the box (2 = twice width and height)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--data", default=r"D:\FIDES\data\SeaShips7000", help="SeaShips folder (as in Step 01)")
    ap.add_argument("--crops", default=r"D:\FIDES\data\crops", help="original crops (copied for unchanged crops)")
    ap.add_argument("--split", default=r"D:\FIDES\data\splits_F_t60\clean\seed0", help="jitter: whose TEST crops")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")))
    test = set(Path(a.split, "test.txt").read_text().split()) if a.mode == "jitter" else set()
    rng = np.random.default_rng(a.seed)
    root = voc_root(a.data)
    by_img = {}
    for r in rows:
        by_img.setdefault(r["img_id"], []).append(r)
    n_changed = 0
    log = []
    for img_id, rs in by_img.items():
        change = a.mode == "context" or img_id in test
        if not change:
            for r in rs:
                dst = out / f"{r['crop_id']}.jpg"
                if not dst.exists():
                    link_or_copy(Path(a.crops, f"{r['crop_id']}.jpg"), dst)
            continue
        im = Image.open(root / "JPEGImages" / f"{img_id}.jpg").convert("RGB")
        W, H = im.size
        bx = boxes(root / "Annotations" / f"{img_id}.xml")
        for r in rs:
            k = int(r["crop_id"].rsplit("_", 1)[1])
            x1, y1, x2, y2 = bx[k]
            w, h = x2 - x1, y2 - y1
            if a.mode == "jitter":
                dx1, dx2 = rng.uniform(-a.level, a.level, 2) * w
                dy1, dy2 = rng.uniform(-a.level, a.level, 2) * h
                nx1, nx2 = sorted((x1 + dx1, x2 + dx2))
                ny1, ny2 = sorted((y1 + dy1, y2 + dy2))
                nx1, ny1 = max(0, nx1), max(0, ny1)
                nx2, ny2 = min(W, max(nx2, nx1 + 4)), min(H, max(ny2, ny1 + 4))
                iou_num = max(0, min(x2, nx2) - max(x1, nx1)) * max(0, min(y2, ny2) - max(y1, ny1))
                iou = iou_num / (w * h + (nx2 - nx1) * (ny2 - ny1) - iou_num)
                pw, ph = (nx2 - nx1) * PAD, (ny2 - ny1) * PAD
                c = im.crop((int(max(0, nx1 - pw)), int(max(0, ny1 - ph)), int(min(W, nx2 + pw)), int(min(H, ny2 + ph))))
                log.append({"crop_id": r["crop_id"], "iou_with_truth": f"{iou:.3f}"})
            else:
                ex, ey = (a.factor - 1) / 2 * w, (a.factor - 1) / 2 * h
                cx1, cy1, cx2, cy2 = int(max(0, x1 - ex)), int(max(0, y1 - ey)), int(min(W, x2 + ex)), int(min(H, y2 + ey))
                c = im.crop((cx1, cy1, cx2, cy2))
                lw = max(2, round(max(c.size) / 150))
                ImageDraw.Draw(c).rectangle((x1 - cx1, y1 - cy1, x2 - cx1 - 1, y2 - cy1 - 1), outline=(255, 0, 0), width=lw)
            c.save(out / f"{r['crop_id']}.jpg", quality=95)
            n_changed += 1
    if log:
        with open(out / "jitter_log.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=["crop_id", "iou_with_truth"])
            wr.writeheader()
            wr.writerows(log)
        iou = np.array([float(x["iou_with_truth"]) for x in log])
        print(f"jittered {n_changed} test crops; IoU with the true box: median {np.median(iou):.3f}, "
              f"10th percentile {np.percentile(iou, 10):.3f}, below 0.5: {np.mean(iou < 0.5):.1%}")
    else:
        print(f"wrote {n_changed} context crops (factor {a.factor})")
    print(f"crops in {out}: {len(list(out.glob('*.jpg')))}")


if __name__ == "__main__":
    main()
