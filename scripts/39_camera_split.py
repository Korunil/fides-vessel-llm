#!/usr/bin/env python
"""FIDES - Step 39: camera positions and leave-one-camera-out (LOCO) splits (CPU, minutes).

  cluster  groups the 7,000 frames by camera: k-means on an edge map of the camera-name overlay (bottom-left corner by
           default; --by background uses full-frame DINOv2-base embeddings). Over-splits on purpose (k = 16). Writes
           camera_clusters.csv, cluster_map.csv and one sheet of 40 overlay strips per cluster (overlay_cluster_<k>.jpg).
           Fill in the camera name that the MAJORITY of each sheet shows in cluster_map.csv.
  assign   template matching: the named clusters give one template per camera; every frame is reassigned to the
           best-matching camera (two passes). Writes camera_assigned.csv and per camera a sheet camera_<name>.jpg with
           20 random and the 20 least certain strips, labelled by image id, for a final check.
  split    one split per camera: test = all images of that camera; training and validation = the images of the other
           cameras, EXCEPT every image in a capture block (groups.csv) that also contains a test image, so that no
           frame captured within 60 s of a test frame (by any camera) is used for training. Remaining blocks are
           assigned to training and validation (about half each) with a greedy class balance.
           Writes <out>/hold_cam<k>/{train,val,trainval,test}.txt and loco_summary.json.

Then run Step 22 with --split <out>/hold_cam<k> for every camera, and Step 29 'pooled' with --runs on those folders to
compare every vessel with itself on the block splits.

Usage (from D:\\FIDES):
  python scripts\\39_camera_split.py cluster --k 16 --out D:\\FIDES\\outputs\\cameras
  (fill in cluster_map.csv)
  python scripts\\39_camera_split.py assign --out D:\\FIDES\\outputs\\cameras ^
      --clusters D:\\FIDES\\outputs\\cameras\\camera_clusters.csv --map D:\\FIDES\\outputs\\cameras\\cluster_map.csv
  (check camera_<name>.jpg)
  python scripts\\39_camera_split.py split --clusters D:\\FIDES\\outputs\\cameras\\camera_assigned.csv ^
      --out D:\\FIDES\\data\\splits_loco
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def voc_root(data):
    """Folder holding JPEGImages and Annotations under --data (the release extracts into a subfolder)."""
    d = Path(data)
    if (d / "JPEGImages").is_dir():
        return d
    for p in d.rglob("JPEGImages"):
        if p.is_dir() and (p.parent / "Annotations").is_dir():
            return p.parent
    raise SystemExit(f"no JPEGImages/Annotations folder under {d}")


def kmeans(X, k, seed=0, iters=100):
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):                                       # k-means++ seeding (cosine distance)
        d = np.min(1 - X @ np.array(C).T, axis=1).clip(0)
        C.append(X[rng.choice(len(X), p=d / d.sum())])
    C = np.array(C)
    for _ in range(iters):
        lab = (X @ C.T).argmax(1)
        Cn = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        Cn /= np.linalg.norm(Cn, axis=1, keepdims=True) + 1e-9
        if np.allclose(Cn, C):
            break
        C = Cn
    lab = (X @ C.T).argmax(1)
    inertia = float((1 - (X * C[lab]).sum(1)).sum())
    return lab, inertia


def overlay_features(root, ids, box, cache=None):
    """Edge map of the camera-name overlay in a fixed corner region of every frame (24 x 240 after resizing).
    The overlay text has a black outline around white letters, so edges are robust to the background brightness."""
    if cache and Path(cache).exists():
        return np.load(cache)
    x0, y0, x1, y1 = box
    F = []
    for n, i in enumerate(ids):
        im = Image.open(root / "JPEGImages" / f"{i}.jpg")
        im.draft("L", (im.width // 2, im.height // 2))
        im = im.convert("L")
        W, H = im.size
        r = np.asarray(im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H))).resize((240, 24)), np.float32)
        g = np.abs(np.diff(r, axis=1, append=r[:, -1:])) + np.abs(np.diff(r, axis=0, append=r[-1:, :]))
        F.append(g)
        if n % 1000 == 999:
            print(f"  {n + 1} frames")
    F = np.array(F, np.float32)
    if cache:
        np.save(cache, F)
    return F


def shifted_corr(F, T, dx=3, dy=1):
    """Max over small shifts of the cosine similarity between each feature map in F and the template T."""
    Fn = F / (np.linalg.norm(F.reshape(len(F), -1), axis=1)[:, None, None] + 1e-6)
    best = np.full(len(F), -1.0)
    for sy in range(-dy, dy + 1):
        for sx in range(-dx, dx + 1):
            Ts = np.roll(np.roll(T, sy, 0), sx, 1)
            Ts = Ts / (np.linalg.norm(Ts) + 1e-6)
            best = np.maximum(best, (Fn * Ts).sum((1, 2)))
    return best


def labelled(st, text, bar=230):
    """Strip with a white label bar on its right (large black text): image id, camera, score."""
    from PIL import ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=max(14, st.height // 2))
    except TypeError:
        font = ImageFont.load_default()
    out = Image.new("RGB", (st.width + bar, st.height), "white")
    out.paste(st, (0, 0))
    ImageDraw.Draw(out).text((st.width + 6, 2), text, fill=(0, 0, 0), font=font)
    return out


def strip(root, img_id, box, width=560):
    im = Image.open(root / "JPEGImages" / f"{img_id}.jpg").convert("RGB")
    W, H = im.size
    x0, y0, x1, y1 = box
    r = im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))
    return r.resize((width, max(1, round(width * r.height / r.width))))


def cluster(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = voc_root(a.data)
    ids = [r["img_id"] for r in csv.DictReader(open(Path(a.leak, "frame_index.csv"), encoding="utf-8"))]
    box = tuple(float(v) for v in a.overlay_box.split(","))
    if a.by == "overlay":
        print(f"reading the overlay region {box} of {len(ids)} frames ...")
        X = overlay_features(root, ids, box, out / "overlay_features.npy").reshape(len(ids), -1).astype(np.float64)
        title = f"k-means on the camera-name overlay (region {box}, edge map)"
    else:
        X = np.load(Path(a.leak, "frame_embeddings.npy")).astype(np.float64)
        title = "k-means on full-frame DINOv2-base embeddings"
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    L = [f"# Camera clusters ({title})", "", "| k | inertia |", "| --- | --- |"]
    for k in range(max(2, a.k - 4), a.k + 5):
        L.append(f"| {k} | {kmeans(X, k, a.seed)[1]:.1f} |")
    lab, _ = kmeans(X, a.k, a.seed)
    order = np.argsort([-np.sum(lab == j) for j in range(a.k)])          # cluster 0 = largest
    remap = {int(o): i for i, o in enumerate(order)}
    lab = np.array([remap[int(l)] for l in lab])
    with open(out / "camera_clusters.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["img_id", "camera"])
        for i, l in zip(ids, lab):
            wr.writerow([i, int(l)])
    with open(out / "cluster_map.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["cluster", "images", "camera"])
        for j in range(a.k):
            wr.writerow([j, int((lab == j).sum()), ""])
    crops = list(csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")))
    cam = dict(zip(ids, lab))
    cls = sorted({r["cls"] for r in crops})
    L += ["", f"Chosen k = {a.k}. Images and vessels per cluster:", "",
          "| Cluster | Images | " + " | ".join(cls) + " |", "| --- " * (len(cls) + 2) + "|"]
    for j in range(a.k):
        cc = Counter(r["cls"] for r in crops if cam.get(r["img_id"]) == j)
        L.append(f"| {j} | {int((lab == j).sum())} | " + " | ".join(str(cc[c]) for c in cls) + " |")
    rng = np.random.default_rng(a.seed)
    for j in range(a.k):
        idx = np.where(lab == j)[0]
        if not len(idx):
            continue
        pick = rng.choice(idx, min(40, len(idx)), replace=False)
        sts = [strip(root, ids[i], box) for i in pick]
        sh = max(x.height for x in sts)
        sheet = Image.new("RGB", (560 * 2, sh * 20), "white")
        for n, x in enumerate(sts):
            sheet.paste(x, ((n % 2) * 560, (n // 2) * sh))
        sheet.save(out / f"overlay_cluster_{j}.jpg", quality=90)
    L += ["", "Check overlay_cluster_<k>.jpg (40 random camera-name strips per cluster). Write the camera name of each "
              "cluster in cluster_map.csv (column 'camera'); clusters given the same name are merged, and a cluster "
              "that mixes cameras should be reported before 'split'."]
    (out / "camera_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def assign(a):
    """Template matching: every cluster named in cluster_map.csv contributes its frames to the template (mean edge map)
    of that camera; every frame is then given the camera whose template matches best (cosine similarity, small
    shifts allowed), twice. Writes camera_assigned.csv (camera, score, margin to the second best) and per camera a
    sheet camera_<name>.jpg: 20 random strips (left) and the 20 least certain strips (right), labelled by image id."""
    out = Path(a.out)
    root = voc_root(a.data)
    box = tuple(float(v) for v in a.overlay_box.split(","))
    ids = [r["img_id"] for r in csv.DictReader(open(Path(a.leak, "frame_index.csv"), encoding="utf-8"))]
    F = overlay_features(root, ids, box, out / "overlay_features.npy")
    cl = {r["img_id"]: r["camera"] for r in csv.DictReader(open(a.clusters, encoding="utf-8"))}
    names = {r["cluster"]: r["camera"].strip() for r in csv.DictReader(open(a.map, encoding="utf-8"))}
    lab = np.array([names.get(cl[i], "") for i in ids], dtype=object)
    fixed = {}
    if a.extra:                                   # frames named by hand (rare cameras), added as exemplars
        ex = {r["img_id"].strip().zfill(6): r["camera"].strip() for r in csv.DictReader(open(a.extra, encoding="utf-8-sig"))
              if r.get("camera", "").strip()}
        pos = {i: n for n, i in enumerate(ids)}
        for i, c in ex.items():
            if i in pos:
                lab[pos[i]] = c
                fixed[pos[i]] = c
        print(f"{len(ex)} hand-named frames added ({len(set(ex.values()))} cameras)")
    cams = sorted({c for c in lab if c})
    for it in range(2):
        cams = sorted({c for c in lab if c})
        T = {c: F[lab == c].mean(0) for c in cams}
        S = np.stack([shifted_corr(F, T[c]) for c in cams], 1)
        o = np.argsort(-S, 1)
        new = np.array([cams[j] for j in o[:, 0]], dtype=object)
        for n, c in fixed.items():                 # hand-named frames keep their name
            new[n] = c
        print(f"pass {it + 1}: {int((new != lab).sum())} frames changed camera")
        lab = new
    score = S[np.arange(len(ids)), o[:, 0]]
    margin = score - S[np.arange(len(ids)), o[:, 1]]
    with open(out / "camera_assigned.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["img_id", "camera", "score", "margin"])
        for i, c, sc, m in zip(ids, lab, score, margin):
            wr.writerow([i, c, f"{sc:.3f}", f"{m:.3f}"])
    from PIL import ImageDraw
    rng = np.random.default_rng(a.seed)
    L = ["# Cameras by template matching on the overlay", "", "| Camera | Images | Lowest margin | Frames with margin < 0.05 |",
         "| --- | --- | --- | --- |"]
    for c in cams:
        idx = np.where(lab == c)[0]
        if not len(idx):
            continue
        rnd = rng.choice(idx, min(20, len(idx)), replace=False)
        low = idx[np.argsort(score[idx])[:20]]           # least typical frames of this camera
        L.append(f"| {c} | {len(idx)} | {margin[idx].min():.3f} | {int((margin[idx] < 0.05).sum())} |")
        sts = [labelled(strip(root, ids[i], box), f"{ids[i]}  {score[i]:.2f}") for i in list(rnd) + list(low)]
        sh, sw = max(x.height for x in sts), max(x.width for x in sts)
        sheet = Image.new("RGB", (sw * 2 + 20, sh * 20), "white")
        for n in range(len(rnd)):
            sheet.paste(sts[n], (0, n * sh))
        for n in range(len(low)):
            sheet.paste(sts[len(rnd) + n], (sw + 20, n * sh))
        sheet.save(out / f"camera_{c}.jpg", quality=90)
        with open(out / f"camera_{c}_least_typical.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["row", "img_id", "assigned", "score", "true_camera"])
            for n, i in enumerate(low):
                wr.writerow([n + 1, ids[i], c, f"{score[i]:.3f}", ""])
    # frames that match no template well: candidates for cameras without a template yet
    worst = np.argsort(score)[:60]
    sts = [labelled(strip(root, ids[i], box), f"{ids[i]} {lab[i]}", bar=300) for i in worst]
    sh, sw = max(x.height for x in sts), max(x.width for x in sts)
    sheet = Image.new("RGB", (sw * 2 + 20, sh * 30), "white")
    for n, x in enumerate(sts):
        sheet.paste(x, ((n % 2) * (sw + 20), (n // 2) * sh))
    sheet.save(out / "lowest_score.jpg", quality=90)
    L += ["", f"Lowest match scores: {', '.join(f'{v:.2f}' for v in np.sort(score)[:5])} ...; "
              f"frames with score below 0.6: {int((score < 0.6).sum())}. lowest_score.jpg shows the 60 worst-matching "
              "frames (image id, assigned camera, score). Name any camera there that has no template in extra_labels.csv "
              "(columns img_id,camera; a few frames per camera suffice) and rerun 'assign' with --extra."]
    L += ["", "Check camera_<name>.jpg: left = random frames, right = the 20 least typical frames of that camera (lowest "
              "match score; red: image id, score s, margin m to the next camera). A different camera name on the right "
              "means a camera without a template: add 2-3 of its frames to extra_labels.csv and rerun 'assign'. "
              "Correct any wrong row in camera_assigned.csv by hand; then run 'split' with --clusters camera_assigned.csv."]
    (out / "camera_assign_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def export(a):
    """All camera-name strips in one zip (<img_id>.jpg, 360 px wide), to label the cameras elsewhere."""
    import io
    import zipfile
    root = voc_root(a.data)
    box = tuple(float(v) for v in a.overlay_box.split(","))
    ids = [r["img_id"] for r in csv.DictReader(open(Path(a.leak, "frame_index.csv"), encoding="utf-8"))]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    zp = Path(a.out) / "overlay_strips.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        for n, i in enumerate(ids):
            buf = io.BytesIO()
            strip(root, i, box, width=360).convert("L").save(buf, "JPEG", quality=80)
            z.writestr(f"{i}.jpg", buf.getvalue())
            if n % 1000 == 999:
                print(f"  {n + 1} strips")
    print(f"wrote {zp} ({zp.stat().st_size / 1e6:.1f} MB, {len(ids)} strips)")


def split(a):
    out = Path(a.out)
    rows_ = list(csv.DictReader(open(a.clusters, encoding="utf-8")))
    col = "loco_fold" if "loco_fold" in rows_[0] else "camera"     # folds by site where given; 'train_only' never tested
    cam = {r["img_id"].zfill(6): r[col] for r in rows_}
    if a.map:
        names = {r["cluster"]: (r["camera"].strip() or r["cluster"]) for r in csv.DictReader(open(a.map, encoding="utf-8"))}
        cam = {i: names.get(c, c) for i, c in cam.items()}
    seq = {r["img_id"]: r["sequence"] for r in csv.DictReader(open(a.groups, encoding="utf-8"))}
    crops = list(csv.DictReader(open(Path(a.leak, "crop_index.csv"), encoding="utf-8")))
    cls = sorted({r["cls"] for r in crops})
    img_cls = defaultdict(Counter)
    for r in crops:
        img_cls[r["img_id"]][r["cls"]] += 1
    members = defaultdict(list)
    for im, s in seq.items():
        members[s].append(im)
    summary = {}
    rng = np.random.default_rng(a.seed)
    for c in sorted(set(cam.values()) - {"train_only"}, key=str):
        test = sorted(im for im in seq if cam.get(im) == c)
        tb = {seq[im] for im in test}
        excl = sorted(im for s in tb for im in members[s] if cam.get(im) != c)
        rest = [s for s in members if s not in tb]
        rng.shuffle(rest)
        rest.sort(key=lambda s: -len(members[s]))
        cnt = {"train": Counter(), "val": Counter()}
        assign = {"train": [], "val": []}
        for s in rest:
            v = sum((img_cls[im] for im in members[s]), Counter())
            def cost(part):
                tot = 0.0
                for k in cls:
                    t = cnt["train"][k] + cnt["val"][k] + v[k]
                    tot += (cnt[part][k] + v[k] - t / 2) ** 2
                return tot
            part = min(("train", "val"), key=cost)
            assign[part] += members[s]
            cnt[part] += v
        d = out / f"hold_{c.replace('+', '_')}"
        d.mkdir(parents=True, exist_ok=True)
        for nm, lst in (("train", assign["train"]), ("val", assign["val"]), ("trainval", assign["train"] + assign["val"]),
                        ("test", test)):
            (d / f"{nm}.txt").write_text("\n".join(sorted(lst)) + "\n")
        tc = sum((img_cls[im] for im in test), Counter())
        summary[c] = {"test_images": len(test), "excluded_shared_block_images": len(excl),
                              "train_images": len(assign["train"]), "val_images": len(assign["val"]),
                              "test_vessels": dict(tc), "train_vessels": dict(cnt["train"]), "val_vessels": dict(cnt["val"])}
        print(f"camera {c}: test {len(test)} images ({sum(tc.values())} vessels), excluded {len(excl)}, "
              f"train {len(assign['train'])}, val {len(assign['val'])}; test classes {dict(tc)}")
    json.dump(summary, open(out / "loco_summary.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("cluster", "assign", "export", "split"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clusters")
    ap.add_argument("--map", help="assign/split: cluster_map.csv with the camera name of each cluster")
    ap.add_argument("--extra", help="assign: CSV img_id,camera of frames named by hand (cameras without a cluster)")
    ap.add_argument("--by", choices=("overlay", "background"), default="overlay")
    ap.add_argument("--overlay-box", default="0,0.91,0.45,1.0",
                    help="camera-name region as fractions x0,y0,x1,y1 of the frame (default: bottom-left)")
    ap.add_argument("--leak", default=r"D:\FIDES\outputs\leakage")
    ap.add_argument("--data", default=r"D:\FIDES\data\SeaShips7000", help="SeaShips folder (as in Step 01)")
    ap.add_argument("--groups", default=r"D:\FIDES\data\splits_F_t60\groups.csv")
    a = ap.parse_args()
    {"cluster": cluster, "assign": assign, "export": export, "split": split}[a.action](a)


if __name__ == "__main__":
    main()
