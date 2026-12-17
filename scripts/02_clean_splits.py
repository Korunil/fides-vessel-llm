#!/usr/bin/env python
"""
FIDES - Step 02: Leakage-free SeaShips7000 splits + verification
================================================================

Uses the embeddings saved by Step 01 (no re-embedding, no internet).

1. Rebuilds video clips ("sequences"): frames are sorted by image number and
   adjacent frames (within --window IDs) are linked if
       full-frame similarity >= --tau-frame   OR
       best same-class ship-crop similarity >= --tau-crop
   Linked frames form one sequence (union-find).
   Principle: when unsure, MERGE. Over-merging only makes the split stricter;
   under-merging leaks.

2. Builds identity groups for the identity split: sequences are merged when a
   ship crop in one and a same-class crop in another are MUTUAL nearest
   neighbours with similarity >= --tau-id (approximate ship identity).
   The script warns if this produces a giant component.

3. Assigns whole groups to train / val / test with the official ratios
   (25 / 25 / 50 % of images), balancing class proportions, for several seeds:
       SeaShips-Clean  = sequence-disjoint
       SeaShips-Identity = identity-disjoint (approximate)

4. Verifies every split (official, clean, identity):
       - 1-NN class accuracy (frozen DINOv2, no training)
       - share of test crops with a train crop at sim >= 0.95
       - share of test crops whose nearest train crop is within 10 image IDs
       - linear probe on frozen embeddings: accuracy, macro-F1, per-class recall

Usage (from D:\\FIDES):
    python scripts\\02_clean_splits.py --leak D:\\FIDES\\outputs\\leakage --out D:\\FIDES\\data\\splits

Outputs in --out:
    clean\\seedK\\{train,val,trainval,test}.txt, identity\\seedK\\...   (VOC-style image-ID lists)
    groups.csv               image -> sequence, identity group, split per seed
    link_diagnostics.png     similarity of adjacent frames (check threshold choice)
    results_per_seed.csv     every metric, every split, every seed
    summary_02.json          aggregated mean +- std, and the main table
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# Windows OpenMP note: this script deliberately does NOT use torch. In the conda
# env, numpy (MKL -> libiomp5md.dll) and torch (libomp.dll) ship different OpenMP
# runtimes; whichever runs its first parallel op second crashes (OMP Error #15).
# Everything here, including the linear probe, is pure numpy.
import numpy as np

RATIOS = {"train": 0.25, "val": 0.25, "test": 0.50}


# --------------------------------------------------------------------------- #
def numeric_id(s):
    m = re.findall(r"\d+", s)
    return int(m[-1]) if m else -1


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(rows, p):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra

    def labels(self):
        roots, out = {}, []
        for i in range(len(self.p)):
            r = self.find(i)
            out.append(roots.setdefault(r, len(roots)))
        return np.array(out)


# --------------------------------------------------------------------------- #
# 1. Sequences
# --------------------------------------------------------------------------- #
def build_sequences(frame_ids, F, crops_by_img, C, cls, window, tau_frame, tau_crop, times=None, time_gap=0):
    """Similarity links between index-adjacent frames, plus (optional) time links:
    frames whose burned-in capture times lie within `time_gap` seconds of each other
    are joined, whatever their image index or camera. Links are only ever added."""
    order = sorted(range(len(frame_ids)), key=lambda i: numeric_id(frame_ids[i]))
    uf = UnionFind(len(frame_ids))
    diag = {"adjacent_frame_sim": [], "adjacent_best_crop_sim": [], "time_links": 0}
    for a_pos, a in enumerate(order):
        na = numeric_id(frame_ids[a])
        for step, b in enumerate(order[a_pos + 1: a_pos + 1 + window]):
            if numeric_id(frame_ids[b]) - na > window:
                break
            fs = float(F[a] @ F[b])
            cs = -1.0
            ca, cb = crops_by_img[frame_ids[a]], crops_by_img[frame_ids[b]]
            if ca and cb:
                S = C[ca] @ C[cb].T
                same = np.array([[cls[i] == cls[j] for j in cb] for i in ca])
                if same.any():
                    cs = float(S[same].max())
            if step == 0:
                diag["adjacent_frame_sim"].append(fs)
                diag["adjacent_best_crop_sim"].append(cs)
            if fs >= tau_frame or cs >= tau_crop:
                uf.union(a, b)
    if times and time_gap > 0:
        timed = sorted((t, i) for i, t in enumerate(times) if t is not None)
        for (t0, i0), (t1, i1) in zip(timed, timed[1:]):
            if t1 - t0 <= time_gap:   # consecutive in time => chains into capture sessions
                if uf.find(i0) != uf.find(i1):
                    diag["time_links"] += 1
                uf.union(i0, i1)
    return uf.labels(), diag


# --------------------------------------------------------------------------- #
# 2. Identity groups (mutual NN across sequences, same class)
# --------------------------------------------------------------------------- #
def build_identity_groups(seq_of_img, crop_img, cls, C, tau_id, chunk=2048):
    crop_seq = np.array([seq_of_img[i] for i in crop_img])
    n = len(C)
    nn = np.full(n, -1)
    nn_sim = np.full(n, -1.0, dtype=np.float32)
    cls_arr = np.array(cls)
    for s in range(0, n, chunk):
        S = C[s:s + chunk] @ C.T
        rows = np.arange(s, min(s + chunk, n))
        mask = (crop_seq[rows][:, None] == crop_seq[None, :]) | (cls_arr[rows][:, None] != cls_arr[None, :])
        S[mask] = -1.0
        nn[rows] = S.argmax(1)
        nn_sim[rows] = S[np.arange(len(rows)), nn[rows]]
    n_seq = crop_seq.max() + 1
    uf = UnionFind(n_seq)
    links = 0
    for i in range(n):
        j = nn[i]
        if j >= 0 and nn[j] == i and nn_sim[i] >= tau_id:
            uf.union(crop_seq[i], crop_seq[j])
            links += 1
    return uf.labels(), links // 2


# --------------------------------------------------------------------------- #
# 3. Group-aware, class-balanced assignment
# --------------------------------------------------------------------------- #
def group_matrix(group_of_img, img_cls_counts, classes):
    """Rows = groups, cols = crops per class + n images (last col)."""
    groups = sorted(set(group_of_img.values()))
    gi = {g: i for i, g in enumerate(groups)}
    G = np.zeros((len(groups), len(classes) + 1))
    for img, g in group_of_img.items():
        G[gi[g], :-1] += img_cls_counts[img]
        G[gi[g], -1] += 1
    return groups, gi, G


def balance_diagnostics(G, classes):
    """Largest single group's share of each class: if a share exceeds a split's
    ratio, that class cannot be balanced by ANY assignment (indivisible group)."""
    tot = np.maximum(G.sum(0), 1)
    share = G.max(0) / tot
    names = list(classes) + ["(images)"]
    return {n: round(float(s), 4) for n, s in zip(names, share)}


def _objective(cur, target):
    rel = np.abs(cur / np.maximum(target, 1) - 1)
    return rel.max(), float((rel ** 2).sum())


def assign_groups(group_of_img, img_cls_counts, classes, seed, n_trials=30, n_refine=5, max_passes=40):
    """Greedy class-balanced assignment of whole groups, then local search
    (move single groups between splits) minimising the worst relative error
    over all (split, class) cells, tie-break on sum of squared errors."""
    groups, gi, G = group_matrix(group_of_img, img_cls_counts, classes)
    splits = list(RATIOS)
    ratios = np.array([RATIOS[s] for s in splits])
    target = ratios[:, None] * G.sum(0)[None, :]
    rng = np.random.default_rng(seed)

    # --- greedy starts ---
    starts = []
    for _ in range(n_trials):
        order = rng.permutation(len(groups))
        order = order[np.argsort(-G[order, -1], kind="stable")]  # big groups first
        cur = np.zeros_like(target)
        a = np.empty(len(groups), dtype=int)
        for g in order:
            v = G[g]
            # 1st criterion: least overflow beyond target (so a giant group goes to
            # the split with room for it, usually test); 2nd: largest remaining need.
            overflow = (np.maximum(0, cur + v - target) / np.maximum(target, 1)).sum(1)
            need = ((target - cur) / np.maximum(target, 1) * v).sum(1) / max(v.sum(), 1)
            cand = np.flatnonzero(np.isclose(overflow, overflow.min()))
            k = int(cand[need[cand].argmax()]) if len(cand) > 1 else int(cand[0])
            a[g] = k
            cur[k] += v
        starts.append((_objective(cur, target), a, cur))
    starts.sort(key=lambda t: t[0])

    # --- local search on the best starts ---
    best = None
    for obj, a, cur in starts[:n_refine]:
        a, cur = a.copy(), cur.copy()
        for _ in range(max_passes):
            improved = False
            for g in rng.permutation(len(groups)):
                s0, v = a[g], G[g]
                for s1 in range(len(splits)):
                    if s1 == s0:
                        continue
                    cur[s0] -= v
                    cur[s1] += v
                    new = _objective(cur, target)
                    if new < obj:
                        obj, a[g], s0, improved = new, s1, s1, True
                    else:
                        cur[s1] -= v
                        cur[s0] += v
            if not improved:
                break
        if best is None or obj < best[0]:
            best = (obj, a.copy(), cur.copy())

    obj, a, cur = best
    rel = cur / np.maximum(target, 1) - 1
    i, j = np.unravel_index(np.abs(rel).argmax(), rel.shape)
    names = list(classes) + ["(images)"]
    worst = f"{splits[i]}/{names[j]} {rel[i, j]:+.1%}"
    counts = {s: {n: int(cur[k, c]) for c, n in enumerate(names)} for k, s in enumerate(splits)}
    img_split = {img: splits[a[gi[g]]] for img, g in group_of_img.items()}
    return img_split, float(obj[0]), worst, counts


# --------------------------------------------------------------------------- #
# 4. Verification
# --------------------------------------------------------------------------- #
def time_metrics(crop_img, img_split, tsec):
    """For each test instance with a readable capture time: seconds to the nearest
    train/val frame with a readable time (any camera)."""
    if not tsec:
        return {}
    ref = np.array(sorted(t for i, t in tsec.items() if img_split.get(i) in ("train", "val")))
    q = [tsec[i] for i in crop_img if img_split.get(i) == "test" and i in tsec]
    n_test = sum(1 for i in crop_img if img_split.get(i) == "test")
    if len(ref) == 0 or not q:
        return {}
    q = np.array(q)
    pos = np.searchsorted(ref, q)
    lo = np.abs(q - ref[np.clip(pos - 1, 0, len(ref) - 1)])
    hi = np.abs(ref[np.clip(pos, 0, len(ref) - 1)] - q)
    d = np.minimum(lo, hi)
    return {"time_coverage": round(len(q) / max(1, n_test), 4),
            "time_le_10s": float((d <= 10).mean()), "time_le_60s": float((d <= 60).mean()),
            "time_le_300s": float((d <= 300).mean()), "time_median_s": float(np.median(d))}


def nn_metrics(C, cls, crop_img, img_split):
    cls = np.array(cls)
    q = np.array([img_split.get(i) == "test" for i in crop_img])
    r = np.array([img_split.get(i) in ("train", "val") for i in crop_img])
    Q, R = C[q], C[r]
    S = Q @ R.T
    j = S.argmax(1)
    sim = S[np.arange(len(S)), j]
    qi = np.array([numeric_id(x) for x in np.array(crop_img)[q]])
    ri = np.array([numeric_id(x) for x in np.array(crop_img)[r]])[j]
    return {
        "nn1_acc": float((cls[q] == cls[r][j]).mean()),
        "frac_sim_ge_0.95": float((sim >= 0.95).mean()),
        "frac_id_gap_le_10": float((np.abs(qi - ri) <= 10).mean()),
        "median_nn_sim": float(np.median(sim)),
    }


def macro_f1(y, p, k):
    f1s, rec = [], []
    for c in range(k):
        tp = ((p == c) & (y == c)).sum()
        fp = ((p == c) & (y != c)).sum()
        fn = ((p != c) & (y == c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
        rec.append(rc)
    return float(np.mean(f1s)), rec


def linear_probe(C, y, crop_img, img_split, k, seed, epochs=400, lr=1e-2):
    """Class-weighted softmax regression, full-batch Adam, pure numpy.
    Weight decay chosen on val macro-F1 (checked every 20 epochs)."""
    rng = np.random.default_rng(seed)
    idx = {s: np.array([img_split.get(i) == s for i in crop_img]) for s in ("train", "val", "test")}
    X = {s: C[m].astype(np.float64) for s, m in idx.items()}
    Y = {s: y[m] for s, m in idx.items()}
    n, d = X["train"].shape
    counts = np.maximum(np.bincount(Y["train"], minlength=k), 1).astype(np.float64)
    cw = counts.sum() / (k * counts)
    sw = cw[Y["train"]]
    sw = sw / sw.sum()
    onehot = np.eye(k)[Y["train"]]
    best = (-1.0, None, None)
    for wd in (0.0, 1e-4, 1e-3, 1e-2):
        W = rng.normal(scale=1.0 / np.sqrt(d), size=(d, k))
        b = np.zeros(k)
        mW, vW, mb, vb = np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b)
        for ep in range(1, epochs + 1):
            Z = X["train"] @ W + b
            Z -= Z.max(1, keepdims=True)
            P = np.exp(Z)
            P /= P.sum(1, keepdims=True)
            G = (P - onehot) * sw[:, None]
            gW = X["train"].T @ G + wd * W
            gb = G.sum(0)
            for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                p -= lr * (m / (1 - 0.9 ** ep)) / (np.sqrt(v / (1 - 0.999 ** ep)) + 1e-8)
            if ep % 20 == 0:
                pv = (X["val"] @ W + b).argmax(1)
                f1, _ = macro_f1(Y["val"], pv, k)
                if f1 > best[0]:
                    best = (f1, (W.copy(), b.copy()), wd)
    W, b = best[1]
    pt = (X["test"] @ W + b).argmax(1)
    yt = Y["test"]
    f1, rec = macro_f1(yt, pt, k)
    cm = np.zeros((k, k), dtype=int)
    for a, b in zip(yt, pt):
        cm[a, b] += 1
    return {"probe_acc": float((pt == yt).mean()), "probe_macro_f1": f1,
            "probe_best_wd": best[2], "probe_recall": rec, "probe_confusion": cm.tolist()}


def write_split_files(img_split, d: Path):
    d.mkdir(parents=True, exist_ok=True)
    for s in ("train", "val", "test"):
        ids = sorted((i for i, v in img_split.items() if v == s), key=numeric_id)
        (d / f"{s}.txt").write_text("\n".join(ids) + "\n")
    tv = sorted((i for i, v in img_split.items() if v in ("train", "val")), key=numeric_id)
    (d / "trainval.txt").write_text("\n".join(tv) + "\n")


def plot_diag(diag, path, tau_frame, tau_crop):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
    for ax, key, t, title in ((axs[0], "adjacent_frame_sim", tau_frame, "Adjacent frames: full-frame sim"),
                              (axs[1], "adjacent_best_crop_sim", tau_crop, "Adjacent frames: best same-class crop sim")):
        v = np.array(diag[key])
        v = v[v >= 0]
        ax.hist(v, bins=80, range=(0.3, 1.0), color="#3b6ea5")
        ax.axvline(t, color="crimson", linestyle="--", linewidth=1, label=f"threshold {t}")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("cosine similarity")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leak", required=True, type=Path, help=r"Step-01 output, e.g. D:\FIDES\outputs\leakage")
    ap.add_argument("--out", required=True, type=Path, help=r"e.g. D:\FIDES\data\splits")
    ap.add_argument("--voc", type=Path, default=None, help="VOC root (default: read from summary.json)")
    ap.add_argument("--window", type=int, default=3, help="link frames up to this many IDs apart")
    ap.add_argument("--tau-frame", type=float, default=0.97)
    ap.add_argument("--tau-crop", type=float, default=0.85)
    ap.add_argument("--tau-id", type=float, default=0.90)
    ap.add_argument("--timestamps", type=Path, default=None, help="timestamps.csv from Step 03 (optional)")
    ap.add_argument("--time-gap", type=float, default=0, help="seconds; >0 adds time links (requires --timestamps)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--no-probe", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    # ---- load step-01 artefacts ----
    crops = read_csv(a.leak / "crop_index.csv")
    frames = [r["img_id"] for r in read_csv(a.leak / "frame_index.csv")]
    C = np.load(a.leak / "crop_embeddings.npy").astype(np.float32)
    F = np.load(a.leak / "frame_embeddings.npy").astype(np.float32)
    assert len(C) == len(crops) and len(F) == len(frames), "index / embedding length mismatch"
    voc = a.voc or Path(json.loads((a.leak / "summary.json").read_text())["voc_root"])

    crop_img = [r["img_id"] for r in crops]
    cls = [r["cls"] for r in crops]
    classes = sorted(set(cls))
    y = np.array([classes.index(c) for c in cls])
    crops_by_img = defaultdict(list)
    for i, im in enumerate(crop_img):
        crops_by_img[im].append(i)
    img_cls_counts = {im: np.bincount(y[crops_by_img[im]], minlength=len(classes)) for im in frames}

    # ---- 1. sequences ----
    tsec = {}
    if a.timestamps:
        from datetime import datetime
        for r in read_csv(a.timestamps):
            if r.get("status") in ("ok", "ok_neighbour") and r.get("datetime"):
                tsec[r["img_id"]] = datetime.fromisoformat(r["datetime"]).timestamp()
        print(f"Capture times available for {len(tsec)} of {len(frames)} frames")
    times = [tsec.get(f) for f in frames]
    seq_lab, diag = build_sequences(frames, F, crops_by_img, C, cls, a.window, a.tau_frame, a.tau_crop,
                                    times=times if a.time_gap > 0 else None, time_gap=a.time_gap)
    if a.time_gap > 0:
        print(f"Time links (gap <= {a.time_gap:g} s) merged {diag['time_links']} additional block pairs")
    seq_of_img = {frames[i]: int(seq_lab[i]) for i in range(len(frames))}
    seq_sizes = np.bincount(seq_lab)
    plot_diag(diag, a.out / "link_diagnostics.png", a.tau_frame, a.tau_crop)
    print(f"Sequences: {len(seq_sizes)}  (frames per sequence: median {int(np.median(seq_sizes))}, "
          f"max {seq_sizes.max()}, singletons {(seq_sizes == 1).sum()})")

    # ---- 2. identity groups ----
    id_lab, n_links = build_identity_groups(seq_of_img, crop_img, cls, C, a.tau_id)
    id_of_img = {im: int(id_lab[s]) for im, s in seq_of_img.items()}
    id_sizes = np.bincount([id_of_img[im] for im in frames])
    giant = id_sizes.max() / len(frames)
    print(f"Identity groups: {len(id_sizes)}  (mutual-NN links {n_links}; largest group = {giant:.1%} of images)")
    if giant > 0.25:
        print("  WARNING: one identity group holds >25% of images (chaining). "
              "Raise --tau-id (e.g. 0.92-0.95) and re-run.")

    # ---- official split ----
    official = {}
    for s in ("train", "val", "test"):
        for ln in (voc / "ImageSets" / "Main" / f"{s}.txt").read_text().splitlines():
            if ln.strip():
                official[ln.split()[0]] = s


    rows, groups_rows = [], {im: {"img_id": im, "sequence": seq_of_img[im], "identity_group": id_of_img[im],
                                  "official": official.get(im, "")} for im in frames}

    def evaluate(name, seed, img_split, balance_err=None, worst=""):
        r = {"split": name, "seed": seed,
             "n_train_crops": int(sum(img_split.get(i) == "train" for i in crop_img)),
             "n_val_crops": int(sum(img_split.get(i) == "val" for i in crop_img)),
             "n_test_crops": int(sum(img_split.get(i) == "test" for i in crop_img)),
             "class_balance_max_err": balance_err, "worst_cell": worst}
        r.update(nn_metrics(C, cls, crop_img, img_split))
        r.update(time_metrics(crop_img, img_split, tsec))
        if not a.no_probe:
            p = linear_probe(C, y, crop_img, img_split, len(classes), seed)
            r.update({k: v for k, v in p.items() if k not in ("probe_recall", "probe_confusion")})
            for c, rc in zip(classes, p["probe_recall"]):
                r[f"recall[{c}]"] = round(rc, 4)
            r["_confusion"] = p["probe_confusion"]
        rows.append(r)
        msg = f"{name:8s} seed {seed}: 1-NN acc {r['nn1_acc']:.1%} | sim>=0.95 {r['frac_sim_ge_0.95']:.1%} | " \
              f"NN within 10 IDs {r['frac_id_gap_le_10']:.1%}"
        if "time_le_60s" in r:
            msg += f" | test within 60 s of train {r['time_le_60s']:.1%}"
        if "probe_acc" in r:
            msg += f" | probe acc {r['probe_acc']:.1%}, macro-F1 {r['probe_macro_f1']:.3f}"
        print(msg)

    # ---- balance feasibility: largest single group's share of each class ----
    feas = {}
    for name, gmap in (("clean", seq_of_img), ("identity", id_of_img)):
        _, _, G = group_matrix(gmap, img_cls_counts, classes)
        feas[name] = balance_diagnostics(G, classes)
        print(f"Largest single {name} group as share of each class: " +
              ", ".join(f"{k} {v:.1%}" for k, v in feas[name].items()))
    print("  (share > 25%: that group must go to test to keep balance; > 50%: no assignment can balance it)\n")

    evaluate("official", 0, official)

    split_counts = {}
    for seed in range(a.seeds):
        for name, gmap in (("clean", seq_of_img), ("identity", id_of_img)):
            img_split, err, worst, counts = assign_groups(gmap, img_cls_counts, classes, seed)
            split_counts[f"{name}_seed{seed}"] = counts
            write_split_files(img_split, a.out / name / f"seed{seed}")
            for im in frames:
                groups_rows[im][f"{name}_seed{seed}"] = img_split[im]
            print(f"  {name} seed {seed}: class balance max err {err:.3f} (worst: {worst})")
            evaluate(name, seed, img_split, round(err, 4), worst)

    write_csv(list(groups_rows.values()), a.out / "groups.csv")
    write_csv([{k: v for k, v in r.items() if k != "_confusion"} for r in rows], a.out / "results_per_seed.csv")

    # ---- aggregate ----
    metrics = ["nn1_acc", "frac_sim_ge_0.95", "frac_id_gap_le_10", "median_nn_sim"]
    if not a.no_probe:
        metrics += ["probe_acc", "probe_macro_f1"] + [f"recall[{c}]" for c in classes]
    if tsec:
        metrics += ["time_coverage", "time_le_10s", "time_le_60s", "time_le_300s", "time_median_s"]
    agg = {}
    for name in ("official", "clean", "identity"):
        rs = [r for r in rows if r["split"] == name]
        agg[name] = {m: {"mean": float(np.mean([r[m] for r in rs])), "std": float(np.std([r[m] for r in rs]))}
                     for m in metrics}
        agg[name]["n_seeds"] = len(rs)
        if "_confusion" in rs[0]:
            agg[name]["confusion_seed0"] = rs[0]["_confusion"]
    summary = {
        "classes": classes,
        "params": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "n_sequences": int(len(seq_sizes)),
        "sequence_size_median_max": [int(np.median(seq_sizes)), int(seq_sizes.max())],
        "n_identity_groups": int(len(id_sizes)),
        "largest_identity_group_frac": float(giant),
        "largest_group_share_per_class": feas,
        "split_counts_crops_per_class": split_counts,
        "n_frames_with_time": len(tsec),
        "time_links": diag.get("time_links", 0),
        "results": agg,
    }
    (a.out / "summary_02.json").write_text(json.dumps(summary, indent=2))

    print("\n=== Main table (mean +- std over seeds) ===")
    hdr = f"{'split':9s}{'1-NN acc':>16s}{'sim>=0.95':>16s}{'NN<=10 IDs':>16s}"
    if not a.no_probe:
        hdr += f"{'probe acc':>16s}{'macro-F1':>16s}"
    if tsec:
        hdr += f"{'test<=60s train':>18s}"
    print(hdr)
    for name in ("official", "clean", "identity"):
        g = agg[name]
        line = f"{name:9s}"
        cols = ["nn1_acc", "frac_sim_ge_0.95", "frac_id_gap_le_10"] + ([] if a.no_probe else ["probe_acc", "probe_macro_f1"]) \
            + (["time_le_60s"] if tsec else [])
        for m in cols:
            line += f"{g[m]['mean']:>10.3f}+-{g[m]['std']:.3f}"
        print(line)
    print(f"\nOutputs in {a.out}")


if __name__ == "__main__":
    main()
