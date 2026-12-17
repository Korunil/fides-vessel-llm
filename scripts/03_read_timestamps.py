#!/usr/bin/env python
"""
FIDES - Step 03: read the burned-in timestamp of every frame
============================================================

SeaShips frames carry an on-screen overlay "YYYY-MM-DD <weekday> HH:MM:SS" at the top
left (and a camera name at the bottom left). This script reads the date and time
without any OCR engine, by template matching on the fixed monospaced font.

How it works
 1. Geometry: date cells start at x=90, time cells at x=877, pitch 43.55 px, rows 63-113
    (measured on 1920x1080 frames). Frames whose separators ('-', ':') do not match this
    layout are reported as 'layout_unknown', never guessed.
 2. Polarity: the overlay inverts character by character to stay readable against the
    background, so every cell is read in whichever polarity matches best.
 3. Templates: built at run time from four frames whose timestamps were read by eye
    (002540, 002549, 004798, 004816). These contain every digit except 4.
 4. Digit 4: pass 1 collects digit cells that match no known template well; the tighter
    half of them is averaged into the '4' template (saved as template_4.png to check by
    eye); pass 2 reads all frames with all ten digits.
 5. Self-training: templates are rebuilt from the cells of all frames read as 'ok',
    and every frame is read again (disable with --no-retrain).
 6. Validation: a read is 'ok' only if it is a valid date and time and every digit's
    margin (best minus second-best match) is at least --min-margin. A valid read below
    that margin becomes 'ok_neighbour' if it lies within --nb-seconds of an 'ok' read
    among the --nb-window nearest image indices; otherwise it stays 'low_margin'.
    Self-training is kept only if it raises the 'ok' count and the four known frames
    are still read correctly.
 7. Layout 2 ("YYYY年MM月DD日 ... HH:MM:SS", different positions): frames whose
    separators do not fit layout 1 are read with a second geometry, calibrated from
    the data (shared row band, one offset per digit group, same font and pitch);
    layout2_sheet.jpg shows these reads beside their overlay strips for checking.
 8. Camera names are NOT read (the name text also inverts per character and cannot be
    grouped reliably); cameras_sample.jpg shows name strips of 40 evenly spaced frames
    so the number of cameras can be judged by eye.

Usage (from D:\\FIDES):
    python scripts\\03_read_timestamps.py --leak D:\\FIDES\\outputs\\leakage --out D:\\FIDES\\outputs\\timestamps

Outputs in --out:
    timestamps.csv      img_id, datetime (ISO), status, min_margin, inverted_share, sep_score, read_as
    summary_03.json     status counts, time range, known-frame self-check, index-order check
    templates.png       the ten digit templates (check the 4 looks like a 4)
    template_4.png      the learned 4, enlarged
    flagged_sheet.jpg   overlay strips of up to 40 frames not read as 'ok'
    cameras_sample.jpg  camera-name strips of 40 evenly spaced frames
Pure numpy + PIL (no torch).
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw):
        return x

# ---------------- geometry (1920 x 1080) ----------------
Y0, Y1 = 63, 113
PITCH = 43.55
DATE_X0, TIME_X0 = 90.0, 877.0
CELL_W = 42
DATE_DIGITS = [0, 1, 2, 3, 5, 6, 8, 9]   # positions in "YYYY-MM-DD"
TIME_DIGITS = [0, 1, 3, 4, 6, 7]         # positions in "HH:MM:SS"
POS_DIGIT = DATE_DIGITS + [10 + j for j in TIME_DIGITS]
TS_BOX = (80, 55, 1240, 115)
CAM_BOX = (40, 950, 800, 1025)

KNOWN = {  # overlays read by eye from full frames
    "002540": "2017-08-22 13:38:05",
    "002549": "2017-08-22 13:38:21",
    "004798": "2017-08-20 09:03:59",
    "004816": "2017-08-20 18:56:39",
}


def numeric_id(s):
    m = re.findall(r"\d+", s)
    return int(m[-1]) if m else -1


def norm(c):
    c = c.astype(np.float32)
    c = c - c.mean()
    n = np.linalg.norm(c)
    return c / n if n > 1e-6 else c


def ncc(a, b):
    return float((a * b).sum())


def load_gray(path):
    im = Image.open(path).convert("L")
    if im.size != (1920, 1080):
        return None
    return np.asarray(im, dtype=np.float32)


def frame_cells(g):
    """18 cells in string order: 10 date characters, then 8 time characters."""
    out = []
    for x0, n in ((DATE_X0, 10), (TIME_X0, 8)):
        for i in range(n):
            x = int(round(x0 + PITCH * i))
            out.append(g[Y0:Y1, x:x + CELL_W])
    return out


def chars_of(ts):
    d, t = ts.split(" ")
    return list(d) + list(t)


def valid(s):
    try:
        datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        return True
    except ValueError:
        return False


def build_templates(paths):
    """Mean normalised cell per character (dark-digit form) from the KNOWN frames.
    002540 and 002549 are dark-digit throughout and seed the templates; in the other
    frames each cell takes the polarity matching its character's seed, or the generic
    glyph prior (mean of seeded digits) for characters not yet seeded."""
    loaded = {}
    for img_id, ts in KNOWN.items():
        g = load_gray(paths[img_id]) if img_id in paths else None
        if g is None:
            raise SystemExit(f"Known frame {img_id} missing or not 1920x1080")
        loaded[img_id] = list(zip(chars_of(ts), frame_cells(g)))
    seed = defaultdict(list)
    for img_id in ("002540", "002549"):
        for ch, c in loaded[img_id]:
            seed[ch].append(norm(c))
    seed = {ch: norm(np.mean(v, axis=0)) for ch, v in seed.items()}
    prior = norm(np.mean([seed[d] for d in seed if d.isdigit()], axis=0))
    tmpl = defaultdict(list)
    for pairs in loaded.values():
        for ch, c in pairs:
            a, b = norm(c), norm(255 - c)
            ref = seed.get(ch, prior)
            tmpl[ch].append(a if ncc(a, ref) >= ncc(b, ref) else b)
    T = {ch: norm(np.mean(v, axis=0)) for ch, v in tmpl.items()}
    T["_prior"] = norm(np.mean([T[d] for d in T if d.isdigit()], axis=0))
    return T


def read_frame(g, T, digits):
    """Returns (string, min_margin, inverted_share, sep_score, raw);
    raw = (position, cell in prior-matched polarity, best score) per digit position."""
    cells = frame_cells(g)
    seps, chars, margins, raw, inverted = [], [], [], [], 0
    for k in range(18):
        a, b = norm(cells[k]), norm(255 - cells[k])
        if k in POS_DIGIT:
            scores = sorted(((max(ncc(a, T[d]), ncc(b, T[d])), d) for d in digits), reverse=True)
            chars.append(scores[0][1])
            margins.append(scores[0][0] - scores[1][0])
            tb = T[scores[0][1]]
            inverted += ncc(b, tb) > ncc(a, tb)
            raw.append((k, a if ncc(a, T["_prior"]) >= ncc(b, T["_prior"]) else b, scores[0][0]))
        else:
            t = T["-"] if k < 10 else T[":"]
            seps.append(max(ncc(a, t), ncc(b, t)))
            chars.append("-" if k < 10 else ":")
    s = "".join(chars[:10]) + " " + "".join(chars[10:])
    return s, min(margins), inverted / len(POS_DIGIT), float(np.mean(seps)), raw


def to_img(t, scale=2):
    t = (t - t.min()) / max(1e-6, t.max() - t.min())
    im = Image.fromarray((255 * t).astype(np.uint8))
    return im.resize((im.width * scale, im.height * scale))


def strip_sheet(items, box, path, w, h):
    """items = [(label, image path)]; one labelled strip per row."""
    if not items:
        return
    sheet = Image.new("RGB", (w, len(items) * (h + 16)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (label, p) in enumerate(items):
        im = Image.open(p).convert("RGB").crop(box).resize((w, h))
        d.text((2, i * (h + 16)), label, fill="black")
        sheet.paste(im, (0, i * (h + 16) + 14))
    sheet.save(path, quality=90)



# ---------------- layout 2: "YYYY年MM月DD日 <weekday> HH:MM:SS" ----------------
# Digit groups and their approximate x of the first character (1920x1080), estimated
# from overlay strips; exact positions are calibrated from the data (calibrate_layout2).
L2_GROUPS = {               # name: (approx x0, pattern; d = digit, : = colon)
    "year": (84, "dddd"),
    "month": (334, "dd"),
    "day": (500, "dd"),
    "time": (1050, "dd:dd:dd"),
}


def group_cells(g, y0, x0, n):
    out = []
    for i in range(n):
        x = int(round(x0 + PITCH * i))
        c = g[y0:y0 + (Y1 - Y0), x:x + CELL_W]
        out.append(c if c.shape == (Y1 - Y0, CELL_W) else None)
    return out


def _group_score(g, y0, x0, pattern, Tm, Tcolon):
    """Mean polarity-free match of a digit group at (y0, x0): |NCC| is used because an
    inverted cell has exactly the negated normalised pattern."""
    cells = group_cells(g, y0, x0, len(pattern))
    if any(c is None for c in cells):
        return -1.0
    sc = []
    for ch, c in zip(pattern, cells):
        v = norm(c).ravel()
        sc.append(float(np.abs(Tm @ v).max()) if ch == "d" else abs(float(v @ Tcolon.ravel())))
    return float(np.mean(sc))


def calibrate_layout2(frames_g, T, search_x=60, y_range=(50, 80)):
    """Find y0 (shared) and x0 per group maximising the mean match over sample frames."""
    Tm = np.stack([T[d].ravel() for d in "0123456789"])
    Tcolon = T[":"]
    # 1) y0 and time-group x0 jointly (coarse x step 2, then refine)
    best = (-1, None, None)
    ax, pat = L2_GROUPS["time"]
    for y0 in range(*y_range):
        for x0 in range(ax - search_x, ax + search_x + 1, 2):
            s = np.mean([_group_score(g, y0, x0, pat, Tm, Tcolon) for g in frames_g])
            if s > best[0]:
                best = (s, y0, x0)
    _, y0, xt = best
    geo = {"y0": y0, "score": {}}
    for name, (ax, pat) in L2_GROUPS.items():
        lo, hi = (xt - 4, xt + 4) if name == "time" else (ax - search_x, ax + search_x)
        cand = [(np.mean([_group_score(g, y0, x0, pat, Tm, Tcolon) for g in frames_g]), x0)
                for x0 in range(lo, hi + 1)]
        s, x0 = max(cand)
        geo[name] = x0
        geo["score"][name] = round(float(s), 3)
    return geo


def read_layout2(g, T, digits, geo):
    """Returns (string 'YYYY-MM-DD HH:MM:SS', min_margin, inverted_share, sep_score)."""
    chars, margins, inverted, seps = {}, [], 0, []
    n_digits = 0
    for name, (_, pat) in L2_GROUPS.items():
        cells = group_cells(g, geo["y0"], geo[name], len(pat))
        if any(c is None for c in cells):
            return None
        out = ""
        for ch, c in zip(pat, cells):
            a, b = norm(c), norm(255 - c)
            if ch == "d":
                scores = sorted(((max(ncc(a, T[d]), ncc(b, T[d])), d) for d in digits), reverse=True)
                out += scores[0][1]
                margins.append(scores[0][0] - scores[1][0])
                inverted += ncc(b, T[scores[0][1]]) > ncc(a, T[scores[0][1]])
                n_digits += 1
            else:
                seps.append(max(ncc(a, T[":"]), ncc(b, T[":"])))
                out += ":"
        chars[name] = out
    s = f"{chars['year']}-{chars['month']}-{chars['day']} {chars['time']}"
    return s, min(margins), inverted / n_digits, float(np.mean(seps))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leak", required=True, type=Path, help="Step-01 output (voc_root, frame list)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-margin", type=float, default=0.05)
    ap.add_argument("--min-sep", type=float, default=0.5, help="min separator match to accept the layout")
    ap.add_argument("--no-retrain", action="store_true", help="skip the self-training pass")
    ap.add_argument("--retrain-frames", type=int, default=3000, help="max 'ok' frames used to rebuild templates")
    ap.add_argument("--nb-window", type=int, default=5, help="neighbour check: +- image indices")
    ap.add_argument("--no-layout2", action="store_true", help="do not try the second overlay layout")
    ap.add_argument("--l2-calib-frames", type=int, default=20, help="frames used to calibrate layout 2")
    ap.add_argument("--nb-seconds", type=float, default=300, help="neighbour check: max time difference")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    voc = Path(json.loads((a.leak / "summary.json").read_text(encoding="utf-8"))["voc_root"])
    frames = [r["img_id"] for r in csv.DictReader(open(a.leak / "frame_index.csv", encoding="utf-8"))]
    paths = {p.stem: p for p in (voc / "JPEGImages").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")}

    T = build_templates(paths)
    known = sorted(d for d in T if d.isdigit())
    missing = [d for d in "0123456789" if d not in T]
    print(f"Templates from known frames: {''.join(known)}; missing: {''.join(missing) or 'none'}")

    # ---------- pass 1: learn missing digit (expected: only '4') ----------
    if missing:
        if missing != ["4"]:
            raise SystemExit(f"Unexpected missing digits {missing}; only '4' can be learned.")
        poor = []
        for img_id in tqdm(frames, desc="Pass 1 (learn 4)"):
            g = load_gray(paths[img_id]) if img_id in paths else None
            if g is None:
                continue
            s, mm, inv, sep, raw = read_frame(g, T, known)
            if sep >= a.min_sep:
                poor += [c for k, c, best in raw if best < 0.6]
        if len(poor) < 20:
            raise SystemExit("Too few unmatched cells to learn '4'; send a frame whose overlay contains a 4.")
        P = np.stack(poor)
        mu = norm(P.mean(0))
        sims = np.array([ncc(p, mu) for p in P])
        keep = P[sims >= np.quantile(sims, 0.5)]
        T["4"] = norm(keep.mean(0))
        others = {d: round(ncc(T["4"], T[d]), 3) for d in known}
        print(f"Learned '4' from {len(keep)} of {len(poor)} unmatched cells; "
              f"similarity to other digits (should all be low): {others}")
    digits = [str(d) for d in range(10)]
    to_img(T["4"], 3).save(a.out / "template_4.png")
    sheet = Image.new("L", (CELL_W * 2 * 10, (Y1 - Y0) * 2), 255)
    for i, d in enumerate(digits):
        sheet.paste(to_img(T[d]), (i * CELL_W * 2, 0))
    sheet.save(a.out / "templates.png")

    # ---------- pass 2: read everything ----------
    def read_all():
        out = []
        for img_id in tqdm(frames, desc="Read"):
            g = load_gray(paths[img_id]) if img_id in paths else None
            if g is None:
                out.append({"img_id": img_id, "status": "not_1920x1080"})
                continue
            s, mm, inv, sep, _ = read_frame(g, T, digits)
            if sep < a.min_sep:
                status = "layout_unknown"
            elif not valid(s):
                status = "invalid"
            elif mm < a.min_margin:
                status = "low_margin"
            else:
                status = "ok"
            out.append({"img_id": img_id,
                        "datetime": datetime.strptime(s, "%Y-%m-%d %H:%M:%S").isoformat() if status == "ok" else "",
                        "status": status, "min_margin": round(mm, 4), "inverted_share": round(inv, 2),
                        "sep_score": round(sep, 3), "read_as": s})
        return out

    rows = read_all()
    by_read = {r["img_id"]: r.get("read_as", "") for r in rows}

    # ---------- pass 3: self-training ----------
    # Rebuild every digit template from the cells of frames read as 'ok' (thousands of
    # real examples instead of four frames), then read all frames again.
    if not a.no_retrain:
        n_ok_before = sum(r["status"] == "ok" for r in rows)
        T_before = {k: v.copy() for k, v in T.items()}
        acc = defaultdict(list)
        rng = np.random.default_rng(0)
        ok_ids = [r["img_id"] for r in rows if r["status"] == "ok"]
        for img_id in tqdm(list(rng.permutation(ok_ids))[: a.retrain_frames], desc="Pass 3a (collect)"):
            g = load_gray(paths[img_id])
            cells = frame_cells(g)
            chars = list(by_read[img_id].replace(" ", ""))  # 18 characters
            for k in POS_DIGIT:
                ch = chars[k]
                x, y = norm(cells[k]), norm(255 - cells[k])
                acc[ch].append(x if ncc(x, T[ch]) >= ncc(y, T[ch]) else y)
        for d in digits:
            if len(acc[d]) >= 20:
                T[d] = norm(np.mean(acc[d], axis=0))
        T["_prior"] = norm(np.mean([T[d] for d in digits], axis=0))
        new_rows = read_all()
        n_ok_after = sum(r["status"] == "ok" for r in new_rows)
        nb = {r["img_id"]: r.get("read_as", "") for r in new_rows}
        self_ok = all(nb.get(k) == v for k, v in KNOWN.items())
        kept = n_ok_after > n_ok_before and self_ok
        print(f"Self-training: 'ok' frames {n_ok_before} -> {n_ok_after}; known frames still correct: {self_ok}; "
              f"{'KEPT' if kept else 'REVERTED to pass-2 templates'}")
        retrain_info = {"ok_before": n_ok_before, "ok_after": n_ok_after, "selfcheck_ok": self_ok, "kept": kept}
        if kept:
            rows = new_rows
        else:
            T.clear()
            T.update(T_before)   # restore the templates as well as the reads
            sheet = Image.new("L", (CELL_W * 2 * 10, (Y1 - Y0) * 2), 255)
            for i, d in enumerate(digits):
                sheet.paste(to_img(T[d]), (i * CELL_W * 2, 0))
            sheet.save(a.out / "templates_retrained.png")
    else:
        retrain_info = {"kept": False, "skipped": True}

    # ---------- layout 2 for frames whose overlay is not layout 1 ----------
    l2_ids = [r["img_id"] for r in rows if r["status"] == "layout_unknown"]
    layout2_info = {"n_candidates": len(l2_ids)}
    if l2_ids and not a.no_layout2:
        rng2 = np.random.default_rng(1)
        sample = [load_gray(paths[i]) for i in rng2.permutation(l2_ids)[: a.l2_calib_frames]]
        geo = calibrate_layout2(sample, T)
        print(f"Layout 2 calibrated on {len(sample)} frames: y0={geo['y0']}, "
              f"x0 year/month/day/time = {geo['year']}/{geo['month']}/{geo['day']}/{geo['time']}; "
              f"group match {geo['score']}")
        layout2_info.update({"geometry": {k: geo[k] for k in ('y0', 'year', 'month', 'day', 'time')},
                             "group_match": geo["score"]})
        by_id_rows = {r["img_id"]: r for r in rows}
        n2 = Counter()
        for img_id in tqdm(l2_ids, desc="Layout 2"):
            g = load_gray(paths[img_id])
            res = read_layout2(g, T, digits, geo)
            if res is None:
                continue
            s2, mm, inv, sep = res
            if sep < a.min_sep:
                st = "layout_unknown"
            elif not valid(s2):
                st = "invalid"
            elif mm < a.min_margin:
                st = "low_margin"
            else:
                st = "ok"
            r = by_id_rows[img_id]
            r.update({"status": st, "layout": 2, "min_margin": round(mm, 4), "inverted_share": round(inv, 2),
                      "sep_score": round(sep, 3), "read_as": s2,
                      "datetime": datetime.strptime(s2, "%Y-%m-%d %H:%M:%S").isoformat() if st == "ok" else ""})
            n2[st] += 1
        layout2_info["status_counts"] = dict(n2)
        print(f"Layout 2 reads: {dict(n2)}")
        x1 = geo["time"] + int(PITCH * 8) + 10
        strip_sheet([(f"{r['img_id']} L2 {r['status']} read: {r.get('read_as', '')}", paths[r["img_id"]])
                     for r in rows if r.get("layout") == 2][:40],
                    (40, geo["y0"] - 8, min(1920, x1), geo["y0"] + (Y1 - Y0) + 8),
                    a.out / "layout2_sheet.jpg", 760, 30)

    # ---------- neighbour consistency for low-margin reads ----------
    # A valid low-margin read is accepted ('ok_neighbour') only if it lies within
    # --nb-seconds of an 'ok' read among the --nb-window nearest image indices.
    ok_time = {r["img_id"]: datetime.fromisoformat(r["datetime"]) for r in rows if r["status"] == "ok"}
    idx_of = {f: numeric_id(f) for f in frames}
    by_index = {idx_of[f]: f for f in frames}
    n_rescued = 0
    for r in rows:
        if r["status"] != "low_margin" or not valid(r.get("read_as", "")):
            continue
        t = datetime.strptime(r["read_as"], "%Y-%m-%d %H:%M:%S")
        i0 = idx_of[r["img_id"]]
        for di in range(1, a.nb_window + 1):
            hit = False
            for j in (i0 - di, i0 + di):
                f = by_index.get(j)
                if f in ok_time and abs((ok_time[f] - t).total_seconds()) <= a.nb_seconds:
                    hit = True
                    break
            if hit:
                r["status"], r["datetime"] = "ok_neighbour", t.isoformat()
                n_rescued += 1
                break
    print(f"Neighbour check accepted {n_rescued} low-margin reads")

    for r in rows:
        r.setdefault("layout", 1 if r.get("status") != "not_1920x1080" else "")
    keys = ["img_id", "datetime", "status", "layout", "min_margin", "inverted_share", "sep_score", "read_as"]
    with open(a.out / "timestamps.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})

    # ---------- checks ----------
    by_id = {r["img_id"]: r for r in rows}
    selfcheck = {k: {"expected": v, "read": by_id.get(k, {}).get("read_as", ""),
                     "match": by_id.get(k, {}).get("read_as", "") == v} for k, v in KNOWN.items()}
    ok = sorted((r for r in rows if r["status"] in ("ok", "ok_neighbour")), key=lambda r: numeric_id(r["img_id"]))
    gaps = []
    for r0, r1 in zip(ok, ok[1:]):
        if numeric_id(r1["img_id"]) - numeric_id(r0["img_id"]) == 1:
            dt = (datetime.fromisoformat(r1["datetime"]) - datetime.fromisoformat(r0["datetime"])).total_seconds()
            gaps.append(dt)
    g = np.array(gaps) if gaps else np.array([0.0])
    summary = {
        "n_frames": len(rows),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "time_range_ok": [min(r["datetime"] for r in ok), max(r["datetime"] for r in ok)] if ok else None,
        "known_frame_selfcheck": selfcheck,
        "index_adjacent_time_gap_seconds": {
            "n_pairs": len(gaps),
            "share_negative": float((g < 0).mean()),
            "share_abs_le_60s": float((np.abs(g) <= 60).mean()),
            "share_abs_le_300s": float((np.abs(g) <= 300).mean()),
            "share_abs_gt_3600s": float((np.abs(g) > 3600).mean()),
            "quantiles_abs": {str(q): float(np.quantile(np.abs(g), q)) for q in (0.5, 0.9, 0.99)},
        },
        "n_usable_times": len(ok),
        "self_training": retrain_info,
        "neighbour_accepted": n_rescued,
        "layout2": layout2_info,
        "params": {"min_margin": a.min_margin, "min_sep": a.min_sep, "nb_window": a.nb_window,
                   "nb_seconds": a.nb_seconds},
    }
    (a.out / "summary_03.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    flagged = [r for r in rows if r["status"] not in ("ok", "ok_neighbour", "not_1920x1080")][:40]
    strip_sheet([(f"{r['img_id']} {r['status']} read: {r.get('read_as', '')}", paths[r["img_id"]]) for r in flagged],
                TS_BOX, a.out / "flagged_sheet.jpg", 580, 30)
    step = max(1, len(frames) // 40)
    strip_sheet([(f, paths[f]) for f in frames[::step][:40] if f in paths],
                CAM_BOX, a.out / "cameras_sample.jpg", 380, 38)

    print(json.dumps({k: summary[k] for k in ("status_counts", "n_usable_times", "self_training", "time_range_ok",
                                               "known_frame_selfcheck",
                                               "index_adjacent_time_gap_seconds")}, indent=2))
    print(f"Outputs in {a.out}")


if __name__ == "__main__":
    main()
