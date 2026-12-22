"""Compare a predicted results.csv with a hand-labelled ground-truth CSV.

Both files have the columns: vehicle_class, plate_text, first_seen_seconds.

Usage:
    python evaluate.py --pred outputs/results.csv --gt data/labels/clip1.csv
    python evaluate.py --pairs pred1.csv:gt1.csv pred2.csv:gt2.csv   # pooled over clips

Every number in the report should come from this script.
"""
from __future__ import annotations

import argparse
import csv

from trafficpipe.plates import normalise_plate
from trafficpipe.tracks import VALID_CLASSES


def load_rows(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = []
        for r in csv.DictReader(f):
            rows.append({
                "vehicle_class": r["vehicle_class"].strip().lower(),
                "plate_text": normalise_plate(r.get("plate_text", "")),
                "first_seen_seconds": float(r["first_seen_seconds"]),
            })
    return rows


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(pred: str, gt: str) -> float:
    if not gt:
        return 1.0 if not pred else 0.0
    return max(0.0, 1.0 - edit_distance(pred, gt) / max(len(gt), len(pred)))


def match_rows(pred: list[dict], gt: list[dict], tol: float = 2.0) -> list[tuple[dict, dict]]:
    """Greedy match: same class and first-seen within `tol` seconds, closest first."""
    cands = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            d = abs(p["first_seen_seconds"] - g["first_seen_seconds"])
            if p["vehicle_class"] == g["vehicle_class"] and d <= tol:
                cands.append((d, i, j))
    used_p, used_g, pairs = set(), set(), []
    for d, i, j in sorted(cands):
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        pairs.append((pred[i], gt[j]))
    return pairs


def evaluate(pred: list[dict], gt: list[dict], tol: float = 2.0) -> dict:
    out = {"counts": {}}
    for c in VALID_CLASSES:
        p = sum(r["vehicle_class"] == c for r in pred)
        g = sum(r["vehicle_class"] == c for r in gt)
        out["counts"][c] = {"pred": p, "gt": g, "abs_err": abs(p - g)}
    out["total"] = {"pred": len(pred), "gt": len(gt), "abs_err": abs(len(pred) - len(gt))}

    pairs = match_rows(pred, gt, tol)
    out["matched_vehicles"] = len(pairs)
    readable = [(p, g) for p, g in pairs if g["plate_text"]]
    out["plates_labelled_readable"] = len(readable)
    if readable:
        out["plate_exact_match"] = sum(p["plate_text"] == g["plate_text"] for p, g in readable) / len(readable)
        out["plate_char_accuracy"] = sum(char_accuracy(p["plate_text"], g["plate_text"]) for p, g in readable) / len(readable)
        answered = [(p, g) for p, g in readable if p["plate_text"]]
        out["plates_answered"] = len(answered)
        out["plates_answered_wrong"] = sum(p["plate_text"] != g["plate_text"] for p, g in answered)
    if pairs:
        out["first_seen_mean_abs_err_s"] = sum(abs(p["first_seen_seconds"] - g["first_seen_seconds"]) for p, g in pairs) / len(pairs)
    return out


def report(res: dict) -> str:
    lines = ["Per-class counts (pred vs ground truth):"]
    for c, v in res["counts"].items():
        lines.append(f"  {c:<11} pred={v['pred']:<4} gt={v['gt']:<4} abs_err={v['abs_err']}")
    t = res["total"]
    lines.append(f"  {'total':<11} pred={t['pred']:<4} gt={t['gt']:<4} abs_err={t['abs_err']}")
    lines.append(f"Matched vehicles (same class, first-seen within tolerance): {res['matched_vehicles']}")
    if "plate_exact_match" in res:
        lines.append(f"Labelled readable plates among matched: {res['plates_labelled_readable']}")
        lines.append(f"Plate exact match:      {res['plate_exact_match']:.3f}")
        lines.append(f"Plate character acc.:   {res['plate_char_accuracy']:.3f}")
        lines.append(f"Plates answered (non-empty): {res['plates_answered']}, of which wrong: {res['plates_answered_wrong']}")
    if "first_seen_mean_abs_err_s" in res:
        lines.append(f"First-seen mean abs error: {res['first_seen_mean_abs_err_s']:.2f} s")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred")
    ap.add_argument("--gt")
    ap.add_argument("--pairs", nargs="*", help="pred.csv:gt.csv pairs, pooled together")
    ap.add_argument("--tol", type=float, default=2.0, help="first-seen tolerance in seconds for matching")
    a = ap.parse_args()
    pairs = [tuple(p.split(":")) for p in a.pairs] if a.pairs else [(a.pred, a.gt)]
    pred_all, gt_all = [], []
    for pf, gf in pairs:
        pred_all += load_rows(pf)
        gt_all += load_rows(gf)
    print(report(evaluate(pred_all, gt_all, a.tol)))
