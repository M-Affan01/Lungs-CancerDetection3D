"""Run steps 1-8 on every test picture and compare with the experts' tumour outlines.

    py -m src.evaluation.evaluate

For every picture (see build_dataset.py):
    truth        1 = the slice cuts through a tumour drawn by experts, 0 = it does not
    verdict      the program's answer (step 8): 1 abnormal, 0 normal
    right spot   for a tumour picture called abnormal: does a region the SVM called
                 abnormal overlap the real tumour? (abnormal for the wrong reason = no)
    dice         overlap of the abnormal regions with the real tumour,
                 2·|A∩B| / (|A|+|B|): 1 = the same outline, 0 = no overlap

Writes output/evaluation/baseline_results.csv and baseline_summary.json when the
SVM is the synthetic one. Once the SVM has been trained on these same pictures
(train.py), testing on them would be unfair, so the numbers go to pipeline_*.*
and the honest ones stay those of train.py's cross-validation (summary.json).
"""

import csv
import json
import math
import time

import cv2
import numpy as np

from src import config
from src.evaluation.build_dataset import OUT as SLICES
from src.pipeline import analyse
from src.utils.regions import split_regions

RESULTS = config.OUTPUT_DIR / "evaluation"
SIZE_BANDS = [(0, 300, "small (under 300 mm²)"), (300, 1000, "medium (300–1000 mm²)"),
              (1000, math.inf, "large (over 1000 mm²)")]


def abnormal_mask(results):
    """Pixels of the regions the SVM called abnormal."""
    lungs = results["BW1"].astype(bool)
    out = np.zeros(lungs.shape, bool)
    for (mask, (r0, c0)), (_f, label, _s) in zip(split_regions(lungs & results["BW"]),
                                                  results.get("regions", [])):
        if label:
            out[r0:r0 + mask.shape[0], c0:c0 + mask.shape[1]] |= mask
    return out


def truth_mask(row, results):
    """The expert outline, cut and scaled exactly like step 1 did to the picture."""
    shape = results["I"].shape
    if int(row.get("label", row.get("truth", 0))) == 0:
        return np.zeros(shape, bool)
    mask = cv2.imread(str(SLICES / row["file"].replace(".png", "_mask.png")), 0) > 0
    top, bottom, left, right = results.get("trimmed", (0, 0, 0, 0))
    mask = mask[top:mask.shape[0] - bottom, left:mask.shape[1] - right]
    if mask.shape != shape:
        mask = cv2.resize(mask.astype(np.uint8), shape[::-1],
                          interpolation=cv2.INTER_NEAREST) > 0
    return mask


def score_picture(row):
    results = analyse(SLICES / row["file"])
    found = abnormal_mask(results)
    truth = truth_mask(row, results)
    overlap = int((found & truth).sum())
    dice = 2 * overlap / max(1, found.sum() + truth.sum()) if truth.any() else None
    verdict = results.get("verdict")
    return {
        "file": row["file"], "case": row["case"], "truth": int(row["label"]),
        "verdict": -1 if verdict is None else int(verdict),
        "right_spot": int(bool(truth.any() and overlap > 0)),
        "dice": None if dice is None else round(dice, 4),
        "tumour_mm2": float(row["tumour_mm2"]),
        "regions": len(results.get("regions", [])),
        "abnormal_regions": sum(1 for _f, label, _s in results.get("regions", []) if label),
    }


def wilson(hits, total, z=1.96):
    """95 % confidence interval of a proportion (Wilson score), in %."""
    if total == 0:
        return (0.0, 0.0)
    p = hits / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return (round(100 * max(0.0, centre - half), 1), round(100 * min(1.0, centre + half), 1))


def _rate(hits, total):
    return {"value": round(100 * hits / total, 1) if total else None,
            "hits": hits, "total": total, "ci95": wilson(hits, total)}


def summarise(rows):
    tumour = [r for r in rows if r["truth"] == 1]
    normal = [r for r in rows if r["truth"] == 0]
    tp = sum(r["verdict"] == 1 for r in tumour)
    fn = len(tumour) - tp
    fp = sum(r["verdict"] == 1 for r in normal)
    tn = len(normal) - fp
    spot = sum(r["right_spot"] for r in tumour if r["verdict"] == 1)
    dices = [r["dice"] for r in tumour if r["verdict"] == 1 and r["right_spot"]]
    precision = tp / (tp + fp) if tp + fp else 0.0
    sensitivity = tp / len(tumour) if tumour else 0.0
    by_size = []
    for low, high, name in SIZE_BANDS:
        band = [r for r in tumour if low <= r["tumour_mm2"] < high]
        by_size.append({"band": name, **_rate(sum(r["verdict"] == 1 and r["right_spot"]
                                                  for r in band), len(band))})
    by_case = {}
    for r in rows:
        case = by_case.setdefault(r["case"], {"tumour": 0, "found": 0, "normal": 0,
                                              "false_alarm": 0})
        if r["truth"]:
            case["tumour"] += 1
            case["found"] += int(r["verdict"] == 1 and r["right_spot"])
        else:
            case["normal"] += 1
            case["false_alarm"] += int(r["verdict"] == 1)
    return {
        "pictures": len(rows), "tumour_pictures": len(tumour), "normal_pictures": len(normal),
        "patients": len(by_case),
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "accuracy": _rate(tp + tn, len(rows)),
        "sensitivity": _rate(tp, len(tumour)),
        "specificity": _rate(tn, len(normal)),
        "precision": _rate(tp, tp + fp),
        "f1": round(100 * 2 * precision * sensitivity / (precision + sensitivity), 1)
        if precision + sensitivity else 0.0,
        "right_spot": _rate(spot, len(tumour)),
        "right_spot_of_alarms": _rate(spot, tp),
        "dice_mean": round(float(np.mean(dices)), 3) if dices else None,
        "dice_median": round(float(np.median(dices)), 3) if dices else None,
        "no_decision": sum(r["verdict"] == -1 for r in rows),
        "by_size": by_size,
        "by_case": by_case,
    }


def load_summary(name="summary.json"):
    """An evaluation (or None): summary.json = the honest cross-validated test of the
    trained SVM; baseline_summary.json = the program before that training."""
    path = RESULTS / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    with open(SLICES / "labels.csv", newline="") as f:
        labels = list(csv.DictReader(f))
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, start = [], time.time()
    for i, row in enumerate(labels, 1):
        rows.append(score_picture(row))
        if i % 25 == 0 or i == len(labels):
            print(f"{i}/{len(labels)} pictures ({time.time() - start:.0f} s)", flush=True)
    from src.utils.classifier import real_model
    prefix = "pipeline_" if real_model() is not None else "baseline_"
    if prefix == "pipeline_":
        print("Note: the SVM was trained on these pictures, so these numbers are too "
              "optimistic. The honest ones: py -m src.evaluation.train")
    with open(RESULTS / f"{prefix}results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows)
    summary["date"] = time.strftime("%Y-%m-%d")
    (RESULTS / f"{prefix}summary.json").write_text(json.dumps(summary, indent=2),
                                                   encoding="utf-8")

    c = summary["confusion"]
    print(f"\n{summary['pictures']} pictures from {summary['patients']} patients")
    print(f"              said abnormal   said normal")
    print(f"tumour        {c['tp']:>8}        {c['fn']:>8}")
    print(f"no tumour     {c['fp']:>8}        {c['tn']:>8}")
    for key in ("accuracy", "sensitivity", "specificity", "precision", "right_spot"):
        r = summary[key]
        print(f"{key:<13} {r['value']} %  (95 % CI {r['ci95'][0]}–{r['ci95'][1]})")
    print("F1", summary["f1"], " Dice mean", summary["dice_mean"], " median", summary["dice_median"])
    for band in summary["by_size"]:
        print(f"  {band['band']:<24} {band['hits']}/{band['total']}")


if __name__ == "__main__":
    main()
