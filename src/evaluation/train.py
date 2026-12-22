"""Train the SVM of step 8 on real CT pictures, and test it honestly.

    py -m src.evaluation.train

1. Every test picture (build_dataset.py) goes through steps 1-7. Each white
   region inside the lungs gets its numbers (the assignment's area, perimeter,
   eccentricity + brightness, texture, thickness, solidity, circularity,
   distance to the lung wall) and a label from the experts' drawing (specks
   under 0.2 % of the lung area are skipped: too small to judge):
   tumour if the region lies on the drawn tumour, otherwise normal.
2. Honest test: patient-wise 5-fold cross-validation. The 25 patients are split
   into 5 groups; each group is tested by an SVM trained only on the OTHER 20
   patients, so no test picture (and no other picture of the same patient) is
   ever seen during training. The SVM's settings (C, gamma) and the alarm level
   are chosen inside the 20 training patients only (inner cross-validation).
3. Final model: the same procedure on all 25 patients, saved to
   models/lung_svm.joblib and used by step 8 of the app.

Results: output/evaluation/summary.json + results.csv (the cross-validated
test), next to baseline_*.* (the program before training on real pictures).
"""

import csv
import json
import time

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.evaluation.build_dataset import OUT as SLICES
from src.evaluation.evaluate import RESULTS, summarise, truth_mask
from src.pipeline import run_steps
from src.steps import step1_load_image
from src.utils.classifier import REAL_MODEL_PATH, real_vector, too_small
from src.utils.regions import EXTRA_NAMES, extra_features, region_features, split_regions

FEATURE_NAMES = ["log area", "log perimeter", "eccentricity"] + EXTRA_NAMES
# Kernel: polynomial of degree 2 (a curved border). An RBF kernel scored about the same
# on the cross-validation (picture AUC 0.78 vs 0.76) but, far from its training
# examples, it falls back to "normal": it called the assignment's sample tumour
# (bigger, rounder and more solid than any training tumour) normal. The degree-2
# border keeps growing in the right direction, so such a mass stays abnormal.
GRID = [(c, "poly2") for c in (0.3, 1.0, 3.0)]
OUTER_FOLDS, INNER_FOLDS = 5, 4
TUMOUR_SHARE = 0.3          # a region is "tumour" if 30 % of it lies on the drawing,
TUMOUR_COVER = 0.5          # or it holds half of the drawn tumour


# ---------------------------------------------------------------- 1. regions
def candidates(results):
    """The regions the trained SVM judges, in a fixed order (largest first)."""
    lung_area = int(results["BW1"].sum())
    return [(mask, offset) for mask, offset in split_regions(results["BW1"] & results["BW"])
            if not too_small(int(mask.sum()), lung_area)]


def collect():
    """Regions of every picture: X (features), y (label), and what is needed to score."""
    with open(SLICES / "labels.csv", newline="") as f:
        labels = list(csv.DictReader(f))
    X, y, picture, overlap, area, local = [], [], [], [], [], []
    pictures = []
    start = time.time()
    for index, row in enumerate(labels):
        results = run_steps(step1_load_image.load(SLICES / row["file"]), last=7)
        truth = truth_mask(row, results)
        lung_area = int(results["BW1"].sum())
        for mask, (r0, c0) in candidates(results):
            base = region_features(mask, (r0, c0))
            extra = extra_features(mask, (r0, c0), results, base)
            on = int((truth[r0:r0 + mask.shape[0], c0:c0 + mask.shape[1]] & mask).sum())
            X.append(real_vector(base, extra, lung_area))
            y.append(int(on >= TUMOUR_SHARE * base["area"]
                         or (truth.any() and on >= TUMOUR_COVER * truth.sum())))
            picture.append(index)
            overlap.append(on)
            area.append(base["area"])
            local.append(sum(1 for p in picture if p == index) - 1)
        pictures.append({"file": row["file"], "case": row["case"], "truth": int(row["label"]),
                         "tumour_mm2": float(row["tumour_mm2"]), "truth_area": int(truth.sum())})
        if (index + 1) % 50 == 0:
            print(f"  regions of {index + 1}/{len(labels)} pictures ({time.time() - start:.0f} s)",
                  flush=True)
    return (np.array(X), np.array(y), np.array(picture), np.array(overlap), np.array(area),
            np.array(local), pictures)


# ---------------------------------------------------------------- 2. the test
def _model(c, gamma):
    if gamma == "poly2":
        svm = SVC(kernel="poly", degree=2, coef0=1.0, gamma="scale", C=c,
                  class_weight="balanced")
    else:
        svm = SVC(kernel="rbf", C=c, gamma=gamma, class_weight="balanced")
    return make_pipeline(StandardScaler(), svm)


def _picture_scores(scores, picture, count):
    """Highest region score of each picture (no region = very normal)."""
    best = np.full(count, -10.0)
    np.maximum.at(best, picture, scores)
    return best


def _best_threshold(best, truth):
    """Alarm level with the best balanced accuracy ((sensitivity + specificity) / 2)."""
    options = np.unique(np.r_[best, 0.0])
    def balanced(t):
        said = best > t
        sens = (said & (truth == 1)).sum() / max(1, (truth == 1).sum())
        spec = (~said & (truth == 0)).sum() / max(1, (truth == 0).sum())
        return (sens + spec) / 2
    values = [balanced(t) for t in options]
    i = int(np.argmax(values))
    # between this score and the next one up: a safer level for new pictures
    above = options[options > options[i]]
    return float((options[i] + above[0]) / 2 if above.size else options[i]), values[i]


def choose(X, y, picture, truth, groups, train_pics):
    """Pick (C, gamma, alarm level) by inner patient-wise cross-validation."""
    rows = np.isin(picture, train_pics)
    patients = np.array([groups[p] for p in train_pics])
    folds = GroupKFold(n_splits=min(INNER_FOLDS, len(set(patients))))
    best = None
    for c, gamma in GRID:
        scores = np.full(len(y), np.nan)
        for fit_p, val_p in folds.split(train_pics, groups=patients):
            fit = np.isin(picture, train_pics[fit_p])
            val = np.isin(picture, train_pics[val_p])
            if len(set(y[fit])) < 2:
                continue
            scores[val] = _model(c, gamma).fit(X[fit], y[fit]).decision_function(X[val])
        ok = rows & ~np.isnan(scores)
        pic_best = _picture_scores(scores[ok], picture[ok], len(truth))[train_pics]
        threshold, value = _best_threshold(pic_best, truth[train_pics])
        if best is None or value > best[0]:
            best = (value, c, gamma, threshold)
    return best[1], best[2], best[3]


def cross_validate(X, y, picture, overlap, area, local, pictures):
    count = len(pictures)
    truth = np.array([p["truth"] for p in pictures])
    groups = np.array([p["case"] for p in pictures])
    region_scores = np.full(len(y), np.nan)
    thresholds = np.zeros(count)
    folds = GroupKFold(n_splits=OUTER_FOLDS)
    for k, (train_pics, test_pics) in enumerate(folds.split(np.arange(count), groups=groups), 1):
        c, gamma, threshold = choose(X, y, picture, truth, groups, train_pics)
        train = np.isin(picture, train_pics)
        test = np.isin(picture, test_pics)
        model = _model(c, gamma).fit(X[train], y[train])
        region_scores[test] = model.decision_function(X[test])
        thresholds[test_pics] = threshold
        print(f"  fold {k}: tested on patients {sorted(set(groups[test_pics]))} "
              f"(C={c}, gamma={gamma}, alarm level {threshold:+.2f})", flush=True)

    rows = []
    for i, p in enumerate(pictures):
        mine = picture == i
        flagged = mine & (region_scores > thresholds[i])
        on = int(overlap[flagged].sum())
        dice = (2 * on / max(1, area[flagged].sum() + p["truth_area"])) if p["truth"] else None
        rows.append({"file": p["file"], "case": p["case"], "truth": p["truth"],
                     "verdict": int(flagged.any()),
                     "right_spot": int(bool(p["truth"] and (overlap[flagged] > 0).any())),
                     "dice": None if dice is None else round(dice, 4),
                     "tumour_mm2": p["tumour_mm2"], "regions": int(mine.sum()),
                     "abnormal_regions": int(flagged.sum()),
                     "flagged": ";".join(str(k) for k in local[flagged])})
    return rows


# ---------------------------------------------------------------- 3. final model
def train_final(X, y, picture, pictures):
    import joblib
    truth = np.array([p["truth"] for p in pictures])
    groups = np.array([p["case"] for p in pictures])
    c, gamma, threshold = choose(X, y, picture, truth, groups, np.arange(len(pictures)))
    model = _model(c, gamma).fit(X, y)
    REAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "features": FEATURE_NAMES,
                 "C": c, "gamma": gamma, "patients": len(set(groups)),
                 "pictures": len(pictures), "regions": int(len(y)),
                 "tumour_regions": int(y.sum()), "date": time.strftime("%Y-%m-%d"),
                 "X": X, "y": y},
                REAL_MODEL_PATH)
    return c, gamma, threshold


def main():
    import shutil
    RESULTS.mkdir(parents=True, exist_ok=True)
    # keep the first test (synthetic SVM) as the "before" numbers
    for name in ("summary.json", "results.csv"):
        old, keep = RESULTS / name, RESULTS / f"baseline_{name}"
        if old.exists() and not keep.exists():
            shutil.move(old, keep)

    print("1. Regions of every picture (steps 1-7)")
    X, y, picture, overlap, area, local, pictures = collect()
    print(f"   {len(y)} regions, {int(y.sum())} on a tumour, from {len(pictures)} pictures")

    print("2. Honest test: patient-wise 5-fold cross-validation")
    rows = cross_validate(X, y, picture, overlap, area, local, pictures)
    summary = summarise(rows)
    summary.update({"date": time.strftime("%Y-%m-%d"),
                    "method": "patient-wise 5-fold cross-validation",
                    "regions": int(len(y)), "tumour_regions": int(y.sum()),
                    "features": FEATURE_NAMES})
    with open(RESULTS / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("3. Final model on all patients")
    c, gamma, threshold = train_final(X, y, picture, pictures)
    summary["final_model"] = {"C": c, "gamma": gamma, "threshold": round(threshold, 3)}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"   saved {REAL_MODEL_PATH.relative_to(config.ROOT_DIR)} "
          f"(C={c}, gamma={gamma}, alarm level {threshold:+.2f})")

    c = summary["confusion"]
    print(f"\nCross-validated on {summary['pictures']} pictures of {summary['patients']} patients")
    print(f"  found {c['tp']}, missed {c['fn']}, false alarms {c['fp']}, all-clear {c['tn']}")
    for key in ("accuracy", "sensitivity", "specificity", "precision", "right_spot"):
        r = summary[key]
        print(f"  {key:<12} {r['value']} %  (95 % CI {r['ci95'][0]}-{r['ci95'][1]})")
    print("  Dice median", summary["dice_median"])
    for band in summary["by_size"]:
        print(f"  {band['band']:<24} {band['hits']}/{band['total']}")


if __name__ == "__main__":
    main()
