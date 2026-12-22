"""Step 8 - Feature extraction and SVM classification.

MATLAB:
    stats = regionprops(tumour, 'Area', 'Perimeter', 'Eccentricity');
    SVMModel = fitcsvm(X, Y, 'KernelFunction','rbf', 'Standardize',true);
    label = predict(SVMModel, features)

Every white region inside the lungs (BW1) is a candidate. Each gets the three
features; the SVM labels it normal (vessel, speck) or abnormal (tumour-like).
The image is abnormal if any candidate is abnormal.

The SVM: trained on real CT pictures of 25 lung-cancer patients when
models/lung_svm.joblib exists (py -m src.evaluation.train), with six extra
numbers per region (brightness, texture, thickness, solidity, circularity, gap
to the lung wall); otherwise trained on synthetic shapes (src/utils/classifier.py).
"""

from src.utils.classifier import (SAMPLES_PER_CLASS, classify, real_model, too_small,
                                  trained_svm, training_set)
from src.utils.plotting import (draw_feature_scatter, draw_real_scatter,
                                show_classified_regions, show_region_measure)
from src.utils.regions import extra_features, region_features, split_regions

SUMMARY = "Measure the tumour's area, perimeter and eccentricity, then let an SVM decide."

EXPLANATION = (
    "<b>Feature extraction</b> turns a region into numbers:<br>"
    "• <b>Area</b>: number of pixels.<br>"
    "• <b>Perimeter</b>: length of the traced boundary (1 per straight step, √2 per "
    "diagonal step), as MATLAB's regionprops does.<br>"
    "• <b>Eccentricity</b>: shape of the ellipse with the same spread as the region. "
    "0 = circle, close to 1 = long and thin.<br><br>"
    "Every white region inside the lungs is checked. Vessels are thin (high "
    "eccentricity) or tiny; a tumour is a large, compact blob. Size is measured "
    "<b>relative to the lung area</b>, so the result does not depend on the image "
    "resolution.<br><br>"
    "An <b>SVM</b> (support vector machine) learns the border between the two classes "
    "from labelled examples, then labels new regions. If any region is abnormal, the "
    "scan is classified <b>abnormal (cancerous)</b>.<br><br>"
    "<b>Trained on real CT scans.</b> The SVM learned from 1,100 regions of 300 real CT "
    "pictures of 25 lung-cancer patients, labelled by the tumours experts drew "
    "(Medical Segmentation Decathlon). Besides the three numbers above it uses six "
    "more, because shape alone could not tell a tumour from a vessel well enough:<br>"
    "• <b>Brightness</b> and <b>texture</b> (mean and spread of the gray levels)<br>"
    "• <b>Thickness</b>: the widest part; vessels are thin, tumours thick<br>"
    "• <b>Solidity</b> and <b>circularity</b>: how full and how round the region is<br>"
    "• <b>Gap to the lung wall</b><br>"
    "Specks smaller than 0.2 % of the lung area (about 5–8 mm) are too small to judge "
    "and count as normal. Its accuracy was tested on patients it never saw: see the "
    "numbers below."
)

MATLAB_CODE = """% features of each region inside the lung mask
stats = regionprops(BW1 & BW, 'Area', 'Perimeter', 'Eccentricity');
L = nnz(BW1);   % lung area: makes the features independent of image size
F = [log([stats.Area]'/L) log(([stats.Perimeter]'+1)/sqrt(L)) [stats.Eccentricity]'];
% six more numbers per region (trained SVM on real CT pictures)
more = regionprops(BW1 & BW, J, 'MeanIntensity', 'PixelValues', 'Solidity');
D = bwdist(~(BW1 & BW));  W = bwdist(~BW1);   % thickness, gap to the lung wall
F = [F, brightness, texture, log(thickness), solidity, circularity, log(wallGap)];
keep = [stats.Area]' >= 0.002 * L;   % specks under 0.2 % of the lung: normal
% X, Y: features and labels (0 normal, 1 tumour) of 1,100 real CT regions
SVMModel = fitcsvm(X, Y, 'KernelFunction', {kernel}, ...
                   'BoxConstraint', {C}, 'Standardize', true, 'ClassNames', [0 1]);
[label, score] = predict(SVMModel, F);
isAbnormal = any(label == 1)
% tumour features, as in the assignment
regionprops(tumour, 'Area', 'Perimeter', 'Eccentricity')"""

SYNTHETIC_CODE = """% features of each region inside the lung mask
stats = regionprops(BW1 & BW, 'Area', 'Perimeter', 'Eccentricity');
L = nnz(BW1);   % lung area: makes the features independent of image size
F = [log([stats.Area]'/L) log(([stats.Perimeter]'+1)/sqrt(L)) [stats.Eccentricity]'];
% X, Y: the same features and labels (0 normal, 1 abnormal) of training regions
SVMModel = fitcsvm(X, Y, 'KernelFunction','rbf', 'Standardize',true);
[label, score] = predict(SVMModel, F);
isAbnormal = any(label == 1)
% tumour features, as in the assignment
regionprops(tumour, 'Area', 'Perimeter', 'Eccentricity')"""


def matlab_code(params=None, results=None):
    """The code of the SVM in use (trained on real CT pictures, or synthetic)."""
    model = real_model()
    if model is None:
        return SYNTHETIC_CODE
    gamma = model["gamma"]
    kernel = ("'polynomial', 'PolynomialOrder', 2" if gamma == "poly2" else
              "'rbf', 'KernelScale', " + ("'auto'" if gamma == "scale"
                                          else f"{1 / float(gamma) ** 0.5:.3f}"))
    return MATLAB_CODE.replace("{kernel}", kernel).replace("{C}", f"{model['C']:g}")


VIEWS = ["Features", "Classification"]

REQUIRES = ["tumour", "BW1", "BW"]
PRODUCES = ["features", "regions", "verdict", "lung_area"]


def run(results):
    regions = []
    lungs = results["BW1"]
    lung_area = int(lungs.sum())
    real = real_model() is not None
    for mask, offset in split_regions(lungs & results["BW"]):
        features = region_features(mask, offset)
        extra = None
        if real and not too_small(features["area"], lung_area):
            extra = extra_features(mask, offset, results, features)
            features.update(extra)
        label, score = classify(features, lung_area, extra if real else None)
        regions.append((features, label, score))
    for key in ("_air_level", "_lung_depth"):      # helpers of extra_features
        results.pop(key, None)
    tumour = results["tumour"]
    features = region_features(tumour) if tumour.any() else None
    # None = no lungs found, so no decision (the picture may not be a chest CT)
    verdict = int(any(label for _f, label, _s in regions)) if lung_area else None
    return {"features": features, "regions": regions, "verdict": verdict,
            "lung_area": lung_area}


def plot(figure, results, view="Features"):
    grid = figure.add_gridspec(1, 2, width_ratios=[1, 1.3] if view != "Features" else [1, 1])
    regions = [(features, label) for features, label, _score in results["regions"]]
    if view == "Features":
        if results["features"] is None:
            figure.text(0.5, 0.5, "No tumour region found", ha="center", color="#64748b")
            return
        whole = figure.add_subplot(grid[0])
        show_classified_regions(whole, results["S"], regions[:1], "Tumour region")
        show_region_measure(figure.add_subplot(grid[1]), results["S"], results["features"],
                            title="Boundary (perimeter) and same-moment ellipse")
    else:
        show_classified_regions(figure.add_subplot(grid[0]), results["S"], regions,
                                f"{len(regions)} regions checked · "
                                f"{verdict_text(results['verdict']).lower()}")
        model = real_model()
        if model is not None and "X" in model:
            draw_real_scatter(figure.add_subplot(grid[1]), model["X"], model["y"], regions,
                              results["lung_area"],
                              f"Real CT training regions ({model['patients']} patients) "
                              "and this image's")
        else:
            samples, labels = training_set()
            draw_feature_scatter(figure.add_subplot(grid[1]), samples, labels, regions,
                                 results["lung_area"],
                                 "SVM training shapes and this image's regions")


def verdict_text(verdict):
    return {None: "No lungs found", 0: "Normal", 1: "Abnormal"}[verdict]


def stats(results):
    features = results["features"] or {"area": 0, "perimeter": 0.0, "eccentricity": 0.0}
    regions = results["regions"]
    abnormal = [score for _f, label, score in regions if label]
    best = max((score for _f, _l, score in regions), default=0.0)
    _model, accuracy = trained_svm()
    verdict = results["verdict"]
    return _basic_stats(features, verdict, best, regions, abnormal, accuracy) + _tested_stats()


def _tested_stats():
    """How the whole program did on real CT pictures (see src/evaluation), if tested."""
    from src.evaluation.evaluate import load_summary
    summary = load_summary()
    if not summary:
        return []
    return [
        ("Tested accuracy", f"{summary['accuracy']['value']:.1f} %",
         f"Steps 1-8 on {summary['pictures']} real CT pictures of {summary['patients']} "
         "lung-cancer patients, compared with tumours drawn by experts. Each patient was "
         "judged by an SVM trained only on the other patients (patient-wise 5-fold "
         "cross-validation), so these are fair numbers for new patients."
         if "method" in summary else
         f"Steps 1-8 on {summary['pictures']} real CT pictures of {summary['patients']} "
         "lung-cancer patients, compared with tumours drawn by experts."),
        ("Tested sensitivity", f"{summary['sensitivity']['value']:.1f} %",
         "Share of real tumour pictures called abnormal (missed tumours lower it)."),
        ("Tested specificity", f"{summary['specificity']['value']:.1f} %",
         "Share of real tumour-free pictures called normal (false alarms lower it)."),
    ]


def _basic_stats(features, verdict, best, regions, abnormal, accuracy):
    return [
        ("Area", f"{features['area']:,}",
         "Pixels in the tumour region. Assignment sample: 1793 (its image is larger)."),
        ("Perimeter", f"{features['perimeter']:.4f}",
         "Length of the traced boundary. Assignment sample: 161.6980."),
        ("Eccentricity", f"{features['eccentricity']:.4f}",
         "0 = circle, 1 = line. Assignment sample: 0.7319."),
        ("Result", verdict_text(verdict),
         "SVM decision for the whole scan: abnormal (cancerous) if any region inside "
         "the lungs is classified abnormal. 'No lungs found' means Step 7 found no lung "
         "regions, so there is nothing to classify (is it a chest CT?)."),
        ("SVM score", f"{best:+.2f}",
         "Highest decision value of all regions: above 0 = abnormal side of the border, "
         "further from 0 = more certain."),
        ("Regions checked", f"{len(regions)} ({len(abnormal)} abnormal)",
         "White regions inside the lung mask that went through the SVM."),
    ] + _training_stats(accuracy)


def _training_stats(accuracy):
    model = real_model()
    if model is None:
        return [
            ("Training set", f"{2 * SAMPLES_PER_CLASS} synthetic",
             f"{SAMPLES_PER_CLASS} nodule-like and {SAMPLES_PER_CLASS} vessel/speck shapes, "
             "generated by the app (no real SVM trained yet: py -m src.evaluation.train)."),
            ("CV accuracy", f"{accuracy * 100:.1f} %",
             "5-fold cross-validated accuracy on the synthetic training shapes."),
        ]
    return [
        ("Training set", f"{model['regions']:,} real regions",
         f"From {model['pictures']} CT pictures of {model['patients']} lung-cancer patients "
         f"({model['tumour_regions']} on a tumour drawn by experts)."),
        ("SVM settings", f"degree-2 polynomial, C = {model['C']:g}" if model["gamma"] == "poly2"
         else f"RBF, C = {model['C']:g}, gamma = {model['gamma']}",
         "Kernel = the shape of the border between normal and tumour; a degree-2 "
         "polynomial is a smooth curved border. C (how strictly it follows the training "
         "examples) was chosen by cross-validation on the training patients."),
    ]
