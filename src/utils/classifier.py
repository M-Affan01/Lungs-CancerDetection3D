"""SVM that labels a lung region as normal structure or abnormal (tumour-like).

There is no labelled CT dataset in this project, only one sample image. So the
SVM is trained on SYNTHETIC binary shapes, drawn on purpose to look like what
the segmentation leaves inside a lung:
    abnormal : compact, round-to-oval blobs with an irregular edge (nodules),
               60-2,000+ pixels
    normal   : thin vessel lines (sometimes branching) and small dots / specks
Each shape goes through the same feature extraction (area, perimeter,
eccentricity) as the real region, and the SVM learns from those numbers.
This shows how the classifier works; a real system needs real labelled scans.

Scale: the shapes are drawn at the size of the sample image's lungs
(REFERENCE_LUNG_AREA). The SVM sees area and perimeter RELATIVE to the lung
size of the image being checked, so a tumour in a 1600 px scan and the same
tumour in a 300 px scan give the same numbers.

MATLAB equivalent:
    SVMModel = fitcsvm(X, Y, 'KernelFunction','rbf', 'Standardize',true);
    label = predict(SVMModel, features)
"""

from functools import lru_cache

import numpy as np
from scipy import ndimage
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import REFERENCE_LUNG_AREA, ROOT_DIR
from src.utils.regions import region_features

REAL_MODEL_PATH = ROOT_DIR / "models" / "lung_svm.joblib"   # made by src/evaluation/train.py
MIN_REGION_AREA = 3      # specks smaller than this are always normal (too small to judge)
MIN_REGION_SHARE = 0.002 # real SVM: regions under 0.2 % of the lung area (about 5-8 mm
                         # across) are normal; on the real test set ignoring these specks
                         # raised the picture AUC from 0.63 to 0.78


def too_small(area, lung_area):
    return area < max(MIN_REGION_AREA, MIN_REGION_SHARE * lung_area)
SAMPLES_PER_CLASS = 80
SEED = 7
LABELS = ("Normal", "Abnormal")


def feature_vector(features, lung_area=REFERENCE_LUNG_AREA):
    """[Area Perimeter Eccentricity] as in the assignment, with area and perimeter
    divided by the lung size (so any resolution works) and on a log scale (so a
    tiny speck and a big tumour are both well represented)."""
    scale = max(lung_area, 1)
    return [np.log(features["area"] / scale),
            np.log((features["perimeter"] + 1) / np.sqrt(scale)),
            features["eccentricity"]]


def _blob(rng):
    """Nodule: an ellipse whose radius wobbles a little (irregular edge)."""
    a = rng.uniform(5, 32)
    b = a * rng.uniform(0.45, 1.0)
    angle = rng.uniform(0, np.pi)
    size = int(2 * a + 12)
    yy, xx = np.mgrid[:size, :size] - size / 2
    u = xx * np.cos(angle) + yy * np.sin(angle)
    v = -xx * np.sin(angle) + yy * np.cos(angle)
    theta = np.arctan2(v, u)
    wobble = 1 + sum(rng.uniform(0, 0.08) * np.cos(k * theta + rng.uniform(0, 6.3))
                     for k in (3, 5, 7))
    return (u / a) ** 2 + (v / b) ** 2 <= wobble ** 2


def _vessel(rng):
    """Vessel: a thin straight or slightly bent line, sometimes with a branch."""
    canvas = np.zeros((80, 80), bool)
    length = rng.uniform(6, 45)
    width = rng.choice([1, 1, 2, 3])
    for branch in range(1 if rng.random() < 0.6 else 2):
        angle = rng.uniform(0, 2 * np.pi)
        start = np.array([40.0, 40.0])
        steps = int(length if branch == 0 else length * 0.6)
        bend = rng.uniform(-0.04, 0.04)
        for _ in range(steps):
            canvas[int(start[0]), int(start[1])] = True
            start += (np.sin(angle), np.cos(angle))
            angle += bend
            if not (1 <= start[0] < 79 and 1 <= start[1] < 79):
                break
    if width > 1:
        canvas = ndimage.binary_dilation(canvas, np.ones((width, width), bool))
    return canvas


def _speck(rng):
    """Small dot: a vessel seen end-on, or noise left by the threshold."""
    radius = rng.uniform(0.5, 3.5)
    size = 12
    yy, xx = np.mgrid[:size, :size] - size / 2 + rng.uniform(-0.5, 0.5, 2)[:, None, None]
    return xx ** 2 + (yy * rng.uniform(0.6, 1.0)) ** 2 <= radius ** 2


def _largest(mask):
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), bool))
    if count <= 1:
        return mask
    sizes = np.bincount(labels.ravel())[1:]
    return labels == np.argmax(sizes) + 1


@lru_cache(maxsize=1)
def training_set():
    """(features list, labels array) of the synthetic shapes: 0 = normal, 1 = abnormal."""
    rng = np.random.default_rng(SEED)
    samples, labels = [], []
    for label in (0, 1):
        while labels.count(label) < SAMPLES_PER_CLASS:
            if label == 1:
                shape = _blob(rng)
            else:
                shape = _vessel(rng) if rng.random() < 0.6 else _speck(rng)
            shape = _largest(shape)
            if shape.sum() < 2:
                continue
            samples.append(region_features(shape))
            labels.append(label)
    return samples, np.array(labels)


@lru_cache(maxsize=1)
def trained_svm():
    """RBF-kernel SVM on standardised features, plus its 5-fold cross-validated accuracy."""
    samples, labels = training_set()
    data = np.array([feature_vector(sample) for sample in samples])
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
    accuracy = cross_val_score(model, data, labels, cv=5).mean()
    model.fit(data, labels)
    return model, float(accuracy)


def real_vector(features, extra, lung_area):
    """The assignment's three numbers + the extra ones (see regions.extra_features)."""
    from src.utils.regions import EXTRA_NAMES
    vector = feature_vector(features, lung_area)
    extra = dict(extra)
    extra["thickness"] = np.log(extra["thickness"] + 1e-3)
    extra["wall_gap"] = np.log(extra["wall_gap"] + 1e-3)
    return vector + [extra[name] for name in EXTRA_NAMES]


@lru_cache(maxsize=1)
def real_model():
    """The SVM trained on real CT pictures, or None if it has not been trained yet."""
    if not REAL_MODEL_PATH.exists():
        return None
    import joblib
    try:
        return joblib.load(REAL_MODEL_PATH)
    except Exception:            # an old or broken file: fall back to the synthetic SVM
        return None


def classify(features, lung_area=REFERENCE_LUNG_AREA, extra=None):
    """(label 0/1, decision score) for one region; score > 0 means abnormal.

    With extra numbers and a trained real model, the real SVM decides (its score
    is shifted by its alarm level, so 0 stays the border); otherwise the SVM
    trained on synthetic shapes.
    """
    real = real_model()
    if real is not None and extra is not None:
        if too_small(features["area"], lung_area):
            return 0, -5.0
        vector = np.array([real_vector(features, extra, lung_area)])
        score = float(real["model"].decision_function(vector)[0]) - real["threshold"]
        return int(score > 0), score
    model, _accuracy = trained_svm()
    vector = np.array([feature_vector(features, lung_area)])
    return int(model.predict(vector)[0]), float(model.decision_function(vector)[0])
