"""Step 6 - Image segmentation with Otsu's global threshold.

MATLAB:
    S = imread('K.png');          % the contrast-enhanced image from Step 4
    level = graythresh(S)
    BW = imbinarize(S,level);
    figure, imshow(BW)

graythresh picks the gray level that best splits the histogram into a dark
and a bright class (Otsu's method) and returns it scaled to 0-1.
imbinarize makes every pixel above level*255 white (1) and the rest black (0).
"""

import numpy as np
from scipy import ndimage

from src.steps.step4_contrast import describe
from src.utils.histogram import compute_histogram, graythresh, imbinarize
from src.utils.plotting import (draw_threshold_histogram, show_binary, show_gray,
                                show_overlay)

SUMMARY = "Split the image into black and white with Otsu's automatic threshold."

EXPLANATION = (
    "<b>Segmentation</b> separates the parts of an image we care about. Here a single "
    "<b>threshold</b> is used: every pixel brighter than it becomes <b>white (1)</b>, "
    "every other pixel <b>black (0)</b>.<br><br>"
    "<b>graythresh</b> finds the threshold automatically with <b>Otsu's method</b>: it "
    "tries all 256 levels and keeps the one that makes the dark group and the bright "
    "group as different as possible (largest between-class variance). On a histogram "
    "with two peaks this lands in the valley between them. It returns the level scaled "
    "to 0–1, so the gray level is <i>level × 255</i>.<br><br>"
    "In <b>BW</b> the body tissue and bone are white, while the lungs (air) and the "
    "background are black. The <b>tumour</b> is dense tissue inside the lung, so it "
    "shows up as a separate white blob in a black lung. Step 7 uses morphology to "
    "clean this mask and pull the tumour region out."
)

MATLAB_CODE = """S = K;                 % assignment: S = imread('K.png');
level = graythresh(S)  % Otsu level, 0-1
BW = imbinarize(S,level);
figure, imshow(BW)
% white (1): pixels > level*255
% black (0): the rest"""

VIEWS = ["Compare", "Overlay", "Threshold"]

REQUIRES = ["K"]
PRODUCES = ["S", "level", "level_em", "BW"]

EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)   # MATLAB's default for 2-D images


def run(results):
    image = results["K"]                  # S = K
    level, effectiveness = graythresh(image)
    return {"S": image, "level": level, "level_em": effectiveness,
            "BW": imbinarize(image, level)}


def white_objects(mask):
    """Sizes (in pixels) of the separate white regions, largest first (8-connected)."""
    labels, count = ndimage.label(mask, structure=EIGHT_CONNECTED)
    return np.sort(np.bincount(labels.ravel())[1:])[::-1] if count else np.array([], int)


def plot(figure, results, view="Compare"):
    image, mask, level = results["S"], results["BW"], results["level"]
    grid = figure.add_gridspec(1, 2, width_ratios=[1, 1] if view != "Threshold" else [1, 1.7])
    threshold = level * 255
    if view == "Compare":
        left = figure.add_subplot(grid[0])
        show_gray(left, image, f"Enhanced image (S = K, {describe(results['K_params'])})")
        right = figure.add_subplot(grid[1], sharex=left, sharey=left)
        show_binary(right, mask, f"Segmented (BW, level = {level:.4f})")
    elif view == "Overlay":
        left = figure.add_subplot(grid[0])
        show_binary(left, mask, f"Segmented (BW, level = {level:.4f})")
        right = figure.add_subplot(grid[1], sharex=left, sharey=left)
        show_overlay(right, image, mask, "White part of BW over the image")
    else:
        show_binary(figure.add_subplot(grid[0]), mask, f"Segmented (BW, level = {level:.4f})")
        draw_threshold_histogram(
            figure, grid[1], compute_histogram(image), threshold,
            ("Black in BW (lungs, air)", "White in BW (tissue, bone)"),
            "Histogram of S split by the threshold")


def stats(results):
    image, mask, level = results["S"], results["BW"], results["level"]
    objects = white_objects(mask)
    dark_mean = image[~mask].mean() if (~mask).any() else 0
    bright_mean = image[mask].mean() if mask.any() else 0
    return [
        ("level", f"{level:.4f}",
         "What MATLAB's graythresh(S) prints: the Otsu threshold scaled to 0–1."),
        ("Threshold", f"{level * 255:g}",
         "The same threshold as a gray level (level × 255). Pixels above it become white."),
        ("Separability", f"{results['level_em']:.4f}",
         "MATLAB's effectiveness metric ([level, EM] = graythresh(S)): 1 = the two classes "
         "separate perfectly, 0 = not at all."),
        ("White pixels", f"{mask.mean() * 100:.1f} %",
         "Share of BW that is white (1): body tissue, bone and the tumour."),
        ("Black mean", f"{dark_mean:.1f}",
         "Average gray level of the pixels that became black (lungs, air)."),
        ("White mean", f"{bright_mean:.1f}",
         "Average gray level of the pixels that became white (tissue, bone)."),
        ("White objects", f"{len(objects):,}",
         "Separate white regions in BW (8-connected). Many are tiny specks or vessels "
         "that morphology in Step 7 removes."),
        ("Largest object", f"{int(objects[0]) if len(objects) else 0:,} px",
         "Area of the biggest white region: the body around the lungs."),
    ]
