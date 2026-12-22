"""Step 2 - Histogram of the original image.

MATLAB:
    imhist(I)
"""

import numpy as np

from src.utils.histogram import compute_histogram, find_peaks
from src.utils.plotting import draw_histogram, show_gray

SUMMARY = "Count how many pixels have each gray level (0-255) in the original image."

EXPLANATION = (
    "A <b>histogram</b> shows how many pixels have each gray level, "
    "from 0 (black) to 255 (white).<br><br>"
    "This CT image has <b>two peaks</b>: a dark peak from the air-filled "
    "<b>lungs</b> and a bright peak from <b>body tissue and bone</b>. "
    "The valley between them is what thresholding (Step 6) uses to "
    "separate the lungs from the rest of the image."
)

MATLAB_CODE = """imhist(I)"""

REQUIRES = ["I"]
PRODUCES = ["I_hist"]


def run(results):
    return {"I_hist": compute_histogram(results["I"])}


def plot(figure, results):
    counts = results["I_hist"]
    dark, bright = find_peaks(counts)
    grid = figure.add_gridspec(1, 2, width_ratios=[1, 1.7])
    show_gray(figure.add_subplot(grid[0]), results["I"], "Original image")
    draw_histogram(figure, grid[1], counts, "Histogram of image",
                   peaks=[(dark, "Lungs (air)"), (bright, "Tissue / bone")],
                   mean=float(results["I"].mean()))


def stats(results):
    """(label, value, hint) - the hint is shown as a tooltip in the app."""
    image, counts = results["I"], results["I_hist"]
    dark, bright = find_peaks(counts)
    dark_share = counts[:128].sum() / image.size * 100
    return [
        ("Mean", f"{image.mean():.2f}",
         "Average gray level of all pixels (dashed line on the chart)."),
        ("Median", f"{np.median(image):.0f}",
         "Half of the pixels are darker than this level, half are brighter."),
        ("Std. deviation", f"{image.std():.2f}",
         "How spread out the gray levels are. High = strong contrast."),
        ("Range", f"{int(image.min())} – {int(image.max())}",
         "Darkest and brightest gray level in the image."),
        ("Dark peak", f"{counts[dark]:,} px",
         f"Most common dark level is {dark}: the air inside the lungs."),
        ("Bright peak", f"{counts[bright]:,} px",
         f"Most common bright level is {bright}: body tissue and bone."),
        ("Dark pixels", f"{dark_share:.1f} %",
         "Share of pixels below level 128."),
        ("Bright pixels", f"{100 - dark_share:.1f} %",
         "Share of pixels at level 128 or above."),
    ]
