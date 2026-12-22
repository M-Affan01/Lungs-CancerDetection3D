"""Step 5 - Histogram after contrast enhancement.

MATLAB:
    imhist(K)
"""

import numpy as np

from src.steps.step4_contrast import describe
from src.utils.histogram import compute_histogram, find_peaks, unevenness
from src.utils.plotting import (draw_cumulative, draw_histogram,
                                draw_histogram_comparison, show_gray)

SUMMARY = "See how contrast enhancement moved and reshaped the histogram."

EXPLANATION = (
    "This is the histogram of the enhanced image <b>K</b>. Compare it with the "
    "original from Step 2 in <b>Before vs after</b>.<br><br>"
    "<b>Gamma, full range</b> (the assignment): γ below 1 lifts dark levels the most, "
    "so the lung peak moves far to the right and the bright peak only a little.<br>"
    "<b>Gamma, auto stretch</b>: the 1% point becomes 0, so every level below it piles "
    "up at 0, and a lung peak close to it moves <i>left</i> (darker).<br>"
    "<b>histeq</b>: levels are spread so every part of the gray range gets about the "
    "same number of pixels.<br><br>"
    "Gamma and stretch only move whole bins along a curve: they never split a bin. "
    "Where the curve is steep, neighbouring levels land far apart and the histogram "
    "looks like a <b>comb</b>. This is why imadjust cannot make the histogram evenly "
    "spread. The <b>Cumulative</b> view shows it: an even histogram follows the "
    "dashed diagonal."
)

MATLAB_CODE = """imhist(K)"""

VIEWS = ["Enhanced", "Before vs after", "Cumulative"]

REQUIRES = ["I", "K"]
PRODUCES = ["K_hist"]


def run(results):
    return {"K_hist": compute_histogram(results["K"])}


def plot(figure, results, view="Enhanced"):
    enhanced = results["K_hist"]
    label = describe(results["K_params"])
    grid = figure.add_gridspec(1, 2, width_ratios=[1, 1.7])
    show_gray(figure.add_subplot(grid[0]), results["K"], f"Contrast enhanced ({label})")
    if view == "Enhanced":
        dark, bright = find_peaks(enhanced)
        draw_histogram(figure, grid[1], enhanced, "Histogram of enhanced image",
                       peaks=[(dark, "Lungs (air)"), (bright, "Tissue / bone")],
                       mean=float(results["K"].mean()))
    elif view == "Before vs after":
        draw_histogram_comparison(
            figure, grid[1],
            [("Original (I)", compute_histogram(results["I"])), ("Enhanced (K)", enhanced)],
            "Histogram before vs after")
    else:
        draw_cumulative(
            figure, grid[1],
            [("Original (I)", compute_histogram(results["I"])), ("Enhanced (K)", enhanced)],
            "Cumulative histogram")


def stats(results):
    original, enhanced = compute_histogram(results["I"]), results["K_hist"]
    image, before = results["K"], results["I"]
    dark_before, bright_before = find_peaks(original)
    dark_after, bright_after = find_peaks(enhanced)
    return [
        ("Mean", f"{image.mean():.2f}",
         f"Average gray level of K (original: {before.mean():.2f}). Higher = brighter."),
        ("Unevenness", f"{unevenness(original):.1f} → {unevenness(enhanced):.1f} %",
         "How far the histogram is from perfectly flat, before → after: the largest "
         "gap between the cumulative curve and the diagonal (0 = perfectly even). "
         "histeq brings it close to 0; gamma cannot."),
        ("Dark peak", f"{dark_before} → {dark_after}",
         "Most common dark level (lungs), before → after."),
        ("Bright peak", f"{bright_before} → {bright_after}",
         "Most common bright level (tissue / bone), before → after."),
        ("Peak gap", f"{bright_before - dark_before} → {bright_after - dark_after}",
         "Distance between the two peaks. Larger = lungs and tissue are easier to tell "
         "apart."),
        ("Levels used", f"{int((enhanced > 0).sum())} / 256",
         f"Gray levels that occur in K (original: {int((original > 0).sum())}). "
         "A point operation can only merge levels, never create new ones."),
        ("Std. deviation", f"{image.std():.2f}",
         f"Spread of gray levels in K (original: {before.std():.2f})."),
        ("Dark pixels", f"{(image < 128).mean() * 100:.1f} %",
         f"Share of K below level 128 (original: {(before < 128).mean() * 100:.1f} %)."),
    ]
