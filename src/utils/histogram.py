"""Histogram helpers shared by several steps (2, 5 and 6)."""

import numpy as np


def compute_histogram(image):
    """256-bin histogram of a uint8 image (same as MATLAB imhist(I))."""
    return np.bincount(image.ravel(), minlength=256)


def otsu_level(counts):
    """Otsu's threshold as a gray level 0-255 (MATLAB: graythresh(I) * 255).

    Picks the level that best separates the histogram into a dark and a bright
    class (maximum between-class variance). MATLAB takes the first maximum,
    and so does np.argmax.
    """
    p = counts / counts.sum()
    omega = np.cumsum(p)                    # share of pixels at or below each level
    mu = np.cumsum(p * np.arange(256))      # their mean (unnormalised)
    mu_total = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu_total * omega - mu) ** 2 / (omega * (1 - omega))
    between = np.nan_to_num(between, nan=0.0, posinf=0.0)
    return int(np.argmax(between))


def graythresh(image):
    """MATLAB [level, EM] = graythresh(I) for a uint8 image.

    level : Otsu threshold scaled to 0-1 (gray level = level * 255)
    EM    : effectiveness metric 0-1, how well the two classes separate
    Like MATLAB, ties are resolved by taking the mean of all best levels.
    """
    counts = compute_histogram(image)
    p = counts / counts.sum()
    levels = np.arange(256)
    omega = np.cumsum(p)
    mu = np.cumsum(p * levels)
    mu_total = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu_total * omega - mu) ** 2 / (omega * (1 - omega))
    between = np.where(np.isfinite(between), between, -np.inf)   # MATLAB max skips NaN
    best = between.max()
    if not np.isfinite(best):
        return 0.0, 0.0
    index = float(np.mean(np.flatnonzero(between == best)))
    total_variance = float(np.sum(p * (levels - mu_total) ** 2))
    return index / 255, float(best / total_variance) if total_variance else 0.0


def imbinarize(image, level):
    """MATLAB imbinarize(I, level): white (True) where the pixel is above level * 255."""
    return image > level * 255


def find_peaks(counts):
    """Highest bin on each side of the Otsu valley: (dark peak, bright peak).

    Splitting at the valley (not at a fixed 128) keeps working after a
    contrast change moves the peaks.
    """
    split = min(otsu_level(counts), len(counts) - 2)   # keep both sides non-empty
    dark = int(np.argmax(counts[:split + 1]))
    bright = split + 1 + int(np.argmax(counts[split + 1:]))
    return dark, bright


def unevenness(counts):
    """How far a histogram is from perfectly flat, in % of pixels (0 = flat).

    Largest gap between the cumulative histogram and the straight diagonal a
    perfectly even histogram would give (the Kolmogorov-Smirnov distance).
    """
    cdf = np.cumsum(counts) / counts.sum()
    even = np.arange(1, len(counts) + 1) / len(counts)
    return float(np.abs(cdf - even).max() * 100)
