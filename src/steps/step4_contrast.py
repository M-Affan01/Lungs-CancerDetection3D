"""Step 4 - Contrast enhancement.

MATLAB (assignment):
    K = imadjust(J,[],[],0.5)

imadjust(J, [low_in high_in], [low_out high_out], gamma):
    []  -> the full range [0 1] is used
    out = low_out + (high_out - low_out) * ((in - low_in) / (high_in - low_in)) ^ gamma
          (values outside [low_in, high_in] are clipped first)
For uint8 images MATLAB builds this as a 256-entry lookup table and rounds,
which is exactly what build_lut() does.

Extra option: histeq(J), histogram equalization. imadjust only moves gray
levels along a fixed curve, so it cannot make the histogram evenly spread;
histeq is the method that does.
"""

import numpy as np

from src.utils.plotting import draw_transfer_curve, show_gray

SUMMARY = "Bring out the dark details: gamma curve (imadjust) or histogram equalization (histeq)."

EXPLANATION = (
    "<b>imadjust</b> maps every gray level through the curve "
    "<b>s = r<sup>γ</sup></b>, where r and s are the input and output levels "
    "scaled to 0–1.<br><br>"
    "With <b>γ = 0.5</b> (less than 1) dark values are pushed up a lot and bright "
    "values only a little: level 64 becomes 128, but 196 only becomes 224. "
    "The dark lungs get brighter, so the <b>tumour and vessels inside them "
    "become easier to see</b>.<br><br>"
    "γ = 1 changes nothing, and γ greater than 1 darkens the image instead. "
    "<b>Auto stretch</b> first stretches the levels between the 1st and 99th "
    "percentile to the full 0–255 range (MATLAB <i>stretchlim</i>; the exact limits "
    "are in the Input range number). If the low limit sits close to the lung peak, "
    "the lungs turn darker and the gap to the tissue grows.<br><br>"
    "imadjust never makes the histogram <i>evenly spread</i>: it only moves levels "
    "along a curve. <b>Equalize (histeq)</b> does: it picks the mapping that makes "
    "the cumulative histogram as close to a straight line as possible (64 output "
    "levels, as in MATLAB)."
)

PARAMS = [
    {"name": "method", "label": "Method", "default": "imadjust",
     "options": [("imadjust", "Gamma (imadjust)"), ("histeq", "Equalize (histeq)")]},
    {"name": "gamma", "label": "Gamma (γ)", "default": 0.5,
     "options": [(0.3, "0.3"), (0.5, "0.5"), (0.7, "0.7"), (1.0, "1.0"), (1.5, "1.5")],
     "only_for": {"method": "imadjust"}},
    {"name": "input_range", "label": "Input range", "default": "full",
     "options": [("full", "Full [0 1]"), ("stretch", "Auto stretch")],
     "only_for": {"method": "imadjust"}},
]

VIEWS = ["Compare", "Curve"]

REQUIRES = ["J"]
PRODUCES = ["K"]


def stretchlim(image, tolerance=0.01):
    """Same as MATLAB stretchlim(I): levels that saturate 1% at each end.

    Returns (low, high) as gray levels 0-255.
    """
    cdf = np.cumsum(np.bincount(image.ravel(), minlength=256)) / image.size
    low = int(np.argmax(cdf > tolerance))
    high = int(np.argmax(cdf >= 1 - tolerance))
    if low >= high:  # flat image: use the full range, like MATLAB
        return 0, 255
    return low, high


def build_lut(gamma, low=0, high=255):
    """Lookup table: output level for every input level 0-255."""
    levels = np.arange(256, dtype=np.float64)
    scaled = np.clip((levels - low) / (high - low), 0.0, 1.0)
    return np.floor(255.0 * scaled ** gamma + 0.5).astype(np.uint8)  # round half up


def imadjust(image, gamma=0.5, input_range="full"):
    """Same as imadjust(I, [], [], gamma) or imadjust(I, stretchlim(I), [], gamma)."""
    low, high = stretchlim(image) if input_range == "stretch" else (0, 255)
    lut = build_lut(gamma, low, high)
    return lut[image], lut, (low, high)


HISTEQ_LEVELS = 64  # MATLAB histeq(I) default


def histeq(image, levels=HISTEQ_LEVELS):
    """Same algorithm as MATLAB histeq(I, n) for a uint8 image.

    MATLAB does not use the textbook CDF formula. It aims at a flat target
    histogram with `levels` bins and, for every input level k, picks the
    output bin whose target cumulative count is the smallest one that is not
    below (cumulative count at k - half the count at k). Output levels are
    then spread evenly over 0-255.
    """
    counts = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    total = image.size
    cumulative = np.cumsum(counts)                                  # c0(k)
    target = np.cumsum(np.full(levels, total / levels))             # c1(i): flat histogram
    tolerance = np.minimum(np.r_[counts[:-1], 0], np.r_[0, counts[1:]]) / 2
    error = target[:, None] - cumulative[None, :] + tolerance[None, :]   # levels x 256
    error[error < -total * np.sqrt(np.finfo(float).eps)] = total     # no undershoot
    chosen = np.argmin(error, axis=0)                               # first minimum, like MATLAB
    lut = np.floor(chosen / (levels - 1) * 255 + 0.5).astype(np.uint8)
    return lut[image], lut


def describe(params):
    """Short text for chart titles, e.g. 'γ = 0.5 · auto stretch' or 'histeq'."""
    if params["method"] == "histeq":
        return "histeq"
    text = f"γ = {params['gamma']}"
    return text + " · auto stretch" if params["input_range"] == "stretch" else text


def matlab_code(params):
    if params["method"] == "histeq":
        return ("K = histeq(J);\n"
                "figure, imshow(K)\n"
                f"% histeq(J) -> {HISTEQ_LEVELS} output levels,\n"
                "%   spread so the histogram is as flat as possible")
    gamma = params["gamma"]
    if params["input_range"] == "stretch":
        call = f"K = imadjust(J, stretchlim(J), [], {gamma});"
    else:
        call = f"K = imadjust(J, [], [], {gamma});"
    return (f"{call}\n"
            "figure, imshow(K)\n"
            "% []        -> full range [0 1]\n"
            "% gamma < 1 -> brighter dark areas\n"
            "% gamma > 1 -> darker image")


def run(results, params):
    if params["method"] == "histeq":
        enhanced, lut = histeq(results["J"])
        low, high = 0, 255
    else:
        enhanced, lut, (low, high) = imadjust(results["J"], params["gamma"],
                                              params["input_range"])
    return {"K": enhanced, "K_lut": lut, "K_range": (low, high), "K_params": dict(params)}


def plot(figure, results, view="Compare"):
    label = describe(results["K_params"])
    grid = figure.add_gridspec(1, 2)
    if view == "Compare":
        left = figure.add_subplot(grid[0])
        show_gray(left, results["J"], "Median filtered (J)")
        right = figure.add_subplot(grid[1], sharex=left, sharey=left)
        show_gray(right, results["K"], f"Contrast enhanced (K, {label})")
    else:
        show_gray(figure.add_subplot(grid[0]), results["K"], f"Contrast enhanced ({label})")
        draw_transfer_curve(figure.add_subplot(grid[1]), results["K_lut"],
                            f"Transformation curve ({label})", mark_level=64)


def stats(results):
    before, after = results["J"], results["K"]
    low, high = results["K_range"]
    params = results["K_params"]
    dark_before = (before < 128).mean() * 100
    dark_after = (after < 128).mean() * 100
    if params["method"] == "histeq":
        first = [
            ("Method", "histeq",
             "Histogram equalization: spreads the pixels as evenly as possible over the gray levels."),
            ("Output levels", f"{int(len(np.unique(results['K_lut'])))}",
             f"MATLAB histeq(J) maps to {HISTEQ_LEVELS} evenly spaced output levels."),
        ]
    else:
        first = [
            ("Gamma", f"{params['gamma']}",
             "Exponent of the curve: below 1 brightens, above 1 darkens."),
            ("Input range", f"{low} – {high}",
             "Gray levels mapped to the full output range 0–255. "
             "Full = 0–255 (MATLAB []); Auto stretch = 1st–99th percentile."),
        ]
    return first + [
        ("Mean before", f"{before.mean():.2f}", "Average gray level of J."),
        ("Mean after", f"{after.mean():.2f}", "Average gray level of K: higher = brighter."),
        ("Std. before", f"{before.std():.2f}", "Spread of gray levels in J."),
        ("Std. after", f"{after.std():.2f}",
         "Spread in K. γ < 1 squeezes the bright levels together, so this can drop "
         "even though the dark details are easier to see."),
        ("Dark before", f"{dark_before:.1f} %", "Share of pixels below level 128 in J."),
        ("Dark after", f"{dark_after:.1f} %", "Share of pixels below level 128 in K."),
    ]
