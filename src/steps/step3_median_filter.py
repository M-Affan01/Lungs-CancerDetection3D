"""Step 3 - Median filter for image smoothing.

MATLAB:
    J = medfilt2(I)                 % 3x3 window, zero padding (default)
    J = medfilt2(I,[m n])           % m x n window
    J = medfilt2(___,padopt)        % 'zeros' | 'symmetric'

scipy's median_filter is used because it can pad with zeros exactly like
MATLAB's default (OpenCV's medianBlur always repeats the border pixels).
"""

import numpy as np
from scipy import ndimage

from src.utils.plotting import show_gray, show_magnitude

SUMMARY = "Smooth the image with a median filter: noise goes away, edges stay sharp."

EXPLANATION = (
    "A <b>median filter</b> slides a small window (3 × 3 by default) over the image "
    "and replaces each pixel with the <b>median</b> (middle value) of the pixels "
    "in its window.<br><br>"
    "Unlike an average, the median ignores a single very dark or very bright pixel, "
    "so <b>salt-and-pepper noise</b> disappears while the <b>edges</b> of the lungs "
    "and the tumour stay sharp. A bigger window smooths more but loses fine detail.<br><br>"
    "Border pixels have no neighbours on one side: MATLAB fills the missing ones "
    "with <b>zeros</b> by default, or mirrors the image with <b>'symmetric'</b>."
)

# Settings shown in the app (the first value is the assignment's default)
PARAMS = [
    {"name": "size", "label": "Window size", "default": 3,
     "options": [(3, "3 × 3"), (5, "5 × 5"), (7, "7 × 7")]},
    {"name": "padding", "label": "Border padding", "default": "zeros",
     "options": [("zeros", "Zeros"), ("symmetric", "Symmetric")]},
]

# Ways to look at the result (switch in the Output card)
VIEWS = ["Compare", "Difference"]

REQUIRES = ["I"]
PRODUCES = ["J"]

# MATLAB padopt -> scipy mode ('reflect' in scipy = 'symmetric' in MATLAB: d c b a | a b c d)
SCIPY_MODE = {"zeros": "constant", "symmetric": "reflect"}


def median_filter(image, size=3, padding="zeros"):
    """Same as MATLAB medfilt2(image, [size size], padding)."""
    return ndimage.median_filter(image, size=(size, size), mode=SCIPY_MODE[padding], cval=0)


def matlab_code(params):
    size, padding = params["size"], params["padding"]
    if size == 3 and padding == "zeros":
        call = "J = medfilt2(I);"
    elif padding == "zeros":
        call = f"J = medfilt2(I, [{size} {size}]);"
    else:
        call = f"J = medfilt2(I, [{size} {size}], '{padding}');"
    return (f"{call}\n"
            "figure, imshow(J)\n"
            "% medfilt2(I)           -> 3x3 window, zero padding\n"
            "% medfilt2(I,[m n])     -> m x n window\n"
            "% medfilt2(___,padopt)  -> 'zeros' or 'symmetric'")


def run(results, params):
    return {"J": median_filter(results["I"], **params), "J_params": dict(params)}


def difference(results):
    """How much each pixel changed (0 = untouched)."""
    return np.abs(results["I"].astype(np.int16) - results["J"].astype(np.int16))


def plot(figure, results, view="Compare"):
    size = results["J_params"]["size"]
    grid = figure.add_gridspec(1, 2)
    if view == "Compare":
        left = figure.add_subplot(grid[0])
        show_gray(left, results["I"], "Original image")
        # shared axes: zooming one image zooms the other, to compare detail
        right = figure.add_subplot(grid[1], sharex=left, sharey=left)
        show_gray(right, results["J"], f"Median filtered ({size} × {size})")
    else:
        left = figure.add_subplot(grid[0])
        show_gray(left, results["J"], f"Median filtered ({size} × {size})")
        right = figure.add_subplot(grid[1], sharex=left, sharey=left)
        show_magnitude(figure, right, difference(results),
                       "What the filter changed", "Change in gray level")


def stats(results):
    image, filtered = results["I"], results["J"]
    params = results["J_params"]
    diff = difference(results)
    return [
        ("Window", f"{params['size']} × {params['size']}",
         "Size of the neighbourhood each median is taken from."),
        ("Padding", params["padding"].capitalize(),
         "How missing neighbours at the image border are filled."),
        ("Std. before", f"{image.std():.2f}",
         "Spread of gray levels in the original image."),
        ("Std. after", f"{filtered.std():.2f}",
         "Spread after filtering. Removing noise usually lowers it a little; with zero "
         "padding the border turns black, which can push it slightly up instead."),
        ("Pixels changed", f"{(diff > 0).mean() * 100:.1f} %",
         "Share of pixels whose value is different after filtering."),
        ("Avg. change", f"{diff.mean():.2f}",
         "Average change in gray level over all pixels."),
        ("Largest change", f"{int(diff.max())} levels",
         "Biggest change of a single pixel: usually an isolated noisy dot or the border."),
        ("Mean after", f"{filtered.mean():.2f}",
         f"Average gray level after filtering (before: {image.mean():.2f}). "
         "A median filter barely changes overall brightness."),
    ]
