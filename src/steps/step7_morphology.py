"""Step 7 - Morphological operations with a rectangular structuring element.

MATLAB (assignment):
    BW1 = imread('BW.png');
    SE  = strel('rectangle',[40 30]);
    BW2 = imopen(BW1, SE);
    BW3 = imerode(BW1, SE);               % erosion
    BW4 = imdilate(BW3, SE);              % dilation of the eroded image

The assignment's result is "lung mask and extracted tumour region", so BW1
is the lungs as white regions, made from Step 6's BW (where the lungs are
black):
    body = the largest white region (not a frame around the picture), filled
    lungs = bwareafilt(body & ~BW, 2)   dark regions inside the body
    BW1 = imfill(lungs, 'holes')        fill the vessels and the tumour inside them
    BW1 = imclose(BW1, disk) per lung   take back tumours on the lung wall (dents)
Opening BW1 smooths the lung outline: that is the lung mask (BW2).
The tumour is the largest white blob of BW inside the lungs:
    tumour = bwareafilt(BW1 & BW, 1)
BW1 is used here, not BW2, so a large SE can never cut the tumour away.

"Auto" SE: 40 x 30 at the sample image's lung size, scaled by sqrt(lung area
ratio) for other images, so the same amount of smoothing happens at any
resolution.
"""

import numpy as np

from src.config import REFERENCE_LUNG_AREA
from src.utils.morphology import (WALL_RADIUS, bwareafilt, close_lungs, count_objects,
                                  find_body, find_lungs, imdilate, imerode, imopen)
from src.utils.plotting import show_binary, show_overlay

SUMMARY = "Build the lung mask with opening, erosion and dilation, then extract the tumour."

EXPLANATION = (
    "Morphology changes the <b>shape</b> of white regions using a small shape called the "
    "<b>structuring element</b> (SE), here a rectangle: 40 × 30 in the assignment. "
    "<b>Auto</b> scales it to the size of the lungs, so it works at any image "
    "resolution (it is exactly 40 × 30 for the sample image).<br><br>"
    "<b>BW1</b> is the lungs in white: the black regions of BW that lie inside the body, "
    "with their holes (vessels, tumour) filled. A tumour that touches the chest wall or "
    "the heart is not a hole but a <b>dent</b> in the lung's outline, so each lung is "
    "also <b>closed</b> with a disk (a rolling ball, 12 % of the lung's width): dents "
    "narrower than the ball are filled. On real CT scans this brought 123 of 150 "
    "tumours inside the lungs instead of 68.<br><br>"
    "<b>Erosion</b> (imerode) keeps a pixel white only if the whole SE fits inside the "
    "white area there, so the lungs <b>shrink</b>.<br>"
    "<b>Dilation</b> (imdilate) makes a pixel white if the SE touches any white, so "
    "regions <b>grow</b>.<br>"
    "<b>Opening</b> (imopen) is erosion followed by dilation: bumps and thin parts "
    "narrower than the SE are cut off and the rest gets its size back. That is why "
    "<b>BW4 is exactly BW2</b>. The result is a smooth <b>lung mask</b>.<br><br>"
    "The <b>tumour</b> candidate is the largest white blob of BW inside the lungs: "
    "dense tissue sitting where there should be air. Step 8 decides whether it is "
    "really abnormal."
)

PARAMS = [
    {"name": "wall", "label": "Tumours on the lung wall", "default": "on",
     "options": [("on", "Take back (rolling ball)"), ("off", "Holes only")]},
    {"name": "se", "label": "Structuring element (rows × cols)", "default": "auto",
     "options": [("auto", "Auto"), ("40x30", "40 × 30"), ("20x15", "20 × 15"),
                 ("10x8", "10 × 8")]},
]

VIEWS = ["Opening", "Erode → Dilate", "Lung mask & tumour"]

REQUIRES = ["BW"]
PRODUCES = ["BW1", "BW2", "BW3", "BW4", "lung_mask", "tumour", "SE", "BW_params"]


def se_size(params, lung_area=REFERENCE_LUNG_AREA):
    """(rows, cols) of the SE; 'auto' = 40 x 30 scaled to this image's lungs."""
    if params["se"] == "auto":
        scale = np.sqrt(max(lung_area, 1) / REFERENCE_LUNG_AREA)
        return max(3, round(40 * scale)), max(3, round(30 * scale))
    rows, cols = params["se"].split("x")
    return int(rows), int(cols)


def matlab_code(params, results=None):
    if params["se"] == "auto":
        if results and "SE" in results:
            rows, cols = results["SE"]
            size, note = f"[{rows} {cols}]", "   % auto: 40x30 scaled to the lung size"
        else:
            size, note = "round([40 30] * sqrt(nnz(BW1) / 21103))", "   % auto"
    else:
        rows, cols = se_size(params)
        size, note = f"[{rows} {cols}]", ""
    return ("% BW1: the lungs in white (BW from Step 6 has them black)\n"
            "body = imfill(bwareafilt(BW, 1), 'holes');   % largest white region\n"
            "lungs = bwareafilt(body & ~BW, 2);   % dark regions inside the body\n"
            "BW1 = imfill(lungs, 'holes');   % assignment: imread('BW.png')\n"
            + ("% each lung: BW1 = imclose(lung, strel('disk', r)), r = 12% of its width\n"
               if params.get("wall", "on") == "on" else "") +
            f"SE = strel('rectangle', {size});{note}\n"
            "BW2 = imopen(BW1, SE);          % lung mask\n"
            "BW3 = imerode(BW1, SE);         % erosion\n"
            "BW4 = imdilate(BW3, SE);        % dilation\n"
            "tumour = bwareafilt(BW1 & BW, 1);   % extracted tumour region")


def run(results, params):
    lungs = find_lungs(results["BW"])
    if params.get("wall", "on") == "on" and lungs.any():
        lungs = close_lungs(lungs, find_body(results["BW"]))
    size = se_size(params, int(lungs.sum()))
    opened = imopen(lungs, size)
    eroded = imerode(lungs, size)
    return {"BW1": lungs, "BW2": opened, "BW3": eroded, "BW4": imdilate(eroded, size),
            "lung_mask": opened, "tumour": bwareafilt(lungs & results["BW"], 1),
            "SE": size, "BW_params": dict(params)}


def plot(figure, results, view="Opening"):
    rows, cols = results["SE"]
    se = f"{rows} × {cols}"
    grid = figure.add_gridspec(1, 3)
    first = figure.add_subplot(grid[0])
    second = figure.add_subplot(grid[1], sharex=first, sharey=first)
    third = figure.add_subplot(grid[2], sharex=first, sharey=first)
    if view == "Opening":
        show_binary(first, results["BW"], "Segmented (BW, Step 6)")
        show_binary(second, results["BW1"], "Lungs (BW1)")
        show_binary(third, results["BW2"], f"Opened (BW2, SE {se})")
    elif view == "Erode → Dilate":
        show_binary(first, results["BW1"], "Lungs (BW1)")
        show_binary(second, results["BW3"], f"Eroded (BW3, SE {se})")
        show_binary(third, results["BW4"], "Eroded, then dilated (BW4)")
    else:
        show_binary(first, results["lung_mask"], "Lung mask")
        show_binary(second, results["tumour"], "Extracted tumour region")
        show_overlay(third, results["S"], results["tumour"], "Tumour on the image")


def stats(results):
    rows, cols = results["SE"]
    lungs, opened, eroded = results["BW1"], results["BW2"], results["BW3"]
    tumour = results["tumour"]
    same = bool(np.array_equal(results["BW4"], opened))
    return [
        ("SE size", f"{rows} × {cols}",
         "strel('rectangle',[rows cols]): the shape used to probe the image. "
         + ("Auto: 40 × 30 scaled to this image's lung size."
            if results["BW_params"]["se"] == "auto" else "")),
        ("Lungs (BW1)", f"{int(lungs.sum()):,} px",
         f"White pixels before morphology ({count_objects(lungs)} regions)."),
        ("After erosion", f"{int(eroded.sum()):,} px",
         f"White pixels left in BW3 ({count_objects(eroded)} regions). Erosion only shrinks."),
        ("Lung mask", f"{int(opened.sum()):,} px",
         f"White pixels after opening, BW2 ({count_objects(opened)} regions)."),
        ("BW4 = BW2", "Yes" if same else "No",
         "Opening is defined as erosion then dilation, so dilating BW3 gives exactly BW2."),
        ("Smoothed off", f"{int((lungs & ~opened).sum()):,} px",
         "Pixels of BW1 that the opening removed: bumps and corners narrower than the SE."),
        ("Tumour area", f"{int(tumour.sum()):,} px",
         "Pixels in the extracted tumour region. Step 8 measures its shape."),
        ("Tumour position", _position(tumour),
         "Centre of the tumour region (x = column, y = row)."),
    ]


def _position(mask):
    if not mask.any():
        return "none"
    rows, cols = np.nonzero(mask)
    return f"x {cols.mean():.0f}, y {rows.mean():.0f}"
