"""Binary morphology that behaves like MATLAB's (Image Processing Toolbox).

Details that matter for matching MATLAB exactly:
- strel('rectangle',[m n]) has its origin at floor(([m n] + 1) / 2), so for an
  even size it sits just above/left of the true centre.
- imerode treats pixels outside the image as 1 (white), so the border does not
  eat into the shape; imdilate treats them as 0.
- imerode:  z is white if the SE placed at z fits completely inside the white.
  imdilate: z is white if the reflected SE placed at z touches any white.
A rectangle is separable, so min/max filters do the job fast. Their origin
argument is chosen so the result equals the definitions above (checked
against a brute-force version of both).
"""

import numpy as np
from scipy import ndimage

EIGHT = np.ones((3, 3), dtype=bool)   # MATLAB's default connectivity for 2-D images


def _origins(size):
    """scipy filter origins for MATLAB's SE origin, for erosion and dilation."""
    shift = tuple(-1 if n % 2 == 0 else 0 for n in size)   # even size -> origin moved up/left
    return shift, (0, 0)


def imerode(mask, size):
    """MATLAB imerode(BW, strel('rectangle', size))."""
    origin, _ = _origins(size)
    return ndimage.minimum_filter(mask.astype(np.uint8), size=size, origin=origin,
                                  mode="constant", cval=1).astype(bool)


def imdilate(mask, size):
    """MATLAB imdilate(BW, strel('rectangle', size))."""
    _, origin = _origins(size)
    return ndimage.maximum_filter(mask.astype(np.uint8), size=size, origin=origin,
                                  mode="constant", cval=0).astype(bool)


def imopen(mask, size):
    """MATLAB imopen: erosion followed by dilation with the same SE."""
    return imdilate(imerode(mask, size), size)


def imclearborder(mask):
    """MATLAB imclearborder(BW): drop white regions that touch the image edge."""
    labels, _count = ndimage.label(mask, structure=EIGHT)
    edge = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return mask & ~np.isin(labels, edge[edge > 0])


def bwareafilt(mask, keep):
    """MATLAB bwareafilt(BW, n): keep only the n largest white regions."""
    labels, count = ndimage.label(mask, structure=EIGHT)
    if count <= keep:
        return mask.copy()
    sizes = np.bincount(labels.ravel())[1:]
    largest = np.argsort(sizes, kind="stable")[::-1][:keep] + 1
    return np.isin(labels, largest)


def imfill_holes(mask):
    """MATLAB imfill(BW, 'holes'): fill black areas that cannot be reached from the edge."""
    return ndimage.binary_fill_holes(mask)


def count_objects(mask):
    """Number of separate white regions (8-connected)."""
    return ndimage.label(mask, structure=EIGHT)[1]


def _touches(labels):
    """For each label: how many of the four image edges it touches (index 0 = background)."""
    count = labels.max() + 1
    touches = np.zeros(count, int)
    for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        touches[np.unique(edge)] += 1
    return touches


def find_body(mask):
    """The body: the largest white region, ignoring a frame around the whole picture
    (e.g. the white margin of a MATLAB figure screenshot). Holes filled."""
    labels, count = ndimage.label(mask, structure=EIGHT)
    if count == 0:
        return np.zeros_like(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    sizes[_touches(labels) >= 4] = 0           # touches all four edges: a frame, not a body
    if sizes.max() == 0:
        return np.zeros_like(mask)
    return imfill_holes(labels == np.argmax(sizes))


def find_lungs(mask, min_share=0.002, min_total=0.03):
    """The (up to two) lungs as white regions, holes filled, from a binary image in
    which tissue is white and air is black.

    1. lungs = dark regions inside the body
    2. if that finds nothing (e.g. the body outline is cut by the picture edge):
       dark regions that do not touch the picture edge
    Tiny regions (< min_share of the picture) are ignored, and if all lungs
    together cover less than min_total of the picture, nothing is returned
    (the picture is probably not a chest CT).
    """
    smallest = max(int(mask.size * min_share), 1)
    for dark in (find_body(mask) & ~mask, imclearborder(~mask)):
        labels, count = ndimage.label(dark, structure=EIGHT)
        sizes = np.bincount(labels.ravel())
        keep = [label for label in range(1, count + 1) if sizes[label] >= smallest]
        if keep:
            lungs = imfill_holes(bwareafilt(np.isin(labels, keep), 2))
            if lungs.sum() >= mask.size * min_total:
                return lungs
    return np.zeros_like(mask)


WALL_RADIUS = 0.12      # rolling-ball radius, as a share of each lung's width


def close_lungs(lungs, body, share=WALL_RADIUS):
    """Take back tumours that sit on the lung wall.

    find_lungs() fills HOLES in a lung, but a tumour touching the chest wall or the
    heart is not a hole: it is a dent in the lung's outline, so it stays outside.
    Closing each lung with a disk (a "rolling ball", radius = share x the lung's
    width) fills dents narrower than the ball; the result stays inside the body.
    MATLAB: BW1 = imclose(lung, strel('disk', r)) for each lung, then imfill holes.
    """
    import cv2
    labels, count = ndimage.label(lungs, structure=EIGHT)
    out = lungs.copy()
    for label in range(1, count + 1):
        part = labels == label
        cols = np.nonzero(part.any(axis=0))[0]
        radius = max(2, int(share * (cols[-1] - cols[0] + 1)))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        pad = radius + 2
        closed = cv2.morphologyEx(np.pad(part.astype(np.uint8), pad), cv2.MORPH_CLOSE, disk)
        out |= imfill_holes(closed[pad:-pad, pad:-pad] > 0) & body
    return out
