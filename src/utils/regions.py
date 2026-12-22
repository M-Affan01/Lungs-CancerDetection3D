"""Shape measurements of one white region, computed the way MATLAB's regionprops does.

    Area          number of pixels
    Perimeter     length of the boundary path that bwboundaries traces (8-connected):
                  sum of the steps between neighbouring boundary pixels,
                  1 for a straight step and sqrt(2) for a diagonal one
    Eccentricity  of the ellipse with the same second moments as the region
                  (MATLAB adds 1/12 to the moments: each pixel is a unit square);
                  0 = circle, close to 1 = long and thin
"""

import math

import numpy as np
from scipy import ndimage

# the 8 neighbours, clockwise in image coordinates (row grows downwards)
DIRECTIONS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]


def trace_boundary(mask):
    """Outer boundary of a single region, as (row, col) points; first point repeated at the end.

    Moore-neighbour tracing, the method bwboundaries uses: walk around the
    region clockwise, always keeping the background on the left.
    """
    padded = np.pad(mask.astype(bool), 1)
    rows, cols = np.nonzero(padded)
    if len(rows) == 0:
        return np.zeros((0, 2), int)
    order = np.lexsort((rows, cols))           # MATLAB scans column by column
    start = (int(rows[order[0]]), int(cols[order[0]]))
    if len(rows) == 1:
        return np.array([start, start]) - 1

    point, backtrack = start, 6                # we "came from" the pixel above (background)
    boundary, first_move = [start], None
    while True:
        for turn in range(1, 9):
            direction = (backtrack + turn) % 8
            dr, dc = DIRECTIONS[direction]
            if padded[point[0] + dr, point[1] + dc]:
                break
        move = (point, direction)
        if move == first_move:                 # same pixel, same way out: loop closed
            break
        first_move = first_move or move
        # the background pixel checked just before is the new backtrack, seen from the new point
        pr, pc = DIRECTIONS[(direction - 1) % 8]
        new_point = (point[0] + dr, point[1] + dc)
        backtrack = DIRECTIONS.index((point[0] + pr - new_point[0], point[1] + pc - new_point[1]))
        point = new_point
        boundary.append(point)
    return np.array(boundary) - 1               # remove the padding offset


def perimeter(boundary):
    """MATLAB: sum(sqrt(sum(diff(boundary).^2, 2)))."""
    if len(boundary) < 2:
        return 0.0
    return float(np.sqrt((np.diff(boundary, axis=0) ** 2).sum(axis=1)).sum())


def ellipse(mask):
    """Centroid (x, y), major and minor axis lengths and orientation (degrees), like MATLAB."""
    rows, cols = np.nonzero(mask)
    x_bar, y_bar = cols.mean(), rows.mean()
    x = cols - x_bar
    y = -(rows - y_bar)                         # MATLAB flips y so angles are counter-clockwise
    uxx = (x ** 2).mean() + 1 / 12
    uyy = (y ** 2).mean() + 1 / 12
    uxy = (x * y).mean()
    common = math.sqrt((uxx - uyy) ** 2 + 4 * uxy ** 2)
    major = 2 * math.sqrt(2) * math.sqrt(uxx + uyy + common)
    minor = 2 * math.sqrt(2) * math.sqrt(max(uxx + uyy - common, 0))
    if uyy > uxx:
        num, den = uyy - uxx + common, 2 * uxy
    else:
        num, den = 2 * uxy, uxx - uyy + common
    if num == 0 and den == 0:
        orientation = 0.0
    elif den == 0:                              # MATLAB: atan(Inf) = 90 degrees
        orientation = math.copysign(90.0, num)
    else:
        orientation = math.degrees(math.atan(num / den))
    return (x_bar, y_bar), major, minor, orientation


def region_features(mask, offset=(0, 0)):
    """regionprops(mask, 'Area', 'Perimeter', 'Eccentricity') plus what is needed to draw them.

    offset: (row, col) of the mask's top-left corner in the full image, when the
    mask is a crop (positions are reported in full-image coordinates).
    """
    boundary = trace_boundary(mask) + np.array(offset)
    (x, y), major, minor, orientation = ellipse(mask)
    centroid = (x + offset[1], y + offset[0])
    eccentricity = 2 * math.sqrt(max((major / 2) ** 2 - (minor / 2) ** 2, 0)) / major
    return {"area": int(mask.sum()), "perimeter": perimeter(boundary),
            "eccentricity": eccentricity, "centroid": centroid, "major": major,
            "minor": minor, "orientation": orientation, "boundary": boundary}


def split_regions(mask):
    """Each 8-connected white region as (cropped mask, (row, col) offset), largest first.

    Crops keep memory small when a big image has hundreds of specks.
    """
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), bool))
    if count == 0:
        return []
    sizes = np.bincount(labels.ravel())[1:]
    boxes = ndimage.find_objects(labels)
    regions = []
    for index in np.argsort(sizes, kind="stable")[::-1]:
        box = boxes[index]
        regions.append((labels[box] == index + 1, (box[0].start, box[1].start)))
    return regions


# extra measurements used by the SVM trained on real CT pictures
EXTRA_NAMES = ["brightness", "texture", "thickness", "solidity", "circularity", "wall_gap"]


def extra_features(mask, offset, results, base=None):
    """Brightness, texture and shape numbers of one region, beyond the assignment's three.

        brightness   mean gray level (step 3, median filtered) minus that of the
                     lung's air around it: solid tissue is much brighter than air
        texture      spread (standard deviation) of the gray levels inside
        thickness    widest part (2 x the largest distance to the region's edge),
                     relative to the lung size: vessels are thin, tumours thick
        solidity     area / area of its convex hull: 1 = no dents
        circularity  4 pi area / perimeter^2: 1 = circle, near 0 = thin or ragged
        wall_gap     distance from the region to the lung's edge, relative to the
                     lung size: 0 = touches the wall
    """
    import cv2
    base = base or region_features(mask, offset)
    r0, c0 = offset
    h, w = mask.shape
    gray = results["J"].astype(np.float32)
    lungs = results["BW1"]
    scale = math.sqrt(max(int(lungs.sum()), 1))
    if "_air_level" not in results:            # gray level of plain lung air
        air = lungs & ~results["BW"]
        results["_air_level"] = float(np.median(gray[air])) if air.any() else 0.0
        results["_lung_depth"] = ndimage.distance_transform_edt(lungs)
    values = gray[r0:r0 + h, c0:c0 + w][mask]
    inside = ndimage.distance_transform_edt(np.pad(mask, 1))
    points = np.argwhere(mask)[:, ::-1].astype(np.int32)
    hull = cv2.contourArea(cv2.convexHull(points)) if len(points) >= 3 else 0.0
    area = int(mask.sum())
    depth = results["_lung_depth"][r0:r0 + h, c0:c0 + w][mask]
    return {
        "brightness": float(values.mean() - results["_air_level"]),
        "texture": float(values.std()),
        "thickness": float(2 * inside.max() / scale),
        "solidity": float(min(1.0, area / hull)) if hull > 0 else 1.0,
        "circularity": float(min(1.0, 4 * math.pi * area / max(base["perimeter"], 1) ** 2)),
        "wall_gap": float(depth.min() / scale),
    }
