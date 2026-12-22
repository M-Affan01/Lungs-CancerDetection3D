"""Step 9: a 3D chest model built from the one CT picture of step 1.

A CT picture is one axial slice: it shows left-right and front-back, but not
head-feet. The model is therefore built from what the picture shows, plus
general anatomy for what it cannot show:

FROM YOUR PICTURE (steps 4-8)
    lungs     the lung outlines of step 7 (BW1) are the cross-section at the
              picture's height (middle of the lung). Above it each lung narrows
              to a rounded apex; below it widens a little and ends on the dome of
              the diaphragm (higher in the middle, lower at the edges).
    tumour    the region the SVM called abnormal (step 8), as a round, slightly
              lobulated mass about as tall as it is wide, at its true place.
    vessels   the normal dense spots of step 8 are vessels cut across; each is
              drawn as a short tube pointing to the lung root (hilum), where
              the lung's vessels come from.
    picture   the enhanced picture K (step 4) sits at its true height.

ILLUSTRATIVE (general anatomy, fitted to your picture's chest outline)
    airways   trachea, carina and main bronchi to each lung root
    bones     ribs following the chest wall, spine behind, sternum in front

All lengths are in pixels of the picture (a picture file has no mm scale).
"""

import cv2
import numpy as np
from scipy import ndimage

from src.ct3d.meshes import surface, to_polydata
from src.utils.morphology import find_body
from src.utils.regions import split_regions

WORK_SIDE = 220          # longest side of the working copy (pixels)

LUNG_HEIGHT = 1.45       # lung height / its front-back size
SLICE_LEVEL = 0.5        # the picture's height: 0 = apex, 1 = base
DIAPHRAGM = 0.22         # how high the diaphragm dome rises into the base
BASE_FLARE = 0.10        # the base is this much wider than the middle

# name -> (colour, opacity, label)
IMAGE_LAYERS = {
    "right_lung": ("#f2a0a6", 0.30, "Right lung"),
    "left_lung": ("#f5b1b6", 0.30, "Left lung"),
    "tumour": ("#7c3aed", 1.0, "Tumour (SVM: abnormal)"),
    "arteries": ("#3d6fd8", 1.0, "Arteries (+ dense spots)"),
    "veins": ("#c8323f", 1.0, "Veins"),
    "heart": ("#b0414a", 0.92, "Heart (illustrative)"),
    "aorta": ("#d4555c", 1.0, "Aorta (illustrative)"),
    "airways": ("#e7e1d3", 0.95, "Airways (illustrative)"),
    "bones": ("#efe7d6", 1.0, "Ribs & spine (illustrative)"),
    "diaphragm": ("#b9584f", 0.4, "Diaphragm (illustrative)"),
    "chest": ("#d9b8a0", 0.08, "Chest wall"),
}


# ---------------------------------------------------------------- helpers
def _shrink(mask, factor):
    if factor == 1:
        return mask.copy()
    ny, nx = mask.shape[0] // factor, mask.shape[1] // factor
    block = mask[:ny * factor, :nx * factor].reshape(ny, factor, nx, factor)
    return block.mean(axis=(1, 3)) >= 0.5


def _scaled(mask, s, centre):
    """mask shrunk / grown by s around centre (x, y)."""
    cx, cy = centre
    matrix = np.float32([[s, 0, (1 - s) * cx], [0, s, (1 - s) * cy]])
    out = cv2.warpAffine(mask.astype(np.uint8) * 255, matrix, mask.shape[::-1],
                         flags=cv2.INTER_LINEAR)
    return out > 127


def _width_profile(t):
    """Cross-section size of a lung at height t (0 apex .. 1 base), 1 at the slice."""
    if t <= SLICE_LEVEL:
        u = (SLICE_LEVEL - t) / SLICE_LEVEL                 # 1 at the apex, 0 at the slice
        return float(np.sqrt(max(0.0, 1 - u ** 2.2)))
    u = (t - SLICE_LEVEL) / (1 - SLICE_LEVEL)
    return 1 + BASE_FLARE * np.sin(np.pi * 0.5 * min(u, 1.0))


def _lung_solid(mask, height, apex_z, depth):
    """3D lung grown from its outline at the picture's level."""
    solid = np.zeros((depth,) + mask.shape, bool)
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return solid
    # the apex sits towards the back and the middle of the chest
    centre = (xs.mean(), ys.mean() + 0.12 * (ys.max() - ys.min()))
    for z in range(depth):
        t = (z - apex_z) / height
        if t < 0 or t > 1:
            continue
        layer = _scaled(mask, _width_profile(t), centre)
        if t > 0.75:          # diaphragm: the middle of the base ends higher
            inside = ndimage.distance_transform_edt(layer)
            if inside.max() > 0:
                top_of_dome = 1 - DIAPHRAGM * (inside / inside.max()) ** 0.8
                layer &= t <= top_of_dome
        solid[z] = layer
    return solid


def _lobulated_mass(mask, slice_z, depth, seed=3):
    """Round mass: as tall as it is wide, with a slightly bumpy surface."""
    solid = np.zeros((depth,) + mask.shape, bool)
    if not mask.any():
        return solid
    inside = ndimage.distance_transform_edt(mask)
    radius = np.sqrt(mask.sum() / np.pi)
    half = radius * np.sqrt(np.clip(1 - (1 - inside / inside.max()) ** 2, 0, 1))
    rng = np.random.default_rng(seed)
    bumps = ndimage.gaussian_filter(rng.standard_normal(mask.shape), max(1.0, radius / 3))
    bumps /= np.abs(bumps).max() or 1
    half *= 1 + 0.12 * bumps
    z = np.arange(depth)[:, None, None]
    return (np.abs(z - slice_z) <= half[None]) & mask[None]


def _tube(points, radius, sides=14):
    import pyvista as pv
    spline = pv.Spline(np.asarray(points, float), max(20, 6 * len(points)))
    if np.isscalar(radius):
        return spline.tube(radius=radius, n_sides=sides, capping=True)
    spline["r"] = np.interp(np.linspace(0, 1, spline.n_points),
                            np.linspace(0, 1, len(radius)), radius)
    return spline.tube(scalars="r", absolute=True, n_sides=sides, capping=True)


def _vessel_tree(start, direction, inside, length, radius, rng, nodes, levels=6):
    """Branching, tapering, gently curving vessel tree that stays inside the lung.

    Illustrative: real vessels divide in two again and again, each branch
    thinner and shorter, spreading out from the lung root to the edges.
    """
    tubes = []
    stack = [(np.asarray(start, float), direction / np.linalg.norm(direction),
              length, radius, levels)]
    while stack:
        p, d, L, r, left = stack.pop()
        end = p + d * L
        if not inside(end):
            end = p + d * L * 0.5
            if not inside(end):
                continue
            L *= 0.5
        bend = rng.normal(0, 0.12, 3) * L
        mid = (p + end) / 2 + bend
        tubes.append(_tube([p, mid, end], [r, r * 0.92, r * 0.82], 8))
        nodes.extend([mid, end])
        if left == 0 or r < 0.5:
            continue
        # split in two around a random axis across the branch
        axis = np.cross(d, rng.normal(size=3))
        axis /= np.linalg.norm(axis) or 1
        for sign in (+1, -1):
            angle = sign * rng.uniform(0.35, 0.65)
            child = (d * np.cos(angle) + np.cross(axis, d) * np.sin(angle)
                     + axis * np.dot(axis, d) * (1 - np.cos(angle)))
            stack.append((end, child / np.linalg.norm(child), L * rng.uniform(0.68, 0.82),
                          r * 0.74, left - 1))
    return tubes


def _merge(parts):
    import pyvista as pv
    parts = [p for p in parts if p is not None and p.n_points]
    if not parts:
        return None
    merged = pv.merge(parts) if len(parts) > 1 else parts[0]
    return merged.extract_surface(algorithm="dataset_surface").compute_normals(auto_orient_normals=False)


def _frame(lungs, body, f):
    """Landmarks of the chest in working pixels."""
    cols = np.nonzero(lungs.any(axis=0))[0]
    rows = np.nonzero(lungs.any(axis=1))[0]
    brows = np.nonzero(body.any(axis=1))[0]
    front, back = brows[0], brows[-1]
    return {"mid": (cols[0] + cols[-1]) / 2, "W": cols[-1] - cols[0],
            "top": rows[0], "D": rows[-1] - rows[0],
            "front": front, "back": back, "spine": back - 0.11 * (back - front), "f": f}


def _ellipsoid(shape, centre, radii, axis):
    """Boolean ellipsoid in (z, y, x) whose first radius lies along axis (x, y, z)."""
    out = np.zeros(shape, bool)
    reach = max(radii) + 1
    lo = [max(0, int(centre[i] - reach)) for i in (2, 1, 0)]
    hi = [min(shape[j], int(centre[i] + reach) + 1) for j, i in enumerate((2, 1, 0))]
    if any(h <= l for l, h in zip(lo, hi)):
        return out
    zz, yy, xx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    d = np.stack([xx - centre[0], yy - centre[1], zz - centre[2]], -1)
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    b = np.cross(a, [0, 1.0, 0])
    b /= np.linalg.norm(b) or 1
    c = np.cross(a, b)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = (
        (d @ a / radii[0]) ** 2 + (d @ b / radii[1]) ** 2 + (d @ c / radii[2]) ** 2) <= 1
    return out


def _heart(fr, solids, body, slice_z, height, depth):
    """Illustrative heart: ventricles pointing left-front-down, atria above and
    behind, filling the space between the lungs (the lungs are cut away)."""
    W, D, mid, top = fr["W"], fr["D"], fr["mid"], fr["top"]
    shape = (depth,) + body.shape
    heart = _ellipsoid(shape, (mid + 0.07 * W, top + 0.36 * D, slice_z + 0.3 * height),
                       (0.25 * W, 0.17 * W, 0.15 * W), (1.0, -0.55, 0.75))
    heart |= _ellipsoid(shape, (mid - 0.03 * W, top + 0.5 * D, slice_z + 0.14 * height),
                        (0.17 * W, 0.12 * W, 0.11 * W), (1.0, 0.2, 0.1))
    lungs = ndimage.binary_dilation(solids["right_lung"] | solids["left_lung"], iterations=1)
    heart &= ~lungs & body[None]
    labels, n = ndimage.label(heart)
    if n > 1:
        sizes = ndimage.sum(heart, labels, range(1, n + 1))
        heart = labels == (1 + int(np.argmax(sizes)))
    return heart


def _lung_floor(solids, depth):
    """For every (y, x): the z just below the lowest lung voxel, spread under the
    space between the lungs and smoothed: the upper surface of the diaphragm."""
    lung = solids["right_lung"] | solids["left_lung"]
    has = lung.any(axis=0)
    if not has.any():
        return np.full(lung.shape[1:], depth, float)
    lowest = depth - 1 - np.argmax(lung[::-1], axis=0)
    idx = ndimage.distance_transform_edt(~has, return_distances=False, return_indices=True)
    floor = lowest[idx[0], idx[1]].astype(float) + 1
    return ndimage.gaussian_filter(floor, 3)


def _diaphragm(floor, lungs, height, depth):
    """A thin muscular dome under both lungs and the heart between them."""
    from skimage.morphology import convex_hull_image
    inside = convex_hull_image(lungs) if lungs.any() else lungs
    thick = max(1.5, 0.012 * height)
    z = np.arange(depth)[:, None, None]
    return (z >= floor[None]) & (z <= floor[None] + thick) & inside[None]


def _great_vessels(fr, hila, to_scene, slice_z, apex_z, height, f):
    """Pulmonary trunk (to both lung roots), aorta with its arch, pulmonary veins."""
    if len(hila) < 2:
        return [], [], []
    W, D, mid, top, spine = fr["W"], fr["D"], fr["mid"], fr["top"], fr["spine"]

    def P(x, y, z):
        return np.array(to_scene(x * f, y * f, z))

    r = 0.05 * W * f
    # pulmonary trunk: from the right ventricle up and back, splitting to the lung roots
    base = P(mid + 0.04 * W, top + 0.3 * D, slice_z + 0.16 * height)
    fork = P(mid + 0.03 * W, top + 0.42 * D, slice_z - 0.06 * height)
    trunk = [_tube([base, (base + fork) / 2 + [0, -0.02 * W * f, 0], fork], [r * 1.1, r, r], 18)]
    for hilum in hila.values():
        knee = fork + (hilum - fork) * 0.5 + [0, 0.03 * W * f, 0.04 * W * f]
        trunk.append(_tube([fork, knee, hilum], [r * 0.8, r * 0.7, r * 0.6], 16))
    # aorta: up from the left ventricle, arching over the left lung root, down by the spine
    ra = 0.055 * W * f
    path = [P(mid - 0.02 * W, top + 0.45 * D, slice_z + 0.12 * height),
            P(mid - 0.03 * W, top + 0.38 * D, slice_z - 0.12 * height),
            P(mid + 0.0 * W, top + 0.42 * D, apex_z + 0.26 * height),
            P(mid + 0.07 * W, spine - 0.32 * (spine - top), apex_z + 0.2 * height),
            P(mid + 0.1 * W, spine - 0.12 * (spine - top), apex_z + 0.3 * height),
            P(mid + 0.08 * W, spine - 0.1 * (spine - top), slice_z + 0.1 * height),
            P(mid + 0.05 * W, spine - 0.08 * (spine - top), apex_z + 1.05 * height)]
    aorta = [_tube(path, ra, 20)]
    # the three branches leaving the top of the arch (to the head and arms)
    for dx, dy in ((-0.05, -0.02), (0.03, 0.0), (0.08, 0.04)):
        start = P(mid + dx * W, top + (0.42 + dy) * D, apex_z + 0.21 * height)
        end = P(mid + 1.6 * dx * W, top + (0.42 + dy) * D, apex_z - 0.02 * height)
        aorta.append(_tube([start, (start + end) / 2, end], [ra * 0.5, ra * 0.42, ra * 0.38], 12))
    # pulmonary veins: from each lung root down into the left atrium
    atrium = P(mid - 0.03 * W, top + 0.55 * D, slice_z + 0.12 * height)
    veins = []
    for hilum in hila.values():
        low = hilum + [0, -0.03 * W * f, -0.06 * W * f]
        veins.append(_tube([low, (low + atrium) / 2 + [0, 0.02 * W * f, 0], atrium],
                           [r * 0.55, r * 0.55, r * 0.6], 14))
    return trunk, aorta, veins


# ---------------------------------------------------------------- main
def reconstruct(results, progress=lambda text, fraction: None):
    """3D surfaces + numbers from the 2D results of steps 1-8."""
    image = results["K"] if "K" in results else results["I"]
    lungs = results["BW1"].astype(bool)
    dense = results["BW"].astype(bool)
    verdict = results.get("verdict")
    regions = results.get("regions", [])
    f = max(1, int(np.ceil(max(image.shape) / WORK_SIDE)))

    progress("Reading the regions of step 8", 0.05)
    tumour_full = np.zeros(lungs.shape, bool)
    spots = []                                        # normal dense spots: (x, y, radius)
    for (mask, offset), (_features, label, _score) in zip(split_regions(lungs & dense), regions):
        r0, c0 = offset
        if label:
            tumour_full[r0:r0 + mask.shape[0], c0:c0 + mask.shape[1]] |= mask
        else:
            ys, xs = np.nonzero(mask)
            spots.append((xs.mean() + c0, ys.mean() + r0, np.sqrt(mask.sum() / np.pi)))
    body = find_body(dense) | lungs

    lungs_s, tumour_s, body_s = _shrink(lungs, f), _shrink(tumour_full, f), _shrink(body, f)
    labels, count = ndimage.label(lungs_s)
    mid_x = lungs_s.shape[1] / 2
    pieces = {"right_lung": np.zeros_like(lungs_s), "left_lung": np.zeros_like(lungs_s)}
    for i in range(1, count + 1):
        part = labels == i
        key = "right_lung" if np.nonzero(part)[1].mean() < mid_x else "left_lung"
        pieces[key] |= part

    # heights (working pixels): lungs as tall as LUNG_HEIGHT x their front-back size
    rows = np.nonzero(lungs_s.any(axis=1))[0]
    front_back = (rows[-1] - rows[0] + 1) if rows.size else 40
    height = LUNG_HEIGHT * front_back
    top_margin = int(0.30 * height)                   # room for the trachea above
    apex_z = top_margin
    slice_z = apex_z + SLICE_LEVEL * height
    depth = int(apex_z + height + 6)

    progress("Growing the lungs above and below your slice", 0.15)
    meshes, solids = {}, {}
    for i, key in enumerate(("right_lung", "left_lung")):
        solid = solids[key] = _lung_solid(pieces[key], height, apex_z, depth)
        meshes[key] = to_polydata(surface(solid, (f, f, f), sigma=1.6), 70000)
        progress("Growing the lungs above and below your slice", 0.2 + 0.25 * i)

    progress("Shaping the tumour", 0.6)
    meshes["tumour"] = to_polydata(surface(_lobulated_mass(tumour_s, slice_z, depth),
                                           (f, f, f), sigma=0.9))

    def to_scene(x, y, z):                            # picture pixels / working z -> scene
        return (x, y, -(z - slice_z) * f)

    # lung roots (hilum): the inner middle of each lung at the slice
    hila = {}
    for key, part in pieces.items():
        ys, xs = np.nonzero(part)
        if xs.size:
            inner = xs.max() if key == "right_lung" else xs.min()
            hx = (0.7 * inner + 0.3 * xs.mean()) * f
            hila[key] = np.array(to_scene(hx, ys.mean() * f, slice_z - 0.08 * height))

    progress("Shaping the heart (illustrative)", 0.66)
    width = np.ptp(np.nonzero(lungs_s.any(axis=0))[0]) * f
    frame = _frame(lungs_s, body_s, f)
    floor = _lung_floor(solids, depth)
    heart = _heart(frame, solids, body_s, slice_z, height, depth)
    heart &= np.arange(depth)[:, None, None] < floor[None]          # rests on the diaphragm
    meshes["heart"] = to_polydata(surface(heart, (f, f, f), sigma=1.4), 30000)
    meshes["diaphragm"] = to_polydata(surface(_diaphragm(floor, lungs_s, height, depth),
                                              (f, f, f), sigma=1.2), 20000)

    progress("Drawing the vessels", 0.72)
    rng = np.random.default_rng(11)
    arteries, veins, artery_nodes = [], [], []
    for key, hilum in hila.items():
        inner = ndimage.binary_erosion(solids[key], iterations=2)

        def inside(p, inner=inner):
            x, y, z = int(p[0] / f), int(p[1] / f), int(round(slice_z - p[2] / f))
            return (0 <= z < inner.shape[0] and 0 <= y < inner.shape[1]
                    and 0 <= x < inner.shape[2] and inner[z, y, x])

        out = -1.0 if key == "right_lung" else 1.0
        # arteries leave the lung root a little higher, veins lower and in front
        art_root = hilum + np.array([0, 0.02 * width, 0.03 * width])
        vein_root = hilum + np.array([0.02 * out * width, -0.03 * width, -0.06 * width])
        nodes = []
        for d in ((0.35 * out, 0.1, 1.0), (out, 0.2, 0.1), (0.45 * out, 0.35, -1.0)):
            arteries += _vessel_tree(art_root, np.array(d, float), inside,
                                     0.16 * width, 0.022 * width, rng, nodes)
        for d in ((0.5 * out, -0.25, 0.8), (out, -0.1, -0.2), (0.35 * out, 0.0, -1.0)):
            veins += _vessel_tree(vein_root, np.array(d, float), inside,
                                  0.15 * width, 0.02 * width, rng, [])
        artery_nodes += nodes
    nodes = np.array(artery_nodes) if artery_nodes else np.zeros((0, 3))
    # the dense spots of your picture: vessels cut across, joined to the tree
    for x, y, r in spots:
        if not len(nodes):
            break
        spot = np.array([x, y, 0.0])
        near = nodes[np.argmin(np.linalg.norm(nodes - spot, axis=1))]
        beyond = spot + (spot - near) * 0.35
        radius = max(0.9, 0.8 * r)
        arteries.append(_tube([near, (near + spot) / 2, spot, beyond],
                              [radius * 1.2, radius * 1.1, radius, radius * 0.6], 10))
    trunk, aorta, pulmonary_veins = _great_vessels(frame, hila, to_scene, slice_z, apex_z,
                                                    height, f)
    meshes["arteries"] = _merge(arteries + trunk)
    meshes["veins"] = _merge(veins + pulmonary_veins)
    meshes["aorta"] = _merge(aorta)

    progress("Adding the airways (illustrative)", 0.78)
    meshes["airways"] = _airways(hila, f, to_scene, apex_z, height, lungs_s)

    progress("Adding ribs and spine (illustrative)", 0.86)
    meshes["bones"] = _bones(body_s, f, to_scene, apex_z, height)
    chest = _lung_solid(body_s, height * 1.05, apex_z - 0.03 * height, depth)
    meshes["chest"] = to_polydata(surface(chest, (f, f, f), sigma=2.0), 30000)

    # marching-cubes surfaces: move so the picture's slice sits at Z = 0
    for key in ("right_lung", "left_lung", "tumour", "chest", "heart", "diaphragm"):
        if meshes.get(key) is not None:
            meshes[key].points[:, 2] += slice_z * f

    progress("Measuring", 0.95)
    stats = _measure(lungs, tumour_full, pieces, f, height, verdict)
    cols = np.nonzero(body.any(axis=0))[0]
    stats["body_width"] = float(cols[-1] - cols[0] + 1) if cols.size else float(body.shape[1])
    stats.update(_locate(lungs, tumour_full, pieces, f))
    stats["vessel_spots"] = len(spots)
    return {"meshes": meshes, "image": image, "body": body, "stats": stats, "factor": f,
            "source": results.get("BW1")}


def _airways(hila, f, to_scene, apex_z, height, lungs):
    if len(hila) < 2:
        return None
    cols = np.nonzero(lungs.any(axis=0))[0]
    rows = np.nonzero(lungs.any(axis=1))[0]
    mid_x = (cols[0] + cols[-1]) / 2 * f
    front_y = (rows[0] + 0.35 * (rows[-1] - rows[0])) * f        # trachea: front third
    width = (cols[-1] - cols[0]) * f
    r = max(2.0, 0.045 * width)                                  # trachea radius
    carina = np.array(to_scene(mid_x, front_y + 0.1 * width, apex_z + 0.32 * height))
    top = np.array(to_scene(mid_x, front_y, apex_z - 0.12 * height))
    parts = [_tube([top, (top + carina) / 2, carina], r, 20)]
    # C-shaped cartilage rings along the trachea
    import pyvista as pv
    n_rings = int(np.linalg.norm(carina - top) / (2.2 * 0.35 * r)) - 1
    for i in range(1, max(1, n_rings)):
        centre = top + (carina - top) * i / n_rings
        ring = pv.ParametricTorus(ringradius=r * 1.02, crosssectionradius=r * 0.16,
                                  u_res=28, v_res=8, w_res=8)
        parts.append(ring.translate(centre, inplace=False))
    for hilum in hila.values():
        knee = carina + (hilum - carina) * np.array([0.55, 0.5, 0.35])
        parts.append(_tube([carina, knee, hilum], [r * 0.8, r * 0.7, r * 0.6], 16))
        # three lobar branches fanning out of each lung root
        outward = hilum - carina
        outward[2] = 0
        outward /= np.linalg.norm(outward) or 1
        for dz, spread in ((0.18, 0.5), (0.0, 0.7), (-0.2, 0.45)):
            tip = hilum + outward * spread * 0.25 * width + np.array([0, 0, dz * height * f])
            parts.append(_tube([hilum, (hilum + tip) / 2, tip], [r * 0.5, r * 0.38, r * 0.22], 12))
    return _merge(parts)


def _bones(body, f, to_scene, apex_z, height):
    import pyvista as pv

    contours, _ = cv2.findContours(body.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)[:, 0, :].astype(float) * f    # (x, y)
    cx, cy = outline[:, 0].mean(), outline[:, 1].mean()
    width = np.ptp(outline[:, 0])
    back, front = outline[:, 1].max(), outline[:, 1].min()
    rib_r = max(1.2, 0.011 * width)
    # angle round the chest: 0 = towards +x, +90 deg = back (rows grow backwards)
    angle = np.arctan2(outline[:, 1] - cy, outline[:, 0] - cx)

    spine_y = back - 0.11 * (back - front)
    sternum_y = front + 0.05 * (back - front)
    parts = []
    for k in range(10):
        t = 0.06 + 0.08 * k                                  # rib heights (0 apex .. 1 base)
        s = _width_profile(min(t, 0.95)) * 0.9
        ring = np.column_stack([cx + (outline[:, 0] - cx) * s, cy + (outline[:, 1] - cy) * s])
        for side in (+1, -1):                                 # +x half, -x half of the chest
            # from beside the spine (back) round the side to the front, stopping
            # short of the sternum (costal cartilage); angle measured from the back
            from_back = np.abs(np.mod(angle - np.pi / 2 + np.pi, 2 * np.pi) - np.pi)
            on_side = np.sign(outline[:, 0] - cx) == side
            sel = np.where(on_side & (from_back > 0.25) & (from_back < 2.55))[0]
            if len(sel) < 6:
                continue
            sel = sel[np.argsort(from_back[sel])]
            pts = ring[sel][::max(1, len(sel) // 14)]
            # the rib starts on the side of the vertebra (head and neck of the rib)
            joint = np.array([[cx + side * 0.07 * width, spine_y - 0.02 * width]])
            pts = np.vstack([joint, pts])
            # ribs slope down towards the front
            drop = (back - pts[:, 1]) / max(1.0, back - front) * 0.2 * height
            path = [to_scene(x, y, apex_z + t * height + d) for (x, y), d in zip(pts, drop)]
            # costal cartilage, in one smooth piece with the rib: ribs 1-7 reach the
            # sternum, ribs 8-10 join the costal arch below it
            front_t = t + 0.2
            if k < 7:
                jx, jy = cx + side * 0.025 * width, sternum_y
                level = min(front_t - 0.04 - 0.015 * k, 0.72)
            else:
                jx = cx + side * (0.04 + 0.05 * (k - 6)) * width
                jy = sternum_y + 0.02 * (k - 6) * (back - front)
                level = 0.7 + 0.04 * (k - 7)
            end = np.array(path[-1])
            joint = np.array(to_scene(jx, jy, apex_z + level * height))
            bow = end + (joint - end) * 0.55 + np.array([0, -0.012 * width, 0])
            parts.append(_tube(path + [tuple(bow), tuple(joint)], rib_r, 10))

    for k in range(13):                                       # vertebrae with gaps (discs)
        z = apex_z - 0.15 * height + k * 0.095 * height
        parts.append(pv.Cylinder(center=to_scene(cx, spine_y, z), direction=(0, 0, 1),
                                 radius=0.055 * width, height=0.07 * height * f, resolution=24))
        parts.append(pv.Cylinder(center=to_scene(cx, spine_y + 0.07 * width, z),
                                 direction=(0, 1, -0.4), radius=0.012 * width,
                                 height=0.07 * width, resolution=10))
    # collarbones (clavicles): from the top of the sternum out and back to the shoulders
    for side in (+1, -1):
        path = [to_scene(cx + side * 0.03 * width, sternum_y, apex_z + 0.08 * height),
                to_scene(cx + side * 0.16 * width, sternum_y - 0.01 * width, apex_z + 0.02 * height),
                to_scene(cx + side * 0.27 * width, sternum_y + 0.06 * (back - front),
                         apex_z - 0.0 * height),
                to_scene(cx + side * 0.36 * width, sternum_y + 0.16 * (back - front),
                         apex_z - 0.02 * height)]
        parts.append(_tube(path, [rib_r * 1.7, rib_r * 1.4, rib_r * 1.4, rib_r * 1.8], 12))
    # sternum: a flat plate, widest at the top (manubrium), ending in a point
    sy = front + 0.05 * (back - front)
    path = [to_scene(cx, sy, apex_z + t * height) for t in (0.1, 0.25, 0.45, 0.65, 0.75)]
    plate = _tube(path, [0.032 * width, 0.022 * width, 0.02 * width, 0.017 * width, 0.012 * width], 16)
    plate.points[:, 1] = sy + (plate.points[:, 1] - sy) * 0.25
    parts.append(plate)
    return _merge([p.triangulate() for p in parts])


def _measure(lungs, tumour, pieces, f, height, verdict):
    """Sizes in pixels of the picture; heights and volumes are estimates."""
    stats = {"verdict": verdict, "lung_area": int(lungs.sum()), "tumour_area": int(tumour.sum())}
    # volume of a lung grown with _width_profile: area x height x mean(profile^2)
    ts = np.linspace(0, 1, 200)
    shape_factor = float(np.mean([_width_profile(t) ** 2 for t in ts])) * (1 - DIAPHRAGM / 3)
    total = 0.0
    for key, part in pieces.items():
        volume = part.sum() * f * f * height * f * shape_factor
        stats[key + "_volume"] = float(volume)
        total += volume
    stats["lung_volume"] = total
    stats["lung_height"] = float(height * f)
    if tumour.any():
        radius = np.sqrt(tumour.sum() / np.pi)
        stats["tumour_diameter"] = float(2 * radius)
        stats["tumour_height"] = float(2 * radius)
        stats["tumour_volume"] = float(4 / 3 * np.pi * radius ** 3)
        stats["tumour_share"] = 100 * stats["tumour_volume"] / max(1.0, total)
        inside = ndimage.distance_transform_edt(lungs | tumour)
        stats["tumour_depth"] = float(inside[tumour].max())
        cy, cx = ndimage.center_of_mass(tumour)
        stats["tumour_side"] = "Right lung" if cx < lungs.shape[1] / 2 else "Left lung"
        stats["tumour_center"] = (float(cy), float(cx))
    return stats


def _locate(lungs, tumour, pieces, f):
    """Where the tumour lies inside its lung, in words a doctor uses (from the slice)."""
    if not tumour.any():
        return {}
    cy, cx = ndimage.center_of_mass(tumour)
    side = "right_lung" if cx < lungs.shape[1] / 2 else "left_lung"
    part = ndimage.zoom(pieces[side].astype(np.uint8), f, order=0)[:lungs.shape[0], :lungs.shape[1]]
    part = np.pad(part, ((0, lungs.shape[0] - part.shape[0]), (0, lungs.shape[1] - part.shape[1])))
    part = part.astype(bool) | (tumour & lungs) | tumour
    ys, xs = np.nonzero(part)
    front_back = (cy - ys.min()) / max(1, ys.max() - ys.min())
    inner_x = xs.max() if side == "right_lung" else xs.min()        # edge next to the heart
    outer_x = xs.min() if side == "right_lung" else xs.max()
    lateral = abs(cx - inner_x) / max(1, abs(outer_x - inner_x))
    # distance from the tumour's edge to the lung lining (pleura)
    to_edge = ndimage.distance_transform_edt(lungs | tumour)
    pleura = float(to_edge[tumour].min()) - 1
    hilum = np.array([0.7 * inner_x + 0.3 * xs.mean(), ys.mean()])
    to_hilum = float(np.linalg.norm(np.array([cx, cy]) - hilum))
    if side == "right_lung":
        lobe = "Right upper / middle lobe" if front_back < 0.45 else "Right lower lobe"
    else:
        lobe = "Left upper lobe (lingula)" if front_back < 0.45 else "Left lower lobe"
    return {
        "lobe": lobe,
        "front_back": "anterior (front)" if front_back < 0.38 else
                      "posterior (back)" if front_back > 0.62 else "middle (front-back)",
        "zone": "central (inner third, near the lung root)" if lateral < 1 / 3 else
                "peripheral (outer two thirds)",
        "pleura_px": max(0.0, pleura),
        "touches_pleura": pleura <= 2,
        "hilum_px": to_hilum,
        "lateral": float(lateral),
    }


TYPICAL_CHEST_CM = 32.0      # adult chest width, left to right, at mid-lung level


def size_category(mm):
    """T-category by tumour size alone (TNM 8th edition)."""
    for limit, name in ((10, "T1a"), (20, "T1b"), (30, "T1c"), (40, "T2a"), (50, "T2b"),
                        (70, "T3")):
        if mm <= limit:
            return name
    return "T4"


def in_mm(stats, chest_cm=TYPICAL_CHEST_CM):
    """The estimated sizes in mm / ml, scaled so the chest is chest_cm wide."""
    scale = chest_cm * 10 / max(1.0, stats.get("body_width", 1.0))           # mm per pixel
    out = {"scale": scale, "chest_cm": chest_cm,
           "lung_height_mm": stats["lung_height"] * scale,
           "lung_volume_l": stats["lung_volume"] * scale ** 3 / 1e6,
           "right_l": stats.get("right_lung_volume", 0) * scale ** 3 / 1e6,
           "left_l": stats.get("left_lung_volume", 0) * scale ** 3 / 1e6}
    if "tumour_diameter" in stats:
        out.update({
            "tumour_mm": stats["tumour_diameter"] * scale,
            "tumour_height_mm": stats["tumour_height"] * scale,
            "tumour_ml": stats["tumour_volume"] * scale ** 3 / 1000,
            "depth_mm": stats["tumour_depth"] * scale,
            "pleura_mm": stats.get("pleura_px", 0) * scale,
            "hilum_mm": stats.get("hilum_px", 0) * scale,
        })
        out["category"] = size_category(out["tumour_mm"])
    return out
