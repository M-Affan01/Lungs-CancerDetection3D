"""Find and measure the lungs, airways, vessels and nodule candidates in a CT volume.

The work is done on a lighter copy of the scan, about 1.4 mm per voxel
(block-averaged), so a 500-slice scan takes seconds, not minutes. Measures that
need the full detail (emphysema index, lung density) go back to the original
voxels.

Pipeline (every threshold is in Hounsfield units, HU: air -1000, water 0):
    1. body      largest object denser than -500 HU, holes filled slice by slice
    2. air       everything darker than -400 HU inside the body
    3. airways   trachea found in the top slices, grown down the bronchi with a
                 threshold that rises until the region starts to leak
    4. lungs     the big air regions minus the airways, split into right and left
    5. region    each lung with its vessels and nodules filled in (a 2D closing
                 slice by slice catches nodules stuck to the chest wall)
    6. vessels   voxels denser than -500 HU inside the lungs
    7. nodules   compact, roughly round dense blobs 3-35 mm across; long thin
                 blobs are vessels and are dropped
"""

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage.measure import regionprops

WORK_SPACING = 1.4        # mm, target voxel size of the working copy
BODY_HU = -500
AIR_HU = -400
DENSE_HU = -500
EMPHYSEMA_HU = -950       # %LAA-950: share of lung darker than this
NODULE_MIN_MM, NODULE_MAX_MM = 4.0, 40.0
NODULE_MAX_ELONGATION = 2.6
NODULE_MAX_HU = 150       # brighter on average: contrast-filled vessel or calcium
NODULE_MAX_STRETCH = 1.8  # longest axis / ball diameter (a ball gives 0.9)
MAX_NODULES = 15
NODULE_WALL_MM = 15.0     # radius of the closing that brings in wall-attached tumours

RIGHT, LEFT = 1, 2
SIDE_NAME = {RIGHT: "Right", LEFT: "Left"}


@dataclass
class Nodule:
    index: int
    center_mm: tuple          # (z, y, x) in mm from the first voxel
    center_voxel: tuple       # (z, y, x) in the ORIGINAL volume
    diameter_mm: float        # diameter of a ball with the same volume
    length_mm: float          # longest axis
    volume_mm3: float
    mean_hu: float
    elongation: float
    side: str
    zone: str
    label: int                # label in Study.nodule_labels
    attached: float = 0.0     # share of its surroundings outside the lung (0 = free)
    reference: bool = False   # overlaps a tumour drawn by experts (when available)

    @property
    def kind(self):
        return "Solid" if self.mean_hu > -300 else "Part-solid / ground-glass"

    @property
    def size_band(self):
        d = self.diameter_mm
        if d < 6:
            return "< 6 mm"
        if d < 8:
            return "6-8 mm"
        if d < 15:
            return "8-15 mm"
        return "> 15 mm"


@dataclass
class Study:
    volume: object            # volume_io.Volume, original resolution
    hu: np.ndarray            # working copy (z, y, x)
    spacing: tuple            # working voxel size, mm
    factors: tuple            # original voxels per working voxel along (z, y, x)
    body: np.ndarray
    lungs: np.ndarray         # uint8: 0 outside, 1 right lung, 2 left lung (filled)
    airways: np.ndarray
    vessels: np.ndarray
    nodule_labels: np.ndarray
    nodules: list
    stats: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    @property
    def voxel_ml(self):
        return float(np.prod(self.spacing)) / 1000.0


# ---------------------------------------------------------------- helpers
def _steps_for(spacing):
    return tuple(max(1, int(round(WORK_SPACING / s))) for s in spacing)


def downsample(hu, factors):
    """Block-average by integer factors (memory friendly: works in slabs)."""
    fz, fy, fx = factors
    if factors == (1, 1, 1):
        return hu.copy()
    nz, ny, nx = (n // f for n, f in zip(hu.shape, factors))
    out = np.empty((nz, ny, nx), np.int16)
    slab = max(1, 64 // fz)
    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        block = hu[z0 * fz:z1 * fz, :ny * fy, :nx * fx].astype(np.float32)
        block = block.reshape(z1 - z0, fz, ny, fy, nx, fx).mean(axis=(1, 3, 5))
        out[z0:z1] = np.rint(block)
    return out


def _largest(mask, keep=1, structure=None):
    labels, count = ndimage.label(mask, structure)
    if count == 0:
        return np.zeros_like(mask), []
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    order = np.argsort(sizes)[::-1][:keep]
    return labels, [(int(i), int(sizes[i])) for i in order if sizes[i] > 0]


def _fill_slices(mask):
    """Fill holes in every axial slice (one labelling pass for the whole stack)."""
    in_slice = np.zeros((3, 3, 3), bool)
    in_slice[1] = ndimage.generate_binary_structure(2, 1)   # no links between slices
    labels, count = ndimage.label(~mask, in_slice)
    if count == 0:
        return mask.copy()
    outside = np.zeros(count + 1, bool)
    for face in (labels[:, 0, :], labels[:, -1, :], labels[:, :, 0], labels[:, :, -1]):
        outside[np.unique(face)] = True
    outside[0] = True                                       # label 0 = the mask itself
    return mask | ~outside[labels]


def _close_slices(mask, radius_px):
    if radius_px < 1:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius_px + 1,) * 2)
    out = np.empty_like(mask)
    pad = radius_px + 1
    for z in range(mask.shape[0]):
        layer = np.pad(mask[z].astype(np.uint8), pad)
        layer = cv2.morphologyEx(layer, cv2.MORPH_CLOSE, kernel)
        out[z] = layer[pad:-pad, pad:-pad].astype(bool)
    return out


# ---------------------------------------------------------------- calibration
def _tube_blobs(layer_air, layer_body, layer_hu, pixel_mm2, dark_level):
    """Small, round, very dark blobs near the middle of one slice (trachea-like).
    Yields (cy, cx, median value)."""
    body_x = np.flatnonzero(layer_body.any(axis=0))
    if body_x.size == 0:
        return
    mid, width = (body_x[0] + body_x[-1]) / 2, body_x[-1] - body_x[0]
    labels, _ = ndimage.label(layer_air)
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        blob = labels[sl] == i
        area = blob.sum() * pixel_mm2
        if not 40 <= area <= 700 or blob.sum() / blob.size < 0.45:
            continue
        cy, cx = ndimage.center_of_mass(blob)
        cy, cx = cy + sl[0].start, cx + sl[1].start
        if abs(cx - mid) > 0.12 * width:
            continue
        value = float(np.median(layer_hu[sl][blob]))
        if value < dark_level:
            yield cy, cx, value


def _tube_slices(hu, air, body, zs, pixel_mm2, dark_level):
    return sum(any(True for _ in _tube_blobs(air[z], body[z], hu[z], pixel_mm2, dark_level))
               for z in zs)


def prepare(volume):
    """Check the scan before the analysis: HU scale and head/feet direction.

    HU scale: air outside the body must read about -1000 HU and soft tissue
    (muscle, blood) about +40 HU. Some exported or processed scans are off (e.g.
    air at -750), which would ruin every density measure, so the values are
    mapped linearly onto the true scale.

    Direction: files do not agree on whether the first slice is at the head or
    at the feet. The trachea (a round air tube in the middle of the body) only
    runs above the lungs' midpoint, so the end of the lungs where more slices
    show it is the head. The volume is flipped so that slice 0 is the head end.

    Sets volume.calibration = (air_raw, tissue_raw, changed) and volume.flipped."""
    if getattr(volume, "prepared", False):
        return
    sample = volume.hu[::2, ::4, ::4]
    in_view = sample > -1500                          # outside the scanner's circle: padding
    labels, top = _largest(sample > BODY_HU)
    body = _fill_slices(labels == top[0][0]) if top else np.zeros_like(in_view)
    outside = sample[in_view & ~body & (sample < BODY_HU)]
    tissue = sample[body & (sample > -200) & (sample < 200)]
    air_raw = float(np.median(outside)) if outside.size > 500 else None
    tissue_raw = float(np.median(tissue)) if tissue.size > 500 else None
    changed = air_raw is not None and tissue_raw is not None and \
        (abs(air_raw + 1000) > 60 or abs(tissue_raw - 40) > 120)

    if air_raw is not None and tissue_raw is not None:
        span = tissue_raw - air_raw
        air_level, dark_level = air_raw + 0.6 * span, air_raw + 0.15 * span
    else:
        air_level, dark_level = -400, -850
    pixel_mm2 = volume.spacing[1] * volume.spacing[2] * 16
    air = (sample < air_level) & body
    area = air.sum(axis=(1, 2))
    flipped = False
    if area.max() > 0:
        zs = np.flatnonzero(area > 0.2 * area.max())
        z0, z1 = int(zs[0]), int(zs[-1])
        third = max(2, (z1 - z0) // 3)
        top = _tube_slices(sample, air, body, range(max(0, z0 - third), z0 + third),
                           pixel_mm2, dark_level)
        bottom = _tube_slices(sample, air, body, range(z1 - third, min(len(area), z1 + third)),
                              pixel_mm2, dark_level)
        flipped = bottom > top
    if flipped:
        volume.hu = np.ascontiguousarray(volume.hu[::-1])

    if changed:
        scale = (40.0 + 1000.0) / max(1.0, tissue_raw - air_raw)
        hu = volume.hu
        for z0 in range(0, hu.shape[0], 32):
            block = hu[z0:z0 + 32].astype(np.float32)
            padding = block <= -1500
            block = (block - air_raw) * scale - 1000.0
            block[padding] = -2000
            hu[z0:z0 + 32] = np.clip(np.rint(block), -2048, 4095)
    volume.calibration = (air_raw, tissue_raw, changed)
    volume.flipped = flipped
    volume.prepared = True


# ---------------------------------------------------------------- steps
def find_body(hu):
    labels, top = _largest(hu > BODY_HU)
    if not top:
        raise ValueError("No body found in this scan (nothing denser than -500 HU).")
    return _fill_slices(labels == top[0][0])


def trachea_candidates(hu, air, body, spacing, lung_top):
    """Trachea-like blobs in the slices at the top of the chest (the gullet can
    look the same; grow_airways tells them apart). Yields ((z, y, x), air HU),
    top slice first."""
    zs = np.flatnonzero(air.any(axis=(1, 2)))
    if zs.size == 0:
        return
    pixel_mm2 = spacing[1] * spacing[2]
    stop = max(zs[0], lung_top) + int(round(40 / spacing[0]))    # 4 cm below the apex
    for z in range(zs[0], min(stop, hu.shape[0] - 1) + 1):
        for cy, cx, value in _tube_blobs(air[z], body[z], hu[z], pixel_mm2, -850):
            yield (z, int(round(cy)), int(round(cx))), value


def grow_airways(hu, air, seed, air_hu, voxel_ml):
    """Grow from the trachea with a rising threshold; stop before it leaks into
    the lungs (volume jumps by half in one step, or passes 200 ml). Only the middle half
    of the chest (left-right) is searched: the trachea and main bronchi are there."""
    nx = hu.shape[2]
    x0 = max(0, min(seed[2] - nx // 4, nx - nx // 2))
    box = (slice(None), slice(None), slice(x0, x0 + nx // 2))
    grown = _grow_airways(hu[box], air[box], (seed[0], seed[1], seed[2] - x0), air_hu, voxel_ml)
    if grown is None:
        return None
    out = np.zeros(hu.shape, bool)
    out[box] = grown
    return out


def _grow_airways(hu, air, seed, air_hu, voxel_ml):
    structure = ndimage.generate_binary_structure(3, 1)
    best, previous = None, 0.0
    for threshold in np.arange(air_hu + 20, air_hu + 220, 10):
        region = (hu < threshold) & air
        if not region[seed]:
            continue
        labels, _ = ndimage.label(region, structure)
        grown = labels == labels[seed]
        volume = grown.sum() * voxel_ml
        if volume > 200 or (previous > 3 and volume > 1.5 * previous):
            break
        best, previous = grown, volume
    return best


def split_lungs(lungs, body):
    """Label the two lungs: 1 = patient's right (left of the image), 2 = left.
    Worked out on a half-size copy (8 times fewer voxels), then scaled back."""
    small = _split_lungs(lungs[::2, ::2, ::2], body[::2, ::2, ::2])
    up = small.repeat(2, 0).repeat(2, 1).repeat(2, 2)[:lungs.shape[0], :lungs.shape[1], :lungs.shape[2]]
    out = np.zeros(lungs.shape, np.uint8)
    out[:up.shape[0], :up.shape[1], :up.shape[2]] = up
    out[~lungs] = 0
    for _ in range(3):                                 # voxels at the edges of the copy
        missing = lungs & (out == 0)
        if not missing.any():
            break
        for k in (RIGHT, LEFT):
            out[ndimage.binary_dilation(out == k) & missing & (out == 0)] = k
    missing = lungs & (out == 0)
    if missing.any():                                  # tiny leftovers: nearest side
        xs = np.flatnonzero(body.any(axis=(0, 1)))
        mid = (xs[0] + xs[-1]) // 2 if xs.size else lungs.shape[2] // 2
        column = np.arange(lungs.shape[2])[None, None, :]
        out[missing & (column < mid)] = RIGHT
        out[missing & (column >= mid)] = LEFT
    return out


def _split_lungs(lungs, body):
    labels, top = _largest(lungs, keep=2)
    if len(top) == 2 and top[1][1] >= 0.2 * top[0][1]:
        parts = [labels == top[0][0], labels == top[1][0]]
    else:
        parts = None
        depth = ndimage.distance_transform_cdt(lungs, metric="taxicab")   # erosion steps
        for step in range(1, 9):                       # erode until they come apart
            labels, top = _largest(depth > step, keep=2)
            if len(top) == 2 and top[1][1] >= 0.2 * top[0][1]:
                markers = np.zeros(lungs.shape, np.uint8)
                markers[labels == top[0][0]] = 1
                markers[labels == top[1][0]] = 2
                # grow back inside the lungs: every voxel joins the nearest marker
                _, (iz, iy, ix) = ndimage.distance_transform_edt(markers == 0, return_indices=True)
                markers = np.where(lungs, markers[iz, iy, ix], 0).astype(np.uint8)
                parts = [markers == 1, markers == 2]
                break
        if parts is None:                              # last resort: the body's midline
            xs = np.flatnonzero(body.any(axis=(0, 1)))
            mid = (xs[0] + xs[-1]) // 2 if xs.size else lungs.shape[2] // 2
            left_half = np.zeros_like(lungs)
            left_half[:, :, :mid] = True
            parts = [lungs & left_half, lungs & ~left_half]

    out = np.zeros(lungs.shape, np.uint8)
    centers = [ndimage.center_of_mass(p)[2] if p.any() else 0 for p in parts]
    first_right = centers[0] <= centers[1]
    out[parts[0]] = RIGHT if first_right else LEFT
    out[parts[1]] = LEFT if first_right else RIGHT
    return out


def fill_lungs(sides, body, spacing, radius_mm=5.0):
    """Each lung with its vessels and nodules inside (a 2D closing, slice by
    slice, rolls a ball of this radius along the lung's outline)."""
    radius = int(round(radius_mm / spacing[2]))
    filled = np.zeros_like(sides)
    for k in (RIGHT, LEFT):
        region = _close_slices(_fill_slices(sides == k), radius) & body
        filled[region & (filled == 0)] = k
    return filled


def open_with_ball(mask, radius_mm, spacing):
    """Opening with a ball of this radius (in mm), done with two distance
    transforms: exact for any voxel size and much faster than a big structuring
    element."""
    core = ndimage.distance_transform_edt(mask, sampling=spacing) > radius_mm
    if not core.any():
        return core
    return ndimage.distance_transform_edt(~core, sampling=spacing) <= radius_mm


def find_nodules(hu, lungs, spacing, factors, extent, inner=None):
    """Round dense blobs inside the lungs, found at two scales.

    An opening (erosion, then dilation) with a ball removes everything thinner
    than the ball. A 4 mm ball frees big tumours from the vessels and chest wall
    they touch; the smallest ball (one voxel) keeps small nodules. Each blob is
    kept if it is the right size and roughly round (not a stretched vessel).

    `inner` is the tighter lung mask: the share of a blob's surroundings outside
    it says how much the blob touches the mediastinum or the chest wall. Blobs
    at the lung root (hilum) are mostly vessels and lymph nodes, so the list is
    ranked by size x (1 - that share): free-standing round blobs come first."""
    if inner is None:
        inner = lungs > 0
    box = ndimage.find_objects((lungs > 0).astype(np.uint8))
    if not box or box[0] is None:
        return [], np.zeros(hu.shape, np.uint16)
    box = box[0]
    dense = (hu[box] > DENSE_HU) & (lungs[box] > 0)
    voxel_mm3 = float(np.prod(spacing))
    z_top, z_bottom = extent
    offset = np.array([sl.start for sl in box])

    taken = np.zeros(dense.shape, bool)
    found = []
    for radius_mm, min_mm, max_stretch in ((4.0, 8.0, 2.4), (None, NODULE_MIN_MM, NODULE_MAX_STRETCH)):
        if radius_mm:
            blobs = open_with_ball(dense, radius_mm, spacing)
        else:
            blobs = ndimage.binary_opening(dense, ndimage.generate_binary_structure(3, 1))
        labels, _ = ndimage.label(blobs, ndimage.generate_binary_structure(3, 3))
        for region in regionprops(labels, intensity_image=hu[box], spacing=spacing):
            volume = region.area                          # mm^3 (spacing given)
            diameter = (6 * volume / np.pi) ** (1 / 3)
            if not min_mm <= diameter <= NODULE_MAX_MM or region.area / voxel_mm3 < 4:
                continue
            eig = np.sort(region.inertia_tensor_eigvals)
            elongation = float(np.sqrt(eig[-1] / max(eig[0], 1e-6)))
            length = float(region.axis_major_length)
            if elongation > NODULE_MAX_ELONGATION or length > max_stretch * diameter:
                continue
            if region.intensity_mean > NODULE_MAX_HU:     # contrast-filled vessel or bone
                continue
            crop = region.slice
            mask = labels[crop] == region.label
            if taken[crop][mask].mean() > 0.3:            # already found at the bigger scale
                continue
            taken[crop] |= mask
            pad = tuple(slice(max(0, sl.start + o - 2), sl.stop + o + 2) for sl, o in zip(crop, offset))
            local = np.zeros([p.stop - p.start for p in pad], bool)
            inset = tuple(slice(sl.start + o - p.start, sl.stop + o - p.start)
                          for sl, o, p in zip(crop, offset, pad))
            local[inset] = mask
            shell = ndimage.binary_dilation(local, iterations=2) & ~local
            attached = float((~inner[pad][shell]).mean()) if shell.any() else 0.0
            cz, cy, cx = region.centroid                  # mm, inside the box
            vz, vy, vx = (int(round(c / sp)) + o for c, sp, o in zip((cz, cy, cx), spacing, offset))
            vz, vy, vx = (min(v, n - 1) for v, n in zip((vz, vy, vx), lungs.shape))
            rel = (vz - z_top) / max(1, z_bottom - z_top)
            zone = "Upper" if rel < 1 / 3 else "Middle" if rel < 2 / 3 else "Lower"
            found.append(dict(
                center_mm=(vz * spacing[0], vy * spacing[1], vx * spacing[2]),
                center_voxel=tuple(int((v + 0.5) * f) for v, f in zip((vz, vy, vx), factors)),
                diameter_mm=float(diameter), length_mm=length,
                volume_mm3=float(volume), mean_hu=float(region.intensity_mean),
                elongation=elongation, side=SIDE_NAME.get(int(lungs[vz, vy, vx]), "Centre"),
                zone=zone, label=0, attached=attached,
                crop=tuple(slice(sl.start + o, sl.stop + o) for sl, o in zip(crop, offset)),
                mask=mask))

    found.sort(key=lambda n: -n["diameter_mm"] * (1 - n["attached"]))
    nodule_labels = np.zeros(hu.shape, np.uint16)
    nodules = []
    for i, data in enumerate(found[:MAX_NODULES], start=1):
        crop, mask = data.pop("crop"), data.pop("mask")
        nodule_labels[crop][mask] = i
        data["label"] = i
        nodules.append(Nodule(index=i, **data))
    return nodules, nodule_labels


# ---------------------------------------------------------------- measures
def _native_lung_measures(volume, lungs, factors, extent):
    """Density measures on the full-resolution voxels inside the lung region."""
    fz, fy, fx = factors
    hu = volume.hu
    counts = {k: [0, 0] for k in ("all", RIGHT, LEFT, "Upper", "Middle", "Lower")}
    histogram = np.zeros(200, np.int64)               # -1100 .. 900 HU, 10 HU bins
    total, sum_hu = 0, 0.0
    z_top, z_bottom = extent
    for z in range(lungs.shape[0]):
        layer = lungs[z]
        if not layer.any():
            continue
        up = np.repeat(np.repeat(layer, fy, axis=0), fx, axis=1)
        rel = (z - z_top) / max(1, z_bottom - z_top)
        zone = "Upper" if rel < 1 / 3 else "Middle" if rel < 2 / 3 else "Lower"
        for oz in range(z * fz, min((z + 1) * fz, hu.shape[0])):
            values_all = hu[oz, :up.shape[0], :up.shape[1]]
            for k in (RIGHT, LEFT):
                sel = values_all[up == k]
                low = int((sel < EMPHYSEMA_HU).sum())
                for key in ("all", k, zone):
                    counts[key][0] += low
                    counts[key][1] += sel.size
                total += sel.size
                sum_hu += float(sel.sum(dtype=np.int64))
                histogram += np.bincount(np.clip((sel + 1100) // 10, 0, 199), minlength=200)
    laa = {k: (100.0 * low / n if n else 0.0) for k, (low, n) in counts.items()}
    mean = sum_hu / total if total else 0.0
    return laa, mean, histogram


def _reference(volume, prefix):
    """A label file stored next to the scan: IMG_x -> MASK_x (lungs) or TUMOUR_x."""
    path = Path(volume.source)
    if not path.is_file() or not path.name.upper().startswith("IMG_"):
        return None
    ref_path = path.with_name(prefix + path.name[4:])
    if not ref_path.exists():
        return None
    from src.ct3d.volume_io import load_volume
    ref = load_volume(ref_path).hu
    if ref.shape != volume.hu.shape:
        return None
    if getattr(volume, "flipped", False):
        ref = ref[::-1]
    return ref > 0


def _on_work_grid(mask, factors, shape):
    fz, fy, fx = factors
    nz, ny, nx = shape
    return mask[fz // 2:nz * fz:fz, fy // 2:ny * fy:fy, fx // 2:nx * fx:fx]


def compare_with_references(volume, lungs, nodule_labels, nodules, factors):
    """Check our result against expert labels, when the dataset ships them:
    lung masks (Dice overlap) and tumour masks (was the tumour found?)."""
    out = {}
    ref = _reference(volume, "MASK_")
    if ref is not None:
        ref = _on_work_grid(ref, factors, lungs.shape)
        ours = lungs > 0
        out["dice"] = float(2 * (ref & ours).sum() / max(1, ref.sum() + ours.sum()))
    ref = _reference(volume, "TUMOUR_")
    if ref is not None:
        ref_full = ref
        ref = _on_work_grid(ref, factors, lungs.shape)
        out["tumour_mask"] = ref
        hits = np.unique(nodule_labels[ref])
        hits = [int(h) for h in hits if h > 0]
        labels, count = ndimage.label(ref_full)
        out["tumours"] = dict(
            count=int(count),
            volume_ml=float(ref_full.sum() * np.prod(volume.spacing) / 1000),
            found_as=hits,
            centers=[tuple(int(c) for c in ndimage.center_of_mass(labels == i))
                     for i in range(1, count + 1)])
        for n in nodules:
            n.reference = n.label in hits
    return out


# ---------------------------------------------------------------- main
def analyse(volume, progress=lambda text, fraction: None):
    notes = []
    progress("Checking the HU scale and the head-feet direction", 0.02)
    prepare(volume)
    air_raw, tissue_raw, changed = volume.calibration
    if changed:
        notes.append(f"HU scale corrected: outside air read {air_raw:.0f} and soft tissue "
                     f"{tissue_raw:.0f}; they were mapped to -1000 and +40 HU.")
    if volume.flipped:
        notes.append("The file starts at the feet; slices were turned around so the "
                     "head is at the top.")
    factors = _steps_for(volume.spacing)
    spacing = tuple(s * f for s, f in zip(volume.spacing, factors))
    progress("Making a light working copy", 0.05)
    hu = downsample(volume.hu, factors)
    voxel_ml = float(np.prod(spacing)) / 1000.0

    progress("Finding the body", 0.15)
    body = find_body(hu)

    progress("Finding air inside the chest", 0.25)
    air_all = (hu < AIR_HU) & body
    labels, top = _largest(air_all, keep=3)
    if not top or top[0][1] * voxel_ml < 300:
        raise ValueError("No lungs found: this does not look like a chest CT scan.")
    big = top[0][1]
    keep = [i for i, size in top[:2] if size >= 0.15 * big and size * voxel_ml >= 200]
    air = np.isin(labels, keep)
    del labels
    lung_top = int(np.flatnonzero(air.any(axis=(1, 2)))[0])

    progress("Tracing the airways", 0.35)
    airways = np.zeros_like(air)
    air_hu = None
    for tried, (seed, seed_hu) in enumerate(trachea_candidates(hu, air_all, body, spacing,
                                                               lung_top)):
        if tried >= 12:
            break
        grown = grow_airways(hu, body, seed, seed_hu, voxel_ml)
        # the real trachea is big enough and reaches down between the lungs
        if grown is not None and grown.sum() * voxel_ml >= 10 and \
                np.flatnonzero(grown.any(axis=(1, 2)))[-1] > lung_top + 30 / spacing[0]:
            airways, air_hu = grown, seed_hu
            break
    if air_hu is None:
        notes.append("The trachea was not found in the top slices, so airways are not shown.")

    progress("Separating the right and left lung", 0.45)
    lungs_air = air & ~ndimage.binary_dilation(airways, iterations=1)
    sides = split_lungs(lungs_air, body)

    progress("Filling vessels and nodules into the lungs", 0.55)
    lungs = fill_lungs(sides, body, spacing)
    lungs[airways] = 0
    zs = np.flatnonzero(lungs.any(axis=(1, 2)))
    extent = (int(zs[0]), int(zs[-1]))

    progress("Finding vessels", 0.65)
    vessels = (hu > DENSE_HU) & (lungs > 0)

    progress("Looking for nodules", 0.72)
    # a wider closing for the search: brings in tumours stuck to the chest wall
    search = fill_lungs(sides, body, spacing, NODULE_WALL_MM)
    search[airways] = 0
    nodules, nodule_labels = find_nodules(hu, search, spacing, factors, extent, lungs > 0)
    vessels &= nodule_labels == 0

    progress("Measuring lung density (full resolution)", 0.82)
    laa, mean_hu, histogram = _native_lung_measures(volume, lungs, factors, extent)

    progress("Comparing with expert labels", 0.94)
    reference = compare_with_references(volume, lungs, nodule_labels, nodules, factors)

    right_ml = (lungs == RIGHT).sum() * voxel_ml
    left_ml = (lungs == LEFT).sum() * voxel_ml
    stats = dict(
        total_l=(right_ml + left_ml) / 1000, right_l=right_ml / 1000, left_l=left_ml / 1000,
        laa=laa, mean_hu=mean_hu, histogram=histogram, air_hu=air_hu,
        airway_ml=float(airways.sum() * voxel_ml), dice=reference.get("dice"),
        tumours=reference.get("tumours"), tumour_mask=reference.get("tumour_mask"),
        lung_height_mm=(extent[1] - extent[0] + 1) * spacing[0], extent=extent,
    )
    progress("Done", 1.0)
    return Study(volume, hu, spacing, factors, body, lungs, airways, vessels,
                 nodule_labels, nodules, stats, notes)
