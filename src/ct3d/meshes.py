"""Triangle surfaces of the lungs, airways, vessels, nodules and bones.

Each mask is lightly blurred and turned into a surface with marching cubes, so
the model is smooth instead of blocky. Points are in millimetres in the
patient's own frame (DICOM "LPS"):
    X  towards the patient's left     (image columns)
    Y  towards the patient's back     (image rows)
    Z  towards the patient's head     (slices, head = 0, so Z = -slice depth)
Looking from the front (camera at -Y, Z up) the patient's right lung is on the
left of the screen, as on every chest image.
"""

import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes

from src.ct3d.analysis import LEFT, RIGHT

BONE_HU = 400

# name -> (colour, opacity, label shown in the app)
LAYERS = {
    "right_lung": ("#7fb2e5", 0.22, "Right lung"),
    "left_lung": ("#9cc6ee", 0.22, "Left lung"),
    "airways": ("#5eead4", 0.9, "Airways"),
    "vessels": ("#e0606e", 0.85, "Vessels"),
    "nodules": ("#f59e0b", 1.0, "Nodule candidates"),
    "tumour": ("#a855f7", 1.0, "Expert-marked tumour"),
    "bones": ("#e8e2d0", 0.35, "Ribs & spine"),
}


def surface(mask, spacing, step=1, sigma=1.0, offset=(0, 0, 0)):
    """Smooth surface of a boolean mask -> (points (n, 3) in X, Y, Z mm, faces (m, 3))."""
    if mask.sum() < 8:
        return None
    box = ndimage.find_objects(mask.astype(np.uint8))[0]
    pad = 3
    box = tuple(slice(max(0, s.start - pad), min(n, s.stop + pad)) for s, n in zip(box, mask.shape))
    field = ndimage.gaussian_filter(mask[box].astype(np.float32), sigma) if sigma else \
        mask[box].astype(np.float32)
    field = np.pad(field, 1)                          # closed surfaces at the edges
    try:
        verts, faces, _, _ = marching_cubes(field, 0.5, spacing=spacing, step_size=step)
    except (RuntimeError, ValueError):
        return None
    start = [(s.start - 1 + o) * sp for s, o, sp in zip(box, offset, spacing)]
    z = verts[:, 0] + start[0]
    y = verts[:, 1] + start[1]
    x = verts[:, 2] + start[2]
    points = np.column_stack([x, y, -z]).astype(np.float32)
    return points, faces[:, ::-1].astype(np.int64)    # Z flipped: keep normals outward


def to_polydata(result, target_faces=None):
    import pyvista as pv
    if result is None:
        return None
    points, faces = result
    cells = np.column_stack([np.full(len(faces), 3, np.int64), faces]).ravel()
    mesh = pv.PolyData(points, cells)
    if target_faces and mesh.n_cells > target_faces:
        mesh = mesh.decimate_pro(1 - target_faces / mesh.n_cells, preserve_topology=True)
    return mesh.compute_normals(auto_orient_normals=False, split_vertices=False)


def build_meshes(study, progress=lambda text, fraction: None):
    """All surfaces of a Study, as pyvista meshes (None when a part is empty)."""
    sp = study.spacing
    meshes = {}

    progress("3D model: lungs", 0.1)
    for key, side in (("right_lung", RIGHT), ("left_lung", LEFT)):
        meshes[key] = to_polydata(surface(study.lungs == side, sp, step=2, sigma=1.5), 60000)

    progress("3D model: airways", 0.3)
    meshes["airways"] = to_polydata(surface(study.airways, sp, sigma=0.8), 40000)

    progress("3D model: vessels", 0.45)
    vessels = ndimage.binary_opening(study.vessels)   # drop single-voxel noise
    meshes["vessels"] = to_polydata(surface(vessels, sp, sigma=0.6), 150000)

    progress("3D model: nodules", 0.7)
    meshes["nodules"] = to_polydata(surface(study.nodule_labels > 0, sp, sigma=0.7))
    meshes["nodule_parts"] = {n.index: to_polydata(surface(study.nodule_labels == n.index, sp,
                                                           sigma=0.7))
                              for n in study.nodules}

    progress("3D model: expert tumour", 0.8)
    tumour = study.stats.get("tumour_mask")
    meshes["tumour"] = to_polydata(surface(tumour, sp, sigma=0.8)) if tumour is not None else None

    progress("3D model: ribs and spine", 0.9)
    # cortical bone; contrast-filled heart and vessels stay below about 400 HU
    bones = (study.hu[::2, ::2, ::2] > BONE_HU) & study.body[::2, ::2, ::2]
    labels, count = ndimage.label(bones)
    if count:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        bones = sizes[labels] >= 20                   # drop specks
    meshes["bones"] = to_polydata(surface(bones, tuple(s * 2 for s in sp), sigma=0.8), 120000)
    progress("3D model ready", 1.0)
    return meshes


def save_model(meshes, path, visible=None):
    """Write the visible surfaces as one file (.stl / .obj / .ply / .vtp)."""
    import pyvista as pv
    parts = [m for key, m in meshes.items()
             if key in LAYERS and m is not None and (visible is None or key in visible)]
    if not parts:
        raise ValueError("Nothing to save: every layer is hidden or empty.")
    merged = pv.merge(parts) if len(parts) > 1 else parts[0]
    merged.save(str(path))
