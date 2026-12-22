"""Shared pieces of the step-9 3D scene: cameras, the picture plane, layer styles,
orientation labels and the tumour marker. Used by the app panel and by the PDF
report, so both show the same model.

Scene axes: X = picture column (towards the patient's LEFT), Y = picture row
(towards the patient's BACK), Z = up (towards the HEAD). A CT picture shows the
patient's right on its left side, so the right lung has the smaller X.
"""

import numpy as np

from src.ct3d.from_image import IMAGE_LAYERS

# name -> (direction from the model to the camera, view-up)
CAMERAS = {
    "slice": ((0, 0, -1), (0, -1, 0)),       # from the feet, like every CT picture
    "front": ((0, -1, 0.05), (0, 0, 1)),     # facing the patient, head up
    "side": ((-1, 0, 0.05), (0, 0, 1)),      # from the patient's right side
    "angle": ((0.45, -1, 0.75), (0, 0, 1)),
    "tumour": None,                          # close-up from the tumour's own side
}

# which direction words make sense from each camera
_LABELS_FOR = {
    "slice": ("Right", "Left", "Front", "Back"),
    "front": ("Right", "Left", "Head", "Feet"),
    "side": ("Front", "Back", "Head", "Feet"),
    "angle": ("Right", "Left", "Front", "Head"),
    "tumour": ("Right", "Left", "Front", "Head"),
}

LABEL_COLOUR = "#e2e8f0"
TUMOUR_COLOUR = "#7c3aed"
SCENE_BG, SCENE_BG_TOP = "#0b1220", "#1c2840"


def tumour_tag(mm):
    """Text of the tumour marker in the 3D view."""
    return f"Tumour  {mm['tumour_mm']:.0f} mm  ·  {mm['category']}"


def location_rows(stats, mm):
    """(label, value, explanation) rows describing where the tumour is."""
    if "lobe" not in stats:
        return []
    return [
        ("Lung", stats["tumour_side"],
         "The patient's own side. A CT picture shows the patient's right on its left."),
        ("Lobe (estimate)", stats["lobe"],
         "From the front-back position at mid-lung height; the fissures are not visible "
         "in one picture."),
        ("Front / back", stats["front_back"].capitalize(), ""),
        ("Zone", stats["zone"].capitalize(),
         "Central tumours lie near the lung root (airways, big vessels); peripheral ones "
         "near the chest wall."),
        ("To the pleura", "touching" if stats["touches_pleura"] else f"{mm['pleura_mm']:.0f} mm",
         "Gap between the tumour's edge and the lung lining (pleura)."),
        ("To the lung root", f"{mm['hilum_mm']:.0f} mm",
         "Distance from the tumour's centre to the hilum, where the bronchus and vessels "
         "enter the lung."),
        ("Size category", f"{mm['category']} (by size only)",
         "TNM 8th edition, from the largest diameter alone. Real staging also needs "
         "invasion, lymph nodes and spread."),
    ]


def picture_grid(model):
    """The enhanced picture as a flat plane at Z = 0, only inside the body."""
    import pyvista as pv

    image = model["image"]
    ny, nx = image.shape
    grid = pv.ImageData(dimensions=(nx, ny, 1), spacing=(1, 1, 1), origin=(0, 0, 0))
    grid.point_data["K"] = np.ascontiguousarray(image).ravel().astype(np.float32)
    body = model.get("body")
    if body is not None and body.any():
        grid.point_data["body"] = np.ascontiguousarray(body).ravel().astype(np.float32)
        grid = grid.threshold(0.5, scalars="body")
    return grid


def layer_style(key):
    colour, opacity, _label = IMAGE_LAYERS[key]
    return dict(color=colour, opacity=opacity, smooth_shading=True,
                specular=0.25 if key in ("right_lung", "left_lung", "chest", "diaphragm") else 0.5,
                specular_power=24, ambient=0.12)


def model_bounds(model):
    meshes = [m for key, m in model["meshes"].items() if m is not None and key != "chest"]
    b = np.array([m.bounds for m in meshes])
    return np.array([b[:, 0].min(), b[:, 1].max(), b[:, 2].min(), b[:, 3].max(),
                     b[:, 4].min(), b[:, 5].max()])


def tumour_point(model):
    """Top of the tumour (where its marker points), or None."""
    mesh = model["meshes"].get("tumour")
    if mesh is None or mesh.n_points == 0:
        return None
    x0, x1, y0, y1, _z0, z1 = mesh.bounds
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2, z1])


def add_labels(plotter, model, camera, tumour_text=None, font=13):
    """Direction words around the model, and a marker on the tumour."""
    x0, x1, y0, y1, z0, z1 = model_bounds(model)
    pad = 0.08 * max(x1 - x0, y1 - y0)
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    spots = {"Right": (x0 - pad, ym, 0), "Left": (x1 + pad, ym, 0),
             "Front": (xm, y0 - pad, 0), "Back": (xm, y1 + pad, 0),
             "Head": (xm, ym, z1 + pad), "Feet": (xm, ym, z0 - pad)}
    words = _LABELS_FOR.get(camera, _LABELS_FOR["angle"])
    actors = [plotter.add_point_labels(
        np.array([spots[w] for w in words], float), [w.upper() for w in words],
        font_size=font, text_color=LABEL_COLOUR, shape=None, show_points=False,
        always_visible=True, bold=True, name="direction_labels", render=False)]
    point = tumour_point(model)
    if point is not None and tumour_text:
        actors.append(plotter.add_point_labels(
            point[None], [tumour_text], font_size=font - 1, text_color="white",
            shape="rounded_rect", shape_color=TUMOUR_COLOUR, shape_opacity=0.9,
            point_color=TUMOUR_COLOUR, point_size=10, render_points_as_spheres=True,
            always_visible=True, margin=4, name="tumour_label", render=False))
    return actors


# layers left out of the tumour close-up, so nothing hides the tumour
TUMOUR_VIEW_HIDES = ("bones", "chest", "diaphragm")


def tumour_direction(model):
    """Camera direction for the close-up: from the tumour's side of the chest."""
    point = tumour_point(model)
    x0, x1, y0, y1, _z0, _z1 = model_bounds(model)
    if point is None:
        return (0.45, -1, 0.75)
    across = 1.0 if point[0] > (x0 + x1) / 2 else -1.0       # left or right side
    forward = -1.0 if point[1] < (y0 + y1) / 2 else 1.0     # front or back half
    return (1.1 * across, forward, 0.45)


def set_camera(plotter, model, name):
    if name == "tumour":
        direction, up = tumour_direction(model), (0, 0, 1)
    else:
        direction, up = CAMERAS[name]
    plotter.view_vector(direction, viewup=up)
    plotter.reset_camera()
    point = tumour_point(model) if name == "tumour" else None
    if point is not None:
        plotter.set_focus(point)
        plotter.camera.zoom(1.9)
    else:
        plotter.camera.zoom(1.3 if name != "slice" else 1.15)


def visible_mesh(model, key, camera):
    """The layer's mesh as seen from this camera (the slice view hides what lies
    below the picture, because it looks up from the feet)."""
    mesh = model["meshes"].get(key)
    if mesh is None:
        return None
    if camera == "tumour" and key in TUMOUR_VIEW_HIDES and tumour_point(model) is not None:
        return None
    if camera == "slice":
        mesh = mesh.clip(normal=(0, 0, 1), origin=(0, 0, 0), invert=False)
    return mesh if mesh.n_points else None


def snapshot(model, camera, tumour_text=None, size=(1000, 760), hidden=("chest",), font=13):
    """Render the model off screen from one camera; returns an RGB array."""
    import pyvista as pv

    plotter = pv.Plotter(off_screen=True, window_size=size)
    plotter.set_background(SCENE_BG, top=SCENE_BG_TOP)
    plotter.enable_depth_peeling(8)
    plotter.enable_anti_aliasing("ssaa")
    plotter.add_mesh(picture_grid(model), scalars="K", cmap="gray", clim=(0, 255),
                     show_scalar_bar=False, lighting=False,
                     opacity=1.0 if camera == "slice" else 0.92)
    for key in IMAGE_LAYERS:
        mesh = visible_mesh(model, key, camera)
        if mesh is not None and key not in hidden:
            plotter.add_mesh(mesh, **layer_style(key))
    add_labels(plotter, model, camera, tumour_text, font=font)
    set_camera(plotter, model, camera)
    plotter.camera.zoom(0.86)                  # room for the direction labels
    image = plotter.screenshot(return_img=True)
    plotter.close()
    return image
