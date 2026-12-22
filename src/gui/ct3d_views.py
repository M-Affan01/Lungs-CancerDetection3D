"""The two views of the 3D CT Studio.

Model3DView   interactive 3D model (VTK through pyvista): drag to rotate, scroll
              to zoom. A CT "depth plane" can be moved through the model, and
              everything in front of it can be cut away to look inside.
SliceView     the three standard planes side by side (axial, coronal,
              sagittal) with a linked crosshair, window presets and thick-slab
              MIP (maximum intensity projection), the way radiologists read a scan.

Both work in millimetres in the patient's frame (see src/ct3d/meshes.py), so a
point clicked in one view is the same point in the other.
"""

import os

os.environ.setdefault("QT_API", "pyqt6")   # pyvistaqt must use the app's Qt binding

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from src.ct3d.meshes import LAYERS

SCENE_BG = "#0b1220"
SCENE_BG_TOP = "#1c2840"
OVERLAY_TEXT = "#cbd5e1"

# Display windows: name -> (lowest, highest) HU shown from black to white
WINDOWS = {
    "lung": (-1350, 150),       # level -600, width 1500
    "soft": (-160, 240),        # level 40, width 400 (mediastinum)
    "bone": (-500, 1300),       # level 400, width 1800
}

# Camera presets: name -> (direction from the patient to the camera, up vector)
CAMERAS = {
    "front": ((0, -1, 0.12), (0, 0, 1)),
    "back": ((0, 1, 0.12), (0, 0, 1)),
    "right": ((-1, 0, 0.1), (0, 0, 1)),   # patient's right side
    "left": ((1, 0, 0.1), (0, 0, 1)),
    "top": ((0, 0, 1), (0, -1, 0)),       # from the head, front of the body up
}


def mm_of(study, voxel):
    """Original-volume voxel (z, y, x) -> scene point (X, Y, Z) in mm."""
    sz, sy, sx = study.volume.spacing
    z, y, x = voxel
    return np.array([x * sx, y * sy, -z * sz])


# ================================================================ 3D model
class Model3DView(QWidget):
    def __init__(self):
        super().__init__()
        from pyvistaqt import QtInteractor   # heavy import: only when the studio opens

        self.plotter = QtInteractor(self)
        self.plotter.set_background(SCENE_BG, top=SCENE_BG_TOP)
        self.plotter.enable_anti_aliasing("ssaa")
        self.plotter.add_axes(xlabel="L", ylabel="P", zlabel="H", line_width=3,
                              color=OVERLAY_TEXT, labels_off=False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plotter.interactor)

        self.study = None
        self.meshes = {}
        self.actors = {}
        self.nodule_actors = {}
        self.visible = {key: key != "bones" for key in LAYERS}
        self.plane_axis = None
        self.plane_index = 0
        self.cut = True
        self.highlight = None
        self.plane_mesh = None
        self.plane_actor = None

        self._plane_timer = QTimer(self)        # slider drags: redraw at most every 50 ms
        self._plane_timer.setSingleShot(True)
        self._plane_timer.setInterval(50)
        self._plane_timer.timeout.connect(self._apply_plane)

    # ------------------------------------------------------------ content
    def set_study(self, study, meshes):
        self.plotter.clear_actors()
        self.study, self.meshes = study, meshes
        self.actors, self.nodule_actors, self.highlight = {}, {}, None
        self.plane_actor = self.plane_mesh = None
        for key in LAYERS:
            if key == "nodules":
                continue
            self._add_layer(key, meshes.get(key))
        colour = LAYERS["nodules"][0]
        for index, mesh in meshes.get("nodule_parts", {}).items():
            if mesh is not None:
                self.nodule_actors[index] = self.plotter.add_mesh(
                    mesh, color=colour, smooth_shading=True, specular=0.4,
                    name=f"nodule{index}", pickable=False)
        self._update_visibility()
        self.set_camera("front", reset=True)
        if self.plane_axis:
            self._apply_plane()

    def _add_layer(self, key, mesh, clipped=None):
        if mesh is None:
            self.actors.pop(key, None)
            return
        colour, opacity, _ = LAYERS[key]
        self.actors[key] = self.plotter.add_mesh(
            clipped if clipped is not None else mesh, color=colour, opacity=opacity,
            smooth_shading=True, specular=0.35, specular_power=18, name=key,
            pickable=False, render=False)

    def set_layer_visible(self, key, visible):
        self.visible[key] = visible
        self._update_visibility()

    def _update_visibility(self):
        for key, actor in self.actors.items():
            actor.SetVisibility(self.visible.get(key, True))
        for actor in self.nodule_actors.values():
            actor.SetVisibility(self.visible.get("nodules", True))
        self.plotter.render()

    # ------------------------------------------------------------ camera
    def set_camera(self, name, reset=False):
        direction, up = CAMERAS[name]
        self.plotter.view_vector(direction, viewup=up)
        self.plotter.reset_camera()
        self.plotter.camera.zoom(1.25)
        self.plotter.render()

    def focus_nodule(self, nodule):
        if self.study is None:
            return
        for index, actor in self.nodule_actors.items():
            selected = index == nodule.index
            actor.prop.color = "#ffffff" if selected else LAYERS["nodules"][0]
            actor.prop.ambient = 0.5 if selected else 0.0
        z, y, x = nodule.center_mm
        self.plotter.camera.focal_point = (x, y, -z)
        self.plotter.render()

    def screenshot(self, path):
        self.plotter.screenshot(str(path), transparent_background=False, scale=2)

    # ------------------------------------------------------------ depth plane
    def set_plane(self, axis, index=None, cut=None):
        """axis: None, 'axial', 'coronal' or 'sagittal'; index in the working grid."""
        self.plane_axis = axis
        if index is not None:
            self.plane_index = index
        if cut is not None:
            self.cut = cut
        self._plane_timer.start()

    def plane_count(self, axis):
        if self.study is None or axis is None:
            return 1
        nz, ny, nx = self.study.hu.shape
        return {"axial": nz, "coronal": ny, "sagittal": nx}[axis]

    def _plane_grid(self):
        import pyvista as pv

        hu = self.study.hu
        sz, sy, sx = self.study.spacing
        nz, ny, nx = hu.shape
        i = int(np.clip(self.plane_index, 0, self.plane_count(self.plane_axis) - 1))
        if self.plane_axis == "axial":
            grid = pv.ImageData(dimensions=(nx, ny, 1), spacing=(sx, sy, 1), origin=(0, 0, -i * sz))
            values = hu[i]
            normal, origin = (0, 0, 1), (0, 0, -i * sz)
        elif self.plane_axis == "coronal":
            grid = pv.ImageData(dimensions=(nx, 1, nz), spacing=(sx, 1, sz),
                                origin=(0, i * sy, -(nz - 1) * sz))
            values = hu[::-1, i, :]
            normal, origin = (0, -1, 0), (0, i * sy, 0)
        else:
            grid = pv.ImageData(dimensions=(1, ny, nz), spacing=(1, sy, sz),
                                origin=(i * sx, 0, -(nz - 1) * sz))
            values = hu[::-1, :, i]
            normal, origin = (-1, 0, 0), (i * sx, 0, 0)
        grid.point_data["HU"] = np.ascontiguousarray(values).ravel().astype(np.float32)
        return grid, normal, origin

    def _apply_plane(self):
        if self.study is None:
            return
        if self.plane_actor is not None:
            self.plotter.remove_actor(self.plane_actor, render=False)
            self.plane_actor = None
        normal = origin = None
        if self.plane_axis:
            grid, normal, origin = self._plane_grid()
            low, high = WINDOWS["lung"]
            self.plane_actor = self.plotter.add_mesh(
                grid, scalars="HU", cmap="gray", clim=(low, high), show_scalar_bar=False,
                lighting=False, name="plane", pickable=False, render=False)
        # cut away what lies between the camera side and the plane
        for key in ("right_lung", "left_lung", "bones", "vessels", "airways"):
            mesh = self.meshes.get(key)
            if mesh is None:
                continue
            clipped = None
            if self.plane_axis and self.cut:
                clipped = mesh.clip(normal=normal, origin=origin, invert=True)
                if clipped.n_points == 0:
                    clipped = None
            self._add_layer(key, mesh, clipped)
        self._update_visibility()


# ================================================================ slices
class SliceView(QWidget):
    """Axial (big, left), coronal and sagittal (right) with a shared crosshair.

    Click a view to move the crosshair there; scroll on a view to step through
    its slices. position_changed(z, y, x) is emitted in original voxels."""

    position_changed = pyqtSignal(tuple)
    hover_text = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.figure = Figure(facecolor=SCENE_BG)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

        grid = self.figure.add_gridspec(2, 2, width_ratios=(1.35, 1), wspace=0.04, hspace=0.1,
                                        left=0.01, right=0.99, top=0.95, bottom=0.02)
        self.axes = {
            "axial": self.figure.add_subplot(grid[:, 0]),
            "coronal": self.figure.add_subplot(grid[0, 1]),
            "sagittal": self.figure.add_subplot(grid[1, 1]),
        }
        for ax in self.axes.values():
            ax.set_facecolor(SCENE_BG)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#1e293b")

        self.study = None
        self.position = (0, 0, 0)
        self.window = "lung"
        self.slab_mm = 0
        self.overlays = True
        self.images, self.lines, self.titles, self.extra = {}, {}, {}, []
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("motion_notify_event", self._on_move)

    # ------------------------------------------------------------ content
    def set_study(self, study):
        self.study = study
        hu = study.volume.hu
        nz, ny, nx = hu.shape
        sz, sy, sx = study.volume.spacing
        extents = {
            "axial": (0, nx * sx, ny * sy, 0),
            "coronal": (0, nx * sx, nz * sz, 0),
            "sagittal": (0, ny * sy, nz * sz, 0),
        }
        markers = {   # (left, right, top, bottom) orientation letters
            "axial": ("R", "L", "A", "P"),
            "coronal": ("R", "L", "H", "F"),
            "sagittal": ("A", "P", "H", "F"),
        }
        self.images, self.lines, self.titles = {}, {}, {}
        low, high = WINDOWS[self.window]
        for name, ax in self.axes.items():
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor(SCENE_BG)
            self.images[name] = ax.imshow(np.zeros((2, 2)), cmap="gray", vmin=low, vmax=high,
                                          extent=extents[name], interpolation="bilinear")
            ax.set_xlim(extents[name][0], extents[name][1])
            ax.set_ylim(extents[name][2], extents[name][3])
            style = dict(color="#38bdf8", lw=0.8, alpha=0.75)
            self.lines[name] = (ax.axhline(0, **style), ax.axvline(0, **style))
            self.titles[name] = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top",
                                        color=OVERLAY_TEXT, fontsize=8.5, family="Segoe UI",
                                        bbox=dict(facecolor=SCENE_BG, alpha=0.75, edgecolor="none",
                                                  boxstyle="round,pad=0.3"))
            left, right, top, bottom = markers[name]
            kw = dict(transform=ax.transAxes, color="#94a3b8", fontsize=9, fontweight="bold")
            ax.text(0.01, 0.5, left, va="center", ha="left", **kw)
            ax.text(0.99, 0.5, right, va="center", ha="right", **kw)
            ax.text(0.5, 0.99, top, va="top", ha="center", **kw)
            ax.text(0.5, 0.01, bottom, va="bottom", ha="center", **kw)
        z = int(np.mean(np.flatnonzero(study.lungs.any(axis=(1, 2))))) * study.factors[0] \
            if study.lungs.any() else nz // 2
        self.set_position((z, ny // 2, nx // 2))

    def set_window(self, name):
        self.window = name
        low, high = WINDOWS[name]
        for image in self.images.values():
            image.set_clim(low, high)
        self.canvas.draw_idle()

    def set_slab(self, mm):
        self.slab_mm = mm
        self._redraw()

    def set_overlays(self, on):
        self.overlays = on
        self._redraw()

    def set_position(self, voxel, emit=False):
        if self.study is None:
            return
        shape = self.study.volume.hu.shape
        self.position = tuple(int(np.clip(v, 0, n - 1)) for v, n in zip(voxel, shape))
        self._redraw()
        if emit:
            self.position_changed.emit(self.position)

    # ------------------------------------------------------------ drawing
    def _slab(self, axis, index):
        hu = self.study.volume.hu
        spacing = self.study.volume.spacing[axis]
        half = int(round(self.slab_mm / 2 / spacing)) if self.slab_mm else 0
        lo, hi = max(0, index - half), min(hu.shape[axis], index + half + 1)
        if axis == 0:
            block = hu[lo:hi]
        elif axis == 1:
            block = hu[:, lo:hi, :]
        else:
            block = hu[:, :, lo:hi]
        return block.max(axis=axis) if hi - lo > 1 else np.take(block, 0, axis=axis)

    def _redraw(self):
        if self.study is None or not self.images:
            return
        z, y, x = self.position
        sz, sy, sx = self.study.volume.spacing
        nz, ny, nx = self.study.volume.hu.shape
        self.images["axial"].set_data(self._slab(0, z))
        self.images["coronal"].set_data(self._slab(1, y))
        self.images["sagittal"].set_data(self._slab(2, x))
        cross = {"axial": (y * sy, x * sx), "coronal": (z * sz, x * sx), "sagittal": (z * sz, y * sy)}
        for name, (h, v) in cross.items():
            hline, vline = self.lines[name]
            hline.set_ydata([h, h])
            vline.set_xdata([v, v])
        mode = f"MIP {self.slab_mm} mm" if self.slab_mm else "thin"
        self.titles["axial"].set_text(f"AXIAL  ·  slice {z + 1} / {nz}  ·  {mode}")
        self.titles["coronal"].set_text(f"CORONAL  ·  {y + 1} / {ny}")
        self.titles["sagittal"].set_text(f"SAGITTAL  ·  {x + 1} / {nx}")
        self._draw_overlays()
        self.canvas.draw_idle()

    def _draw_overlays(self):
        for artist in self.extra:
            artist.remove()
        self.extra = []
        if not self.overlays:
            return
        study = self.study
        fz, fy, fx = study.factors
        z, y, x = self.position
        wz, wy, wx = (min(v // f, n - 1) for v, f, n in zip((z, y, x), study.factors, study.lungs.shape))
        wsz, wsy, wsx = study.spacing
        nz, ny, nx = study.lungs.shape
        work_extents = {
            "axial": (study.lungs[wz], (0, nx * wsx, ny * wsy, 0)),
            "coronal": (study.lungs[:, wy, :], (0, nx * wsx, nz * wsz, 0)),
            "sagittal": (study.lungs[:, :, wx], (0, ny * wsy, nz * wsz, 0)),
        }
        tumour = study.stats.get("tumour_mask")
        for name, (layer, extent) in work_extents.items():
            ax = self.axes[name]
            if layer.any():
                cs = ax.contour(layer > 0, levels=[0.5], colors=["#60a5fa"], linewidths=0.7,
                                extent=extent, origin="upper", alpha=0.8)
                self.extra.append(cs)
            if tumour is not None:
                t = {"axial": tumour[wz], "coronal": tumour[:, wy, :], "sagittal": tumour[:, :, wx]}[name]
                if t.any():
                    cs = ax.contour(t, levels=[0.5], colors=[LAYERS["tumour"][0]], linewidths=1.4,
                                    extent=extent, origin="upper")
                    self.extra.append(cs)
        # nodule candidates near the current planes
        sz, sy, sx = study.volume.spacing
        for n in study.nodules:
            cz, cy, cx = n.center_mm
            r = n.diameter_mm / 2 + 3
            here = {
                "axial": (abs(cz - z * sz) < r, cx, cy),
                "coronal": (abs(cy - y * sy) < r, cx, cz),
                "sagittal": (abs(cx - x * sx) < r, cy, cz),
            }
            for name, (near, u, v) in here.items():
                if not near:
                    continue
                ax = self.axes[name]
                ring = Circle((u, v), r, fill=False, ec="#f59e0b", lw=1.3)
                ax.add_patch(ring)
                label = ax.text(u + r * 0.75, v - r * 0.75, str(n.index), color="#fbbf24",
                                fontsize=8, fontweight="bold")
                self.extra += [ring, label]

    # ------------------------------------------------------------ mouse
    def _axis_name(self, event):
        for name, ax in self.axes.items():
            if event.inaxes is ax:
                return name
        return None

    def _voxel_at(self, name, event):
        sz, sy, sx = self.study.volume.spacing
        z, y, x = self.position
        u, v = event.xdata, event.ydata
        if name == "axial":
            return (z, v / sy, u / sx)
        if name == "coronal":
            return (v / sz, y, u / sx)
        return (v / sz, u / sy, x)

    def _on_click(self, event):
        name = self._axis_name(event)
        if self.study is None or name is None or event.xdata is None:
            return
        self.set_position(tuple(int(round(c)) for c in self._voxel_at(name, event)), emit=True)

    def _on_scroll(self, event):
        name = self._axis_name(event)
        if self.study is None or name is None:
            return
        step = 1 if event.button == "up" else -1
        z, y, x = self.position
        moved = {"axial": (z - step, y, x), "coronal": (z, y + step, x),
                 "sagittal": (z, y, x + step)}[name]
        self.set_position(moved, emit=True)

    def _on_move(self, event):
        name = self._axis_name(event)
        if self.study is None or name is None or event.xdata is None:
            self.hover_text.emit("")
            return
        z, y, x = (int(round(c)) for c in self._voxel_at(name, event))
        hu = self.study.volume.hu
        if 0 <= z < hu.shape[0] and 0 <= y < hu.shape[1] and 0 <= x < hu.shape[2]:
            self.hover_text.emit(f"{name.title()}  ·  voxel ({x}, {y}, {z})  ·  {int(hu[z, y, x])} HU")
