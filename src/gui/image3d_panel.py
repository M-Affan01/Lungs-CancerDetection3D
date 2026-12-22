"""Step 9 page: the picture of step 1, after steps 2-8, as an estimated 3D model.

    +--------------------------------------------------------+-----------------+
    | [3D | Tumour | Slice | Front | Side]          [x] Pic  | SVM result      |
    | +----------------------------------------------------+ | Tumour location |
    | |   your picture at its place, the lungs, the tumour  | | Estimated sizes |
    | |   (marked), vessels, heart, airways and bones;      | | Layers          |
    | |   RIGHT / LEFT / FRONT / BACK / HEAD / FEET labels  | | How it is built |
    | +----------------------------------------------------+ |                 |
    +--------------------------------------------------------+-----------------+

The model is rebuilt whenever the earlier steps change (new picture or new
settings). How it is built: src/ct3d/from_image.py; the scene: src/ct3d/scene3d.py.
"""

import os

os.environ.setdefault("QT_API", "pyqt6")

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget,
)

from src.ct3d.from_image import IMAGE_LAYERS, TYPICAL_CHEST_CM, in_mm
from src.ct3d import scene3d
from src.ct3d.scene3d import location_rows, tumour_tag
from src.gui import styles
from src.gui.ct3d_panel import make_card, plain_label
from src.gui.ct3d_views import OVERLAY_TEXT
from src.gui.widgets import EmptyState, ResultCard, SegmentedControl, StatCard, glyph_icon

SIDE_WIDTH = 352


class Image3DPanel(QWidget):
    status = pyqtSignal(str)
    notify = pyqtSignal(str, str)
    go_to_step = pyqtSignal(int)
    open_scan_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        from pyvistaqt import QtInteractor

        self.model = None
        self.results = None
        self.source = None              # the step-7 lung mask the model was built from
        self.actors = {}
        self.picture_actor = None
        self.camera_name = "angle"
        self.visible = {key: True for key in IMAGE_LAYERS}

        self.plotter = QtInteractor(self)
        self.plotter.set_background(scene3d.SCENE_BG, top=scene3d.SCENE_BG_TOP)
        self.plotter.enable_anti_aliasing("ssaa")
        self.plotter.enable_depth_peeling(8)     # see-through lungs drawn in the right order
        self.plotter.add_axes(xlabel="L", ylabel="P", zlabel="H", line_width=3,
                              color=OVERLAY_TEXT)
        self._build_ui()

    # ------------------------------------------------------------ build
    def _build_ui(self):
        card = QFrame()
        card.setObjectName("card")
        view = QVBoxLayout(card)
        view.setContentsMargins(14, 12, 14, 14)
        view.setSpacing(8)

        tools = QHBoxLayout()
        tools.setSpacing(8)
        self.camera_switch = SegmentedControl([("angle", "3D"), ("tumour", "Tumour"),
                                               ("slice", "Slice"), ("front", "Front"),
                                               ("side", "Side")])
        self.camera_switch.set_value("angle")
        self.camera_switch.setToolTip(
            "Tumour: close-up from the tumour's side, without the ribs.  Slice: seen from "
            "the feet, exactly like your picture.  Front / Side: the estimated head-feet depth")
        self.camera_switch.value_changed.connect(self.set_camera)
        self.picture_box = QCheckBox("Picture")
        self.picture_box.setChecked(True)
        self.picture_box.setToolTip("Your CT picture (step 4, enhanced) at its place in the model")
        self.picture_box.toggled.connect(self._on_picture)
        tools.addWidget(self.camera_switch)
        tools.addStretch()
        tools.addWidget(self.picture_box)

        self.empty = EmptyState()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.plotter.interactor)

        self.hint = QLabel("Drag to rotate  ·  scroll to zoom  ·  Shift + drag to move  ·  "
                           "head-feet depth is estimated from one slice")
        self.hint.setObjectName("outputHint")
        view.addLayout(tools)
        view.addWidget(self.stack, 1)
        view.addWidget(self.hint)
        self.tool_widgets = [self.camera_switch, self.picture_box]

        # ---- side cards
        self.result_card = ResultCard()

        self.location_card, location = make_card("lungs", "Tumour location")
        self.location_grid = QGridLayout()
        self.location_grid.setHorizontalSpacing(10)
        self.location_grid.setVerticalSpacing(6)
        self.location_grid.setColumnStretch(1, 1)
        location.addLayout(self.location_grid)
        focus = QPushButton("  Show the tumour in 3D")
        focus.setObjectName("secondary")
        focus.setIcon(glyph_icon("cube", styles.TEXT))
        focus.setCursor(Qt.CursorShape.PointingHandCursor)
        focus.clicked.connect(lambda: self.camera_switch.set_value("tumour")
                              or self.set_camera("tumour"))
        location.addWidget(focus)

        self.measure_card, measure = make_card("chart", "Estimated 3D sizes")
        measure.addWidget(plain_label(
            "A picture file has no mm scale, so sizes are scaled from the chest width "
            "(typical adult: 32 cm). Enter the patient's real chest width if you know it. "
            "Depth is estimated from one slice: confirm on the full CT.", "placeholderText"))
        width_row = QHBoxLayout()
        width_label = QLabel("CHEST WIDTH")
        width_label.setObjectName("paramLabel")
        self.chest_box = QDoubleSpinBox()
        self.chest_box.setRange(15.0, 50.0)
        self.chest_box.setSingleStep(0.5)
        self.chest_box.setDecimals(1)
        self.chest_box.setSuffix(" cm")
        self.chest_box.setValue(TYPICAL_CHEST_CM)
        self.chest_box.setToolTip("Left-to-right width of the patient's chest at this slice")
        self.chest_box.valueChanged.connect(self._on_chest_width)
        width_row.addWidget(width_label)
        width_row.addStretch()
        width_row.addWidget(self.chest_box)
        measure.addLayout(width_row)
        self.measure_grid = QGridLayout()
        self.measure_grid.setSpacing(8)
        measure.addLayout(self.measure_grid)

        self.layer_card, layers = make_card("layers", "Layers")
        grid = QGridLayout()
        grid.setSpacing(6)
        self.layer_boxes = {}
        for i, (key, (colour, _o, label)) in enumerate(IMAGE_LAYERS.items()):
            box = QCheckBox(label.replace("&", "&&"))
            box.setChecked(True)
            box.setStyleSheet(f"QCheckBox::indicator:checked {{ background: {colour}; "
                              f"border-color: {colour}; }}")
            box.toggled.connect(lambda on, k=key: self._set_visible(k, on))
            self.layer_boxes[key] = box
            grid.addWidget(box, i // 2, i % 2)
        layers.addLayout(grid)

        self.method_card, method = make_card("info", "How this 3D is built")
        method.addWidget(plain_label(
            "Your picture is one <b>axial slice</b>: it shows left-right and front-back, "
            "but not head-feet. The model puts your slice in the middle of the chest and "
            "grows the rest from normal anatomy:<br><br>"
            "<b>From your picture</b><br>"
            "• <b>Lungs</b> (step 7): your outlines, narrowing to a rounded top (apex) and "
            "ending on the diaphragm; height ≈ 1.45 × front-back size<br>"
            "• <b>Tumour</b> (step 8, SVM abnormal): at its true place, a slightly bumpy "
            "mass about as tall as it is wide<br>"
            "• <b>Dense spots</b> (step 8, normal): vessels cut across, joined to the "
            "arteries<br>"
            "• <b>Picture</b> (step 4): at its true height<br><br>"
            "<b>Illustrative</b> (fitted to your chest outline, not measured)<br>"
            "• heart, aorta and diaphragm; arteries (blue) and veins (red) branching from "
            "each lung root; airways; ribs with their cartilage, collarbones, spine and "
            "sternum<br><br>"
            "<b>Directions</b> follow the patient: RIGHT is the patient's right (the left "
            "side of a CT picture), FRONT is the chest, HEAD is up.<br><br>"
            "Change a setting in steps 3–7 and this model is rebuilt."))

        side = QWidget()
        side.setObjectName("sidePanel")
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 6, 0)
        side_layout.setSpacing(12)
        for widget in (self.result_card, self.location_card, self.measure_card,
                       self.layer_card, self.method_card):
            side_layout.addWidget(widget)
        side_layout.addStretch()
        scroll = QScrollArea()
        scroll.setObjectName("sideScroll")
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(SIDE_WIDTH)

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(14)
        row.addWidget(card, 1)
        row.addWidget(scroll)

    # ------------------------------------------------------------ content
    def show_missing(self, callback):
        """No picture yet: point back to step 1."""
        self.source = None
        self.empty.set_content(
            "upload", "Load a picture in Step 1",
            "Steps 2–8 run on it, then its 3D model appears here.",
            "Go to Step 1", callback, "left")
        self.stack.setCurrentWidget(self.empty)
        for widget in self.tool_widgets + [self.result_card, self.measure_card, self.layer_card]:
            widget.setEnabled(False)
        for widget in (self.result_card, self.measure_card, self.location_card):
            widget.hide()

    def show_results(self, results):
        """Build (or reuse) the model of these results."""
        self.results = results
        if self.source is results.get("BW1") and self.model is not None:
            self._share()
            self.stack.setCurrentWidget(self.plotter.interactor)
            return
        from src.ct3d.from_image import reconstruct

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.model = reconstruct(results, lambda text, f: self.status.emit(f"3D model: {text}…"))
        finally:
            QApplication.restoreOverrideCursor()
        self.source = results.get("BW1")
        self._share()
        self._build_scene()
        self.stack.setCurrentWidget(self.plotter.interactor)
        for widget in self.tool_widgets + [self.result_card, self.measure_card, self.layer_card]:
            widget.setEnabled(True)
        self.result_card.set_result(results.get("verdict"), results.get("features"),
                                    len(results.get("regions", [])))
        self.result_card.show()
        self._show_numbers()
        self.status.emit("3D model ready: drag to rotate, scroll to zoom")

    def _share(self):
        """Leave the model and the chest width with the results, for the PDF report."""
        if self.results is not None:
            self.results["model3d"] = self.model
            self.results["chest_cm"] = self.chest_box.value()

    def _mm(self):
        return in_mm(self.model["stats"], self.chest_box.value())

    def _build_scene(self):
        self.plotter.clear_actors()
        self.actors = {}
        self.picture_actor = self.plotter.add_mesh(
            scene3d.picture_grid(self.model), scalars="K", cmap="gray", clim=(0, 255),
            show_scalar_bar=False, lighting=False, opacity=0.92, name="picture",
            pickable=False, render=False)
        self.picture_actor.SetVisibility(self.picture_box.isChecked())
        self._add_layers()
        self.set_camera(self.camera_switch.value() or "angle")

    def _add_layers(self):
        for key in IMAGE_LAYERS:
            if key in self.actors:
                self.plotter.remove_actor(self.actors.pop(key), render=False)
            mesh = scene3d.visible_mesh(self.model, key, self.camera_name)
            if mesh is None:
                continue
            self.actors[key] = self.plotter.add_mesh(
                mesh, name=key, pickable=False, render=False, **scene3d.layer_style(key))
            self.actors[key].SetVisibility(self.visible[key])
        # from the feet the picture hides what is above it, like a real slice
        self.picture_actor.GetProperty().SetOpacity(1.0 if self.camera_name == "slice" else 0.92)
        self._add_labels()

    def _add_labels(self):
        mm = self._mm()
        scene3d.add_labels(self.plotter, self.model, self.camera_name,
                           tumour_tag(mm) if "tumour_mm" in mm else None)
        self.plotter.render()

    def _clear(self, grid):
        while grid.count():
            widget = grid.takeAt(0).widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _show_numbers(self):
        stats, mm = self.model["stats"], self._mm()
        # where is the tumour?
        self._clear(self.location_grid)
        rows = location_rows(stats, mm)
        for i, (label, value, hint) in enumerate(rows):
            name = QLabel(label)
            name.setObjectName("placeholderText")
            text = QLabel(f"<b>{value}</b>")
            text.setWordWrap(True)
            for widget in (name, text):
                widget.setToolTip(hint)
            self.location_grid.addWidget(name, i, 0, Qt.AlignmentFlag.AlignTop)
            self.location_grid.addWidget(text, i, 1)
        self.location_card.setVisible(bool(rows))

        # how big?
        self._clear(self.measure_grid)
        items = []
        if "tumour_mm" in mm:
            items += [
                ("Tumour width", f"{mm['tumour_mm']:.0f} mm",
                 "Diameter of a circle with the tumour's area in your picture."),
                ("Tumour height", f"{mm['tumour_height_mm']:.0f} mm",
                 "Estimated head-to-feet size: a round mass is about as tall as it is wide."),
                ("Tumour volume", f"{mm['tumour_ml']:.1f} ml",
                 "Estimated volume of a ball with this width (1 ml = 1 cm³)."),
                ("Share of lungs", f"{stats['tumour_share']:.1f} %",
                 "Estimated tumour volume / estimated volume of both lungs."),
            ]
        items += [
            ("Lung height", f"{mm['lung_height_mm'] / 10:.1f} cm",
             "Estimated apex-to-diaphragm height (1.45 × the lungs' front-back size)."),
            ("Lungs volume", f"{mm['lung_volume_l']:.1f} L",
             "Estimated volume of both lungs (a healthy adult holds about 4–6 L)."),
            ("Right : left", self._ratio(stats),
             "How the lung volume splits; the right lung is normally a little bigger "
             "(about 55 : 45)."),
            ("Scale", f"{mm['scale']:.2f} mm/px",
             "One pixel of your picture, at the chest width set above."),
        ]
        for i, (label, value, hint) in enumerate(items):
            self.measure_grid.addWidget(StatCard(label, value, hint), i // 2, i % 2)
        self.measure_card.show()

    @staticmethod
    def _ratio(stats):
        right, left = stats.get("right_lung_volume", 0), stats.get("left_lung_volume", 0)
        total = right + left
        return f"{100 * right / total:.0f} : {100 * left / total:.0f}" if total else "–"

    # ------------------------------------------------------------ controls
    def set_camera(self, name):
        if self.model is None or not name:
            return
        self.camera_name = name
        self._add_layers()
        scene3d.set_camera(self.plotter, self.model, name)
        self.plotter.render()

    def _on_chest_width(self, _value):
        if self.model is None:
            return
        self._share()
        self._show_numbers()
        self._add_labels()

    def _set_visible(self, key, on):
        self.visible[key] = on
        if key in self.actors:
            self.actors[key].SetVisibility(on)
            self.plotter.render()

    def _on_picture(self, on):
        if self.picture_actor is not None:
            self.picture_actor.SetVisibility(on)
            self.plotter.render()

    def screenshot(self, path):
        self.plotter.screenshot(str(path), scale=2)

    def shutdown(self):
        self.plotter.close()
