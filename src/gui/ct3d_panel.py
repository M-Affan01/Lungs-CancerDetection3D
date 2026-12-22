"""Step 9, 3D Lung Modeling: a whole chest CT scan (a stack of slices) in 3D.

The panel fills the main window's content area when step 9 is open:

    +--------------------------------------------------------+-----------------+
    | [Example scans ▾] [Open Scan ▾]   [Save 3D Model] [Shot] | Findings        |
    |                                                        | Measurements    |
    | +----------------------------------------------------+ | Emphysema/zone  |
    | | [3D Model | Slices]   camera / depth / window ...  | | Nodule list     |
    | |                                                    | | Layers          |
    | |        3D model  or  axial | coronal / sagittal    | | Quality checks  |
    | +----------------------------------------------------+ | How to read     |
    +--------------------------------------------------------+-----------------+

The scan is analysed in a background thread (src/ct3d/analysis.py), then the
3D surfaces are built (src/ct3d/meshes.py). Clicking a nodule in the list moves
the slice crosshair onto it and points the 3D camera at it.
"""

from pathlib import Path

from PyQt6.QtCore import QObject, QSettings, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QKeySequence, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QHeaderView, QLabel, QMenu, QMessageBox, QProgressBar, QPushButton,
    QScrollArea, QSlider, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from src import config
from src.ct3d.analysis import EMPHYSEMA_HU, LEFT, RIGHT
from src.ct3d.meshes import LAYERS
from src.gui import styles
from src.gui.widgets import EmptyState, SegmentedControl, StatCard, card_title, glyph_icon

DATASETS_DIR = config.ROOT_DIR / "datasets"
SETTINGS = ("LungScan", "DIP-Assignment1")
SIDE_WIDTH = 352


def example_scans():
    """Scans that ship with the project: datasets/<set>/IMG_*.nii(.gz)."""
    if not DATASETS_DIR.exists():
        return []
    return sorted(p for p in DATASETS_DIR.glob("*/IMG_*.nii*"))


# ================================================================ worker
class AnalysisWorker(QObject):
    progress = pyqtSignal(str, float)
    finished = pyqtSignal(object, object)
    failed = pyqtSignal(str)

    def __init__(self, path):
        super().__init__()
        self.path = path

    def run(self):
        try:
            from src.ct3d.analysis import analyse
            from src.ct3d.meshes import build_meshes
            from src.ct3d.volume_io import load_volume

            self.progress.emit("Reading the scan", 0.01)
            volume = load_volume(self.path)
            study = analyse(volume, lambda text, f: self.progress.emit(text, 0.03 + 0.72 * f))
            meshes = build_meshes(study, lambda text, f: self.progress.emit(text, 0.75 + 0.25 * f))
            self.finished.emit(study, meshes)
        except MemoryError:
            self.failed.emit("Not enough memory for this scan.")
        except Exception as error:        # shown to the user, the studio stays open
            self.failed.emit(str(error) or error.__class__.__name__)


# ================================================================ small widgets
class LoadingPanel(QFrame):
    """Card with a progress bar shown over the view while a scan is analysed."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("loadingPanel")
        self.title = QLabel("Analysing the scan")
        self.title.setObjectName("cardTitle")
        self.step = QLabel()
        self.step.setObjectName("placeholderText")
        self.bar = QProgressBar()
        self.bar.setObjectName("loadBar")
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 20)
        layout.setSpacing(8)
        layout.addWidget(self.title)
        layout.addWidget(self.step)
        layout.addWidget(self.bar)
        self.setFixedWidth(380)
        self.hide()

    def show_progress(self, text, fraction):
        self.step.setText(f"{text}…  {fraction * 100:.0f}%")
        self.bar.setValue(int(fraction * 1000))
        self.raise_()
        self.show()
        self.reposition()

    def reposition(self):
        parent = self.parentWidget()
        self.adjustSize()
        self.move((parent.width() - self.width()) // 2, (parent.height() - self.height()) // 2)


class ZoneBars(QWidget):
    """Horizontal bars: share of the lung darker than -950 HU, per zone/side.
    One hue, value written next to each bar (never colour alone)."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self.setMinimumHeight(10)

    def set_rows(self, rows):
        self.rows = rows                  # [(label, percent)]
        self.setFixedHeight(24 * len(rows) + 4)
        self.update()

    def paintEvent(self, event):
        if not self.rows:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        label_w, value_w = 78, 52
        bar_w = max(10, self.width() - label_w - value_w - 8)
        top = max(10.0, max(p for _, p in self.rows))
        for i, (label, percent) in enumerate(self.rows):
            y = 4 + i * 24
            painter.setPen(QColor(styles.MUTED))
            painter.drawText(0, y, label_w, 18, Qt.AlignmentFlag.AlignVCenter, label)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#eef2f7"))
            painter.drawRoundedRect(label_w, y + 4, bar_w, 10, 4, 4)
            painter.setBrush(QColor("#2a6fdb"))
            painter.drawRoundedRect(label_w, y + 4, max(4, int(bar_w * percent / top)), 10, 4, 4)
            painter.setPen(QColor(styles.TEXT))
            painter.drawText(label_w + bar_w + 8, y, value_w, 18,
                             Qt.AlignmentFlag.AlignVCenter, f"{percent:.1f} %")
        painter.end()


def make_card(icon, title):
    card = QFrame()
    card.setObjectName("card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(16, 14, 16, 16)
    layout.setSpacing(10)
    layout.addLayout(card_title(icon, title))
    return card, layout


def plain_label(text="", object_name="explanation"):
    label = QLabel(text)
    label.setObjectName(object_name)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.RichText)
    return label


# ================================================================ panel
class CT3DPanel(QWidget):
    """Everything of step 9. Talks to the main window through signals:
    status(text) for the status bar, notify(text, kind) for pop-up messages and
    scan_changed(title, summary) for the page header."""

    status = pyqtSignal(str)
    notify = pyqtSignal(str, str)
    scan_changed = pyqtSignal(str, str)
    ready = pyqtSignal()
    back_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.study = None
        self.meshes = None
        self.thread = None
        self.worker = None
        self.model_view = None            # created on first use (VTK start-up is slow)

        self._build_ui()
        self.loading = LoadingPanel(self.view_stack)
        self._show_empty()

    # ------------------------------------------------------------ build
    def _build_ui(self):
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(12)
        left.addWidget(self._build_header())
        left.addWidget(self._build_view_card(), 1)

        side = QWidget()
        side.setObjectName("sidePanel")
        self.side_layout = QVBoxLayout(side)
        self.side_layout.setContentsMargins(0, 0, 6, 0)
        self.side_layout.setSpacing(12)
        self._build_side_cards()
        self.side_layout.addStretch()
        scroll = QScrollArea()
        scroll.setObjectName("sideScroll")
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(SIDE_WIDTH)
        self.side_scroll = scroll

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(14)
        row.addLayout(left, 1)
        row.addWidget(scroll)

    def _build_header(self):
        self.example_box = QComboBox()
        self.example_box.setObjectName("exampleBox")
        self.example_box.setToolTip("Real CT scans downloaded from Kaggle (in the datasets folder)")
        self.example_box.addItem("Example scans…", None)
        for path in example_scans():
            self.example_box.addItem(f"{path.parent.name} / {path.name.split('.')[0]}", str(path))
        self.example_box.activated.connect(self._on_example)

        self.open_button = QPushButton("  Open Scan")
        self.open_button.setIcon(glyph_icon("open", "white"))
        menu = QMenu(self)
        menu.addAction("NIfTI file (.nii, .nii.gz)…", QKeySequence.StandardKey.Open, self.open_file)
        menu.addAction("DICOM folder (one .dcm per slice)…", self.open_folder)
        self.open_button.setMenu(menu)

        self.model_button = QPushButton("  Save Model")
        self.model_button.setObjectName("secondary")
        self.model_button.setIcon(glyph_icon("save", styles.TEXT))
        self.model_button.setToolTip("Save the visible 3D surfaces as STL / OBJ / PLY (3D printing, "
                                     "surgical planning, other 3D viewers)")
        self.model_button.clicked.connect(self.save_model)

        self.shot_button = QPushButton("  Image")
        self.shot_button.setObjectName("secondary")
        self.shot_button.setIcon(glyph_icon("camera", styles.TEXT))
        self.shot_button.setToolTip("Screenshot: save the current view as a PNG picture")
        self.shot_button.clicked.connect(self.save_screenshot)

        header_widget = QWidget()
        header = QHBoxLayout(header_widget)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)
        self.back_button = QPushButton("  Picture 3D")
        self.back_button.setObjectName("secondary")
        self.back_button.setIcon(glyph_icon("left", styles.TEXT, 12))
        self.back_button.setToolTip("Back to the 3D model of your picture from step 1")
        self.back_button.clicked.connect(self.back_requested.emit)
        for widget in (self.back_button, self.example_box, self.open_button):
            widget.setCursor(Qt.CursorShape.PointingHandCursor)
            header.addWidget(widget)
        header.addStretch()
        for widget in (self.model_button, self.shot_button):
            widget.setCursor(Qt.CursorShape.PointingHandCursor)
            header.addWidget(widget)
        return header_widget

    def _build_view_card(self):
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(10)
        self.mode_switch = SegmentedControl([("model", "3D Model"), ("slices", "Slices")])
        self.mode_switch.set_value("model")
        self.mode_switch.value_changed.connect(self._on_mode)
        top.addWidget(self.mode_switch)
        top.addSpacing(6)

        # 3D controls
        self.model_tools = QWidget()
        tools = QHBoxLayout(self.model_tools)
        tools.setContentsMargins(0, 0, 0, 0)
        tools.setSpacing(8)
        self.camera_switch = SegmentedControl([("front", "Front"), ("back", "Back"),
                                               ("right", "Right"), ("left", "Left"),
                                               ("top", "Top")])
        self.camera_switch.set_value("front")
        self.camera_switch.setToolTip("Look from this side of the patient")
        self.camera_switch.value_changed.connect(lambda v: self.model_view and self.model_view.set_camera(v))
        tools.addWidget(self.camera_switch)
        tools.addStretch()

        # depth plane row (3D only)
        self.depth_row = QWidget()
        depth = QHBoxLayout(self.depth_row)
        depth.setContentsMargins(0, 0, 0, 0)
        depth.setSpacing(8)
        depth_label = QLabel("DEPTH PLANE")
        depth_label.setObjectName("paramLabel")
        self.plane_switch = SegmentedControl([(None, "Off"), ("axial", "Axial"),
                                              ("coronal", "Coronal"), ("sagittal", "Sagittal")])
        self.plane_switch.set_value(None)
        self.plane_switch.setToolTip("Show one CT slice inside the 3D model and move it in depth")
        self.plane_switch.value_changed.connect(self._on_plane_axis)
        self.depth_slider = QSlider(Qt.Orientation.Horizontal)
        self.depth_slider.setObjectName("depthSlider")
        self.depth_slider.setEnabled(False)
        self.depth_slider.valueChanged.connect(self._on_depth)
        self.depth_value = QLabel("")
        self.depth_value.setObjectName("depthValue")
        self.depth_value.setMinimumWidth(70)
        self.cut_box = QCheckBox("Cut away front")
        self.cut_box.setChecked(True)
        self.cut_box.setToolTip("Remove everything between you and the plane, to see inside")
        self.cut_box.toggled.connect(lambda on: self.model_view and self.model_view.set_plane(
            self.plane_switch.value(), cut=on))
        depth.addWidget(depth_label)
        depth.addWidget(self.plane_switch)
        depth.addWidget(self.depth_slider, 1)
        depth.addWidget(self.depth_value)
        depth.addWidget(self.cut_box)

        # slice controls
        self.slice_tools = QWidget()
        stools = QHBoxLayout(self.slice_tools)
        stools.setContentsMargins(0, 0, 0, 0)
        stools.setSpacing(8)
        self.window_switch = SegmentedControl([("lung", "Lung"), ("soft", "Soft tissue"),
                                               ("bone", "Bone")])
        self.window_switch.set_value("lung")
        self.window_switch.setToolTip("Display window: which HU range goes from black to white")
        self.window_switch.value_changed.connect(lambda v: self.slice_view.set_window(v))
        self.slab_switch = SegmentedControl([(0, "Thin"), (10, "MIP 10 mm"), (20, "MIP 20 mm")])
        self.slab_switch.set_value(0)
        self.slab_switch.setToolTip("MIP: brightest voxel of a thick slab. Vessels become long "
                                    "lines, nodules stay round dots: easier to tell apart")
        self.slab_switch.value_changed.connect(lambda v: self.slice_view.set_slab(v))
        self.overlay_box = QCheckBox("Outlines")
        self.overlay_box.setChecked(True)
        self.overlay_box.setToolTip("Lung outline (blue), nodule candidates (orange rings), "
                                    "expert-marked tumour (violet)")
        self.overlay_box.toggled.connect(lambda on: self.slice_view.set_overlays(on))
        stools.addWidget(self.window_switch)
        stools.addWidget(self.slab_switch)
        stools.addWidget(self.overlay_box)
        stools.addStretch()

        self.tool_stack = QStackedWidget()
        self.tool_stack.addWidget(self.model_tools)
        self.tool_stack.addWidget(self.slice_tools)
        self.tool_stack.setFixedHeight(36)
        top.addWidget(self.tool_stack, 1)

        from src.gui.ct3d_views import SliceView
        self.slice_view = SliceView()
        self.slice_view.position_changed.connect(self._on_slice_position)
        self.slice_view.hover_text.connect(self._on_hover)
        self.model_holder = QWidget()        # the VTK view goes here on first use
        QVBoxLayout(self.model_holder).setContentsMargins(0, 0, 0, 0)
        self.empty = EmptyState()
        self.view_stack = QStackedWidget()
        self.view_stack.setObjectName("sceneStack")
        self.view_stack.addWidget(self.empty)
        self.view_stack.addWidget(self.model_holder)
        self.view_stack.addWidget(self.slice_view)

        self.hint = QLabel("Drag to rotate  ·  scroll to zoom  ·  Shift + drag to move")
        self.hint.setObjectName("outputHint")

        layout.addLayout(top)
        layout.addWidget(self.depth_row)
        layout.addWidget(self.view_stack, 1)
        layout.addWidget(self.hint)
        self._set_tools_enabled(False)
        return card

    def _build_side_cards(self):
        # findings
        self.findings_card = QFrame()
        self.findings_card.setObjectName("resultCard")
        self.findings_icon = QLabel()
        self.findings_icon.setFixedSize(40, 40)
        self.findings_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        kicker = QLabel("FINDINGS")
        kicker.setObjectName("resultKicker")
        self.findings_title = QLabel()
        self.findings_title.setObjectName("resultTitle")
        self.findings_detail = plain_label("", "resultDetail")
        texts = QVBoxLayout()
        texts.setSpacing(1)
        texts.addWidget(kicker)
        texts.addWidget(self.findings_title)
        texts.addWidget(self.findings_detail)
        row = QHBoxLayout(self.findings_card)
        row.setContentsMargins(14, 12, 14, 12)
        row.setSpacing(12)
        row.addWidget(self.findings_icon, alignment=Qt.AlignmentFlag.AlignTop)
        row.addLayout(texts, 1)

        # measurements
        self.measure_card, measure = make_card("chart", "Measurements")
        self.measure_grid = QGridLayout()
        self.measure_grid.setSpacing(8)
        measure.addLayout(self.measure_grid)

        # emphysema by zone
        self.zone_card, zone = make_card("lungs", "Low-density lung (emphysema) by zone")
        zone.addWidget(plain_label(
            f"Share of each part of the lung darker than {EMPHYSEMA_HU} HU (%LAA-950). "
            "Healthy lungs are usually below about 5 %.", "placeholderText"))
        self.zone_bars = ZoneBars()
        zone.addWidget(self.zone_bars)

        # nodules
        self.nodule_card, nodule = make_card("list", "Nodule candidates")
        self.nodule_note = plain_label("", "placeholderText")
        self.nodule_table = QTableWidget(0, 4)
        self.nodule_table.setObjectName("noduleTable")
        self.nodule_table.setHorizontalHeaderLabels(["#", "Size", "Type", "Where"])
        self.nodule_table.verticalHeader().setVisible(False)
        self.nodule_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.nodule_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.nodule_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.nodule_table.setShowGrid(False)
        self.nodule_table.setWordWrap(False)
        header = self.nodule_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.nodule_table.itemSelectionChanged.connect(self._on_nodule_selected)
        self.nodule_table.setCursor(Qt.CursorShape.PointingHandCursor)
        nodule.addWidget(self.nodule_note)
        nodule.addWidget(self.nodule_table)

        # layers
        self.layer_card, layers = make_card("layers", "Layers")
        self.layer_boxes = {}
        grid = QGridLayout()
        grid.setSpacing(6)
        for i, (key, (colour, _opacity, label)) in enumerate(LAYERS.items()):
            box = QCheckBox(label.replace("&", "&&"))
            box.setChecked(key != "bones")
            box.setStyleSheet(f"QCheckBox::indicator:checked {{ background: {colour}; "
                              f"border-color: {colour}; }}")
            box.toggled.connect(lambda on, k=key: self.model_view and
                                self.model_view.set_layer_visible(k, on))
            self.layer_boxes[key] = box
            grid.addWidget(box, i // 2, i % 2)
        layers.addLayout(grid)

        # quality checks
        self.notes_card, notes = make_card("info", "Quality checks")
        self.notes_label = plain_label()
        notes.addWidget(self.notes_label)

        # how to read
        self.help_card, help_layout = make_card("info", "How to read this")
        help_layout.addWidget(plain_label(
            "<b>3D Model</b>: the lungs are see-through so you can see what is inside: "
            "<span style='color:#0d9488'>airways</span>, <span style='color:#be123c'>vessels</span>, "
            "<span style='color:#b45309'>nodule candidates</span> and, when the dataset has one, "
            "the <span style='color:#7e22ce'>tumour marked by experts</span>. "
            "Use <b>Depth plane</b> to slide a real CT slice through the model and cut away the "
            "front, to see how deep a finding lies.<br><br>"
            "<b>Slices</b>: the three standard planes. Click to move the crosshair, scroll to "
            "step through slices. <b>MIP</b> shows the brightest voxel of a thick slab: vessels "
            "turn into long lines, nodules stay round.<br><br>"
            "<b>Nodule candidates</b> are found automatically: dense, round blobs 4–40 mm across. "
            "Round blobs surrounded by lung come first; blobs at the lung root (hilum) are often "
            "vessels or lymph nodes. Each one needs a doctor's review.<br><br>"
            "Made for learning: this is not a medical device and not a diagnosis."))

        for widget in (self.findings_card, self.measure_card, self.zone_card, self.nodule_card,
                       self.layer_card, self.notes_card, self.help_card):
            self.side_layout.addWidget(widget)
        for widget in (self.findings_card, self.measure_card, self.zone_card,
                       self.nodule_card, self.notes_card):
            widget.hide()

    # ------------------------------------------------------------ states
    def _set_tools_enabled(self, enabled):
        for widget in (self.mode_switch, self.tool_stack, self.depth_row, self.model_button,
                       self.shot_button):
            widget.setEnabled(enabled)

    def _show_empty(self):
        self.empty.set_content(
            "lungs", "No scan open",
            "Open a .nii file or a DICOM folder, or try an example scan.",
            "Open Scan", self.open_file, "open",
            "Example scan" if example_scans() else None, self._open_first_example)
        self.view_stack.setCurrentWidget(self.empty)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.loading.isVisible():
            self.loading.reposition()

    def shutdown(self):
        """Called when the app closes."""
        if self.thread is not None and self.thread.isRunning():
            self.thread.quit()
            self.thread.wait(3000)
        if self.model_view is not None:
            self.model_view.plotter.close()

    # ------------------------------------------------------------ open
    def _last_folder(self):
        folder = QSettings(*SETTINGS).value("ct3d_folder", "")
        return folder if folder and Path(folder).exists() else str(DATASETS_DIR)

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open CT scan", self._last_folder(), "CT volume (*.nii *.nii.gz);;All files (*)")
        if path:
            self.open_scan(path)

    def open_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Folder of DICOM slices", self._last_folder())
        if path:
            self.open_scan(path)

    def _on_example(self, index):
        path = self.example_box.itemData(index)
        self.example_box.setCurrentIndex(0)
        if path:
            self.open_scan(path)

    def _open_first_example(self):
        scans = example_scans()
        tumour = [p for p in scans if "tumour" in p.parent.name]
        if scans:
            self.open_scan(str((tumour or scans)[0]))

    def open_scan(self, path):
        if self.thread is not None and self.thread.isRunning():
            self.notify.emit("Still analysing the previous scan…", "info")
            return
        from src.ct3d.volume_io import is_volume_path
        if not is_volume_path(path):
            QMessageBox.warning(self, "Not a CT volume",
                                "Open a .nii / .nii.gz file or a folder of .dcm slices.\n"
                                "Single pictures (PNG, JPG) belong in the main window.")
            return
        QSettings(*SETTINGS).setValue("ct3d_folder", str(Path(path).parent))
        self.scan_changed.emit(f"3D Lung Modeling  ·  {Path(path).name.split('.')[0]}",
                               "Analysing the whole scan…")
        self._set_tools_enabled(False)
        self.example_box.setEnabled(False)
        self.open_button.setEnabled(False)
        self.view_stack.setCurrentWidget(self.model_holder if self.model_view else self.empty)
        self.loading.show_progress("Starting", 0.0)

        self.thread = QThread(self)
        self.worker = AnalysisWorker(path)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.loading.show_progress)
        self.worker.progress.connect(lambda text, f: self.status.emit(text + "…"))
        self.worker.finished.connect(self._on_ready)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.start()

    def _on_failed(self, message):
        self.loading.hide()
        self.example_box.setEnabled(True)
        self.open_button.setEnabled(True)
        self._set_tools_enabled(self.study is not None)
        self.scan_changed.emit("3D Lung Modeling", "Could not analyse this scan")
        self.status.emit("Analysis failed")
        QMessageBox.warning(self, "Could not analyse the scan", message)

    def _ensure_model_view(self):
        if self.model_view is None:
            from src.gui.ct3d_views import Model3DView
            self.model_view = Model3DView()
            self.model_holder.layout().addWidget(self.model_view)
            for key, box in self.layer_boxes.items():
                self.model_view.visible[key] = box.isChecked()
        return self.model_view

    def _on_ready(self, study, meshes):
        self.study, self.meshes = study, meshes
        self.loading.hide()
        self.example_box.setEnabled(True)
        self.open_button.setEnabled(True)
        self._set_tools_enabled(True)

        volume = study.volume
        nz, ny, nx = volume.shape
        sz, sy, sx = volume.spacing
        self.scan_changed.emit(
            f"3D Lung Modeling  ·  {volume.name}",
            f"{nz} slices of {ny} × {nx}  ·  voxel {sx:.2f} × {sy:.2f} × {sz:.2f} mm  ·  "
            f"{volume.size_mm[2] / 10:.0f} × {volume.size_mm[1] / 10:.0f} × "
            f"{volume.size_mm[0] / 10:.0f} cm")

        view = self._ensure_model_view()
        view.set_study(study, meshes)
        self.slice_view.set_study(study)
        self.plane_switch.set_value(None)
        self.depth_slider.setEnabled(False)
        self.depth_value.setText("")
        self._show_findings()
        self._show_measurements()
        self._show_nodules()
        self._show_notes()
        self._on_mode(self.mode_switch.value() or "model")
        self.status.emit(
            f"Ready: {len(study.nodules)} nodule candidates, lungs {study.stats['total_l']:.2f} L")
        self.notify.emit("3D model ready: drag to rotate, scroll to zoom", "success")
        self.ready.emit()

    # ------------------------------------------------------------ side panel
    def _show_findings(self):
        study = self.study
        tumours = study.stats.get("tumours")
        nodules = study.nodules
        if tumours:
            found = tumours["found_as"]
            if found:
                icon, colour, background = "check", "#16a34a", "#f0fdf4"
                title = "Tumour found"
                detail = (f"The tumour marked by experts ({tumours['volume_ml']:.1f} ml) is "
                          f"candidate #{found[0]} of {len(nodules)}.")
            else:
                icon, colour, background = "warning", "#d97706", "#fffbeb"
                title = "Tumour missed"
                detail = (f"Experts marked a {tumours['volume_ml']:.1f} ml tumour (violet in 3D) "
                          "that is not in the candidate list: it touches the lung root or wall.")
        elif nodules:
            biggest = max(n.diameter_mm for n in nodules)
            icon, colour, background = "warning", "#d97706", "#fffbeb"
            title = f"{len(nodules)} candidates to review"
            detail = f"Largest {biggest:.0f} mm. Click one in the list to see it."
        else:
            icon, colour, background = "check", "#16a34a", "#f0fdf4"
            title = "No nodule candidates"
            detail = "No round dense blob of 4–40 mm inside the lungs."
        from src.gui.widgets import icon_font
        from src.gui.styles import ICON
        self.findings_card.setStyleSheet(f"#resultCard {{ background: {background}; "
                                         f"border: 1px solid {colour}; }}")
        self.findings_icon.setFont(icon_font(18))
        self.findings_icon.setText(ICON[icon])
        self.findings_icon.setStyleSheet(f"background: {colour}; color: white; border-radius: 20px;")
        self.findings_title.setText(title)
        self.findings_detail.setText(detail)
        self.findings_card.show()

    def _show_measurements(self):
        stats = self.study.stats
        while self.measure_grid.count():
            widget = self.measure_grid.takeAt(0).widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        items = [
            ("Both lungs", f"{stats['total_l']:.2f} L",
             "Total volume of air-filled lung, with its vessels. Adults: about 4–7 L at full breath."),
            ("Right / left", f"{stats['right_l']:.2f} / {stats['left_l']:.2f}",
             "Litres. The right lung is usually a little larger (it has three lobes, the left two)."),
            ("Emphysema", f"{stats['laa']['all']:.1f} %",
             f"%LAA-950: share of lung darker than {EMPHYSEMA_HU} HU (destroyed, over-inflated "
             "air spaces). Below about 5 % is usual for healthy lungs."),
            ("Mean density", f"{stats['mean_hu']:.0f} HU",
             "Average Hounsfield value of the lungs. Healthy inflated lung: about -850 to -700 HU."),
            ("Airways", f"{stats['airway_ml']:.0f} ml",
             "Volume of the trachea and large bronchi that were traced."),
            ("Lung height", f"{stats['lung_height_mm'] / 10:.1f} cm",
             "From the top of the lungs (apex) to the lowest point of the base."),
        ]
        if stats.get("dice") is not None:
            items.append(("Match to experts", f"{stats['dice'] * 100:.1f} %",
                          "Dice overlap between our lung outline and the outline drawn by "
                          "experts for this dataset. 100 % = identical."))
        for i, (label, value, hint) in enumerate(items):
            card = StatCard(label, value, hint)
            self.measure_grid.addWidget(card, i // 2, i % 2)
            card.count_up()
        self.measure_card.show()

        laa = stats["laa"]
        self.zone_bars.set_rows([("Upper", laa["Upper"]), ("Middle", laa["Middle"]),
                                 ("Lower", laa["Lower"]), ("Right lung", laa[RIGHT]),
                                 ("Left lung", laa[LEFT])])
        self.zone_card.show()

    def _show_nodules(self):
        nodules = self.study.nodules
        table = self.nodule_table
        table.blockSignals(True)
        table.setRowCount(len(nodules))
        for row, n in enumerate(nodules):
            where = f"{n.side} · {n.zone}"
            if n.attached > 0.25:
                where += " · at root/wall"
            cells = [str(n.index), f"{n.diameter_mm:.0f} mm",
                     "Solid" if n.mean_hu > -300 else "Sub-solid", where]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(
                    f"Candidate #{n.index}\nDiameter {n.diameter_mm:.1f} mm, longest "
                    f"{n.length_mm:.1f} mm\nVolume {n.volume_mm3 / 1000:.2f} ml\n"
                    f"Mean density {n.mean_hu:.0f} HU ({n.kind})\nSize band {n.size_band}"
                    + ("\nOverlaps the expert-marked tumour" if n.reference else ""))
                if n.reference:
                    item.setForeground(QColor("#7e22ce"))
                table.setItem(row, col, item)
            if n.reference:
                table.item(row, 0).setText(f"{n.index} ★")
        table.blockSignals(False)
        height = table.horizontalHeader().height() + sum(table.rowHeight(r) for r in range(len(nodules)))
        table.setFixedHeight(min(320, height + 4))
        table.setVisible(bool(nodules))
        self.nodule_note.setText(
            "Ranked: round blobs surrounded by lung first. ★ = overlaps the tumour marked by "
            "experts. Click a row to jump there." if nodules else
            "None found: no round dense blob of 4–40 mm inside the lungs.")
        self.nodule_card.show()

    def _show_notes(self):
        notes = list(self.study.notes)
        if not notes:
            self.notes_card.hide()
            return
        self.notes_label.setText("<br>".join(f"• {note}" for note in notes))
        self.notes_card.show()

    # ------------------------------------------------------------ interaction
    def _on_mode(self, mode):
        if self.study is None:
            return
        is_model = mode == "model"
        self.view_stack.setCurrentWidget(self.model_holder if is_model else self.slice_view)
        self.tool_stack.setCurrentWidget(self.model_tools if is_model else self.slice_tools)
        self.depth_row.setVisible(is_model)
        self.hint.setText("Drag to rotate  ·  scroll to zoom  ·  Shift + drag to move"
                          if is_model else
                          "Click to move the crosshair  ·  scroll on a view to change slice")

    def _on_plane_axis(self, axis):
        if self.model_view is None:
            return
        self.depth_slider.setEnabled(axis is not None)
        if axis is None:
            self.depth_value.setText("")
            self.model_view.set_plane(None)
            return
        count = self.model_view.plane_count(axis)
        # start at the crosshair of the slice view
        z, y, x = self.slice_view.position
        fz, fy, fx = self.study.factors
        start = {"axial": z // fz, "coronal": y // fy, "sagittal": x // fx}[axis]
        self.depth_slider.blockSignals(True)
        self.depth_slider.setRange(0, count - 1)
        self.depth_slider.setValue(min(start, count - 1))
        self.depth_slider.blockSignals(False)
        self._on_depth(self.depth_slider.value())

    def _on_depth(self, value):
        axis = self.plane_switch.value()
        if self.model_view is None or axis is None:
            return
        axis_index = {"axial": 0, "coronal": 1, "sagittal": 2}[axis]
        depth_mm = value * self.study.spacing[axis_index]
        self.depth_value.setText(f"{depth_mm / 10:.1f} cm")
        self.model_view.set_plane(axis, value, self.cut_box.isChecked())
        # keep the slice view on the same plane
        factor = self.study.factors[axis_index]
        position = list(self.slice_view.position)
        position[axis_index] = value * factor + factor // 2
        self.slice_view.set_position(tuple(position))

    def _on_slice_position(self, position):
        axis = self.plane_switch.value()
        if axis is None or self.model_view is None:
            return
        axis_index = {"axial": 0, "coronal": 1, "sagittal": 2}[axis]
        self.depth_slider.blockSignals(True)
        self.depth_slider.setValue(position[axis_index] // self.study.factors[axis_index])
        self.depth_slider.blockSignals(False)
        self.model_view.set_plane(axis, self.depth_slider.value())

    def _on_hover(self, text):
        if text:
            self.status.emit(text)

    def _on_nodule_selected(self):
        rows = self.nodule_table.selectionModel().selectedRows()
        if not rows or self.study is None:
            return
        nodule = self.study.nodules[rows[0].row()]
        self.slice_view.set_position(nodule.center_voxel)
        if self.model_view is not None:
            self.model_view.focus_nodule(nodule)
            if self.plane_switch.value() is not None:
                self._on_slice_position(self.slice_view.position)
        self.status.emit(
            f"Candidate #{nodule.index}: {nodule.diameter_mm:.1f} mm, {nodule.kind.lower()}, "
            f"{nodule.side.lower()} lung, {nodule.zone.lower()} zone, slice {nodule.center_voxel[0] + 1}")

    # ------------------------------------------------------------ export
    def _export_folder(self):
        config.OUTPUT_DIR.mkdir(exist_ok=True)
        return config.OUTPUT_DIR

    def save_screenshot(self):
        if self.study is None:
            return
        mode = self.mode_switch.value()
        default = self._export_folder() / f"{self.study.volume.name}_{mode}.png"
        path, _ = QFileDialog.getSaveFileName(self, "Save picture", str(default), "PNG picture (*.png)")
        if not path:
            return
        if mode == "model" and self.model_view is not None:
            self.model_view.screenshot(path)
        else:
            self.slice_view.figure.savefig(path, dpi=150, facecolor=self.slice_view.figure.get_facecolor())
        self.notify.emit(f"Saved {Path(path).name}", "success")

    def save_model(self):
        if self.meshes is None:
            return
        from src.ct3d.meshes import save_model
        default = self._export_folder() / f"{self.study.volume.name}_model.stl"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save 3D model", str(default),
            "STL (*.stl);;Wavefront OBJ (*.obj);;PLY (*.ply);;VTK (*.vtp)")
        if not path:
            return
        visible = {k for k, box in self.layer_boxes.items() if box.isChecked()}
        try:
            save_model(self.meshes, path, visible)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "Could not save the model", str(error))
            return
        self.notify.emit(f"Saved {Path(path).name} (visible layers)", "success")
