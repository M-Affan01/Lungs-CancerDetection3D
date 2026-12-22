"""Main window of the app.

Layout:
    +-----------+---------------------------------------------------------+
    | LungScan  |  DATA COLLECTION · STEP 2 OF 8                          |
    |           |  Step title                   [Load Image] [Save Output]|
    | DATA ...  |  summary                                                |
    |  (1) ...  |  +-----------------------------------+  +-------------+ |
    |  (2) ...  |  | Output   hint        zoom/pan     |  | Statistics  | |
    | PRE-...   |  |                                   |  | About step  | |
    |  (3) ...  |  |        image / histogram          |  | MATLAB code | |
    |           |  +-----------------------------------+  +-------------+ |
    | progress  |  [< Previous]                                [Next >]   |
    +-----------+---------------------------------------------------------+
    | status bar                                              image info  |
    +---------------------------------------------------------------------+

Responsive: the sidebar collapses to badges, the side panel narrows and
scrolls, and margins shrink on small windows (see _apply_responsive_layout).

Animations: page content fades in when a step opens, stat numbers count up,
the sidebar highlight slides, toasts slide in, and a drop overlay appears
while dragging an image over the window.
"""

from pathlib import Path

from PyQt6.QtCore import QEvent, QSettings, Qt, QTimer, QUrl
from PyQt6.QtGui import QAction, QDesktopServices, QGuiApplication, QKeySequence
from PyQt6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget,
)

from src import config
from src.gui import styles
from src.gui.animations import fade_in
from src.gui.image_canvas import ImageCanvas
from src.gui.sidebar import Sidebar
from src.gui.widgets import (
    CodeView, DropOverlay, FadeVeil, ParamsCard, ResultCard, SegmentedControl, StatCard,
    Toast, card_title, glyph_icon,
)
from src.pipeline import run_step
from src.steps import STEPS, step1_load_image, step_that_produces
from src.utils.image_io import IMAGE_EXTENSIONS

# Smallest window allowed (fits a 1024 x 600 screen)
MIN_WIDTH, MIN_HEIGHT = 900, 560

# Responsive breakpoints (window size in pixels)
COMPACT_SIDEBAR_BELOW = 1250   # narrower: sidebar shows badges only
ICON_BUTTONS_BELOW = 1050      # narrower: header buttons show icons only
SHORT_WINDOW_BELOW = 760       # shorter: smaller margins and title
SCROLLBAR_ROOM = 10            # space kept for the side panel's thin scrollbar

SETTINGS = ("LungScan", "DIP-Assignment1")
CT3D_STEP = next(s["number"] for s in STEPS if s.get("page") == "ct3d")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(config.APP_TITLE)
        self.setMinimumSize(MIN_WIDTH, MIN_HEIGHT)
        self.setStyleSheet(styles.STYLE_SHEET + styles.STUDIO_SHEET)
        self.setAcceptDrops(True)

        # Results of every step, named like the MATLAB variables (I, J, K, BW ...)
        self.results = {}
        self.current_step = 1
        self.params = {}  # step number -> chosen settings, e.g. {3: {"size": 5, ...}}
        self.views = {}   # step number -> chosen view name, e.g. {3: "Difference"}
        self.ct3d_panel = None      # step 9: real CT scan page (opened on request)
        self.image3d_panel = None   # step 9: 3D model of the step-1 picture
        self.step9_stack = None     # holds the two, built the first time step 9 opens
        self.step9_mode = "picture"
        self.ct3d_header = ("3D Lung Modeling", None)

        self._build_actions()
        self._build_menu()
        self._build_ui()
        self._build_status_bar()

        self.toast = Toast(self.centralWidget(), anchor=self.main_area)
        self.output_veil = FadeVeil(self.output_card)
        self.drop_overlay = DropOverlay(self.output_card)  # created last = on top
        self.output_card.installEventFilter(self)

        self._apply_responsive_layout()
        self.sidebar.select(1)

    # ================================================================ build
    def _build_actions(self):
        def action(text, shortcut, slot):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(shortcut)
            a.triggered.connect(slot)
            return a

        self.open_action = action("&Open Image...", QKeySequence.StandardKey.Open,
                                  lambda: self.load_image())
        self.sample_action = action("Use &Sample Image", "Ctrl+Shift+S", self.load_sample)
        self.save_action = action("&Save Output", QKeySequence.StandardKey.Save, self.save_output)
        self.folder_action = action("Open Output &Folder", "Ctrl+Shift+O", self.open_output_folder)
        self.exit_action = action("E&xit", "Ctrl+Q", self.close)
        self.prev_action = action("&Previous Step", "Ctrl+Left", self.go_previous)
        self.next_action = action("&Next Step", "Ctrl+Right", self.go_next)
        self.about_action = action("&About", "F1", self.show_about)
        self.run_all_action = action("&Run All Steps", "Ctrl+R", self.run_all)
        self.report_action = action("Export &Report (PDF)...", "Ctrl+E", self.export_report)
        self.ct3d_action = action("&3D Lung Modeling (Step 9)", "Ctrl+3",
                                  lambda: self.sidebar.select(CT3D_STEP))

    def _build_menu(self):
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addActions([self.open_action, self.sample_action])
        file_menu.addSeparator()
        file_menu.addAction(self.ct3d_action)
        file_menu.addSeparator()
        file_menu.addActions([self.save_action, self.report_action, self.folder_action])
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)

        step_menu = self.menuBar().addMenu("&Steps")
        step_menu.addActions([self.prev_action, self.next_action])
        step_menu.addSeparator()
        step_menu.addAction(self.run_all_action)

        self.menuBar().addMenu("&Help").addAction(self.about_action)

    def _build_ui(self):
        self.sidebar = Sidebar()
        self.sidebar.step_selected.connect(self.select_step)

        main = QWidget()
        main.setObjectName("mainArea")
        self.main_area = main
        self.main_layout = QVBoxLayout(main)
        self.main_layout.addWidget(self._build_header())

        # step pages: the usual output + side panel, or step 9's own 3D page
        self.steps_page = QWidget()
        self.content_row = QHBoxLayout(self.steps_page)
        self.content_row.setContentsMargins(0, 0, 0, 0)
        self.content_row.addWidget(self._build_output_card(), 1)
        self.content_row.addWidget(self._build_side_panel())
        self.content_stack = QStackedWidget()
        self.content_stack.addWidget(self.steps_page)
        self.main_layout.addWidget(self.content_stack, 1)
        self.main_layout.addLayout(self._build_footer())

        central = QWidget()
        row = QHBoxLayout(central)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self.sidebar)
        row.addWidget(main, 1)
        self.setCentralWidget(central)

    def _build_header(self):
        self.breadcrumb = QLabel()
        self.breadcrumb.setObjectName("breadcrumb")
        self.title_label = QLabel()
        self.title_label.setObjectName("stepTitle")
        self.summary_label = QLabel()
        self.summary_label.setObjectName("stepSummary")

        texts = QVBoxLayout()
        texts.setSpacing(3)
        texts.addWidget(self.breadcrumb)
        texts.addWidget(self.title_label)
        texts.addWidget(self.summary_label)

        self.load_button = QPushButton("  Load Image")
        self.load_button.setIcon(glyph_icon("open", "white"))
        self.load_button.setToolTip("Open a CT image  (Ctrl+O)")
        self.load_button.clicked.connect(lambda: self.load_image())

        self.save_button = QPushButton("  Save Output")
        self.save_button.setObjectName("secondary")
        self.save_button.setIcon(glyph_icon("save", styles.TEXT))
        self.save_button.setToolTip("Save this figure to the output folder  (Ctrl+S)")
        self.save_button.clicked.connect(self.save_output)

        self.report_button = QPushButton("  Report")
        self.report_button.setObjectName("secondary")
        self.report_button.setIcon(glyph_icon("report", styles.TEXT))
        self.report_button.setToolTip("Export every step, its code and numbers as a PDF  (Ctrl+E)")
        self.report_button.clicked.connect(self.export_report)

        self.header_buttons = (self.load_button, self.report_button, self.save_button)
        for button in self.header_buttons:
            button.setCursor(Qt.CursorShape.PointingHandCursor)

        self.header_widget = QWidget()
        header = QHBoxLayout(self.header_widget)
        header.setContentsMargins(0, 0, 0, 0)
        header.addLayout(texts)
        header.addStretch()
        for button in self.header_buttons:
            header.addWidget(button, alignment=Qt.AlignmentFlag.AlignBottom)
        return self.header_widget

    def _build_output_card(self):
        self.output_card = QFrame()
        self.output_card.setObjectName("card")

        self.image_canvas = ImageCanvas()
        top = card_title("photo", "Output")
        self.output_hint = QLabel("Hover to read exact values")
        self.output_hint.setObjectName("outputHint")
        top.insertWidget(2, self.output_hint)
        self.view_switch = SegmentedControl()
        self.view_switch.setToolTip("Choose how to look at the result")
        self.view_switch.value_changed.connect(self._on_view_changed)
        top.addWidget(self.view_switch)
        top.addSpacing(6)
        top.addWidget(self.image_canvas.toolbar)

        layout = QVBoxLayout(self.output_card)
        layout.setContentsMargins(16, 12, 16, 16)
        layout.setSpacing(8)
        layout.addLayout(top)
        layout.addWidget(self.image_canvas, 1)
        return self.output_card

    def _build_side_panel(self):
        # Result card (only once the classification has run)
        self.result_card = ResultCard()
        self.result_card.hide()

        # Settings card (only for steps with PARAMS)
        self.params_card = ParamsCard()
        self.params_card.params_changed.connect(self._on_params_changed)

        # Statistics card
        self.stats_card = QFrame()
        self.stats_card.setObjectName("card")
        self.stats_grid = QGridLayout()
        self.stats_grid.setSpacing(8)
        self.stats_placeholder = QLabel("Numbers appear here after the step runs.")
        self.stats_placeholder.setObjectName("placeholderText")
        self.stats_placeholder.setWordWrap(True)
        stats_layout = QVBoxLayout(self.stats_card)
        stats_layout.setContentsMargins(16, 14, 16, 16)
        stats_layout.setSpacing(12)
        stats_layout.addLayout(card_title("chart", "Statistics"))
        stats_layout.addWidget(self.stats_placeholder)
        stats_layout.addLayout(self.stats_grid)

        # About card
        self.about_card = QFrame()
        self.about_card.setObjectName("card")
        self.explanation = QLabel()
        self.explanation.setObjectName("explanation")
        self.explanation.setWordWrap(True)
        self.explanation.setTextFormat(Qt.TextFormat.RichText)
        about_layout = QVBoxLayout(self.about_card)
        about_layout.setContentsMargins(16, 14, 16, 16)
        about_layout.setSpacing(10)
        about_layout.addLayout(card_title("info", "About this step"))
        about_layout.addWidget(self.explanation)

        # MATLAB code card
        self.code_view = CodeView()

        # The three cards scroll together when the window is short
        panel = QWidget()
        panel.setObjectName("sidePanel")
        self.side_layout = QVBoxLayout(panel)
        self.side_layout.setContentsMargins(0, 0, 0, 0)
        self.side_layout.addWidget(self.result_card)
        self.side_layout.addWidget(self.params_card)
        self.side_layout.addWidget(self.stats_card)
        self.side_layout.addWidget(self.about_card)
        self.side_layout.addWidget(self.code_view)
        self.side_layout.addStretch()

        self.side_panel = QScrollArea()
        self.side_panel.setObjectName("sideScroll")
        self.side_panel.setWidget(panel)
        self.side_panel.setWidgetResizable(True)
        self.side_panel.setFrameShape(QFrame.Shape.NoFrame)
        self.side_panel.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        return self.side_panel

    def _build_footer(self):
        self.prev_button = QPushButton("  Previous")
        self.prev_button.setObjectName("secondary")
        self.prev_button.setIcon(glyph_icon("left", styles.TEXT, 12))
        self.prev_button.setToolTip("Previous step  (Ctrl+←)")
        self.prev_button.clicked.connect(self.go_previous)

        self.next_button = QPushButton("Next  ")
        self.next_button.setIcon(glyph_icon("right", "white", 12))
        self.next_button.setLayoutDirection(Qt.LayoutDirection.RightToLeft)  # icon on the right
        self.next_button.setToolTip("Next step  (Ctrl+→)")
        self.next_button.clicked.connect(self.go_next)

        for button in (self.prev_button, self.next_button):
            button.setCursor(Qt.CursorShape.PointingHandCursor)

        footer = QHBoxLayout()
        footer.addWidget(self.prev_button)
        footer.addStretch()
        footer.addWidget(self.next_button)
        return footer

    def _build_status_bar(self):
        self.image_status = QLabel("No image loaded")
        self.statusBar().addPermanentWidget(self.image_status)
        self.statusBar().showMessage("Ready — load a CT scan to begin")

    # ================================================================ helpers
    def _show_stats(self, items):
        """Fill the Statistics card with StatCards that fade in and count up.

        items: (label, value) or (label, value, hint). Long values take a full row.
        """
        while self.stats_grid.count():
            old = self.stats_grid.takeAt(0).widget()
            old.setParent(None)  # remove from screen right away
            old.deleteLater()
        self.stats_placeholder.setVisible(not items)

        row = col = 0
        for index, item in enumerate(items):
            label, value = item[0], item[1]
            hint = item[2] if len(item) > 2 else None
            card = StatCard(label, value, hint)
            wide = len(str(value)) > 16
            if wide and col == 1:
                row, col = row + 1, 0
            self.stats_grid.addWidget(card, row, col, 1, 2 if wide else 1)
            if wide or col == 1:
                row, col = row + 1, 0
            else:
                col = 1
            fade_in(card, 320, 90 + index * 45)
            card.count_up()

    def _set_explanation(self, html=None):
        """Set the About text and grow the label so no line gets cut off."""
        if html is not None:
            self.explanation.setText(html)
        text_width = self.side_panel.width() - SCROLLBAR_ROOM - 34  # card padding
        self.explanation.setMinimumHeight(self.explanation.heightForWidth(text_width))

    def _animate_page(self):
        """Content fades in from top to bottom when a step opens."""
        fade_in(self.header_widget, 240)
        self.output_veil.play(380, 60)  # not fade_in: see FadeVeil
        self.drop_overlay.raise_()
        fade_in(self.about_card, 340, 120)
        fade_in(self.code_view, 340, 170)

    def _update_navigation(self):
        self.prev_button.setEnabled(self.current_step > 1)
        has_next = self.current_step < len(STEPS)
        self.next_button.setVisible(has_next)      # the last step has no "Next"
        self.next_button.setEnabled(has_next)
        self.prev_action.setEnabled(self.prev_button.isEnabled())
        self.next_action.setEnabled(self.next_button.isEnabled())
        has_plot = self.image_canvas.has_plot()
        self.save_button.setEnabled(has_plot)
        self.save_action.setEnabled(has_plot)
        self.output_hint.setVisible(has_plot)
        has_image = "I" in self.results
        for widget in (self.report_button, self.run_all_action, self.report_action):
            widget.setEnabled(has_image)
        self._update_hint()

    def _update_hint(self):
        self.output_hint.setText("" if self.width() < 1100 else "Hover to read exact values")

    def _update_result_card(self, number):
        """Show the final decision on the classification step."""
        module = STEPS[number - 1]["module"]
        show = (module is not None and "verdict" in module.PRODUCES
                and "verdict" in self.results)
        if show:
            self.result_card.set_result(self.results["verdict"], self.results.get("features"),
                                        len(self.results.get("regions", [])))
            fade_in(self.result_card, 360, 60)
        self.result_card.setVisible(show)

    # ================================================================ window size
    def show_fitted(self):
        """Open at the last used size, or sized to fit this screen."""
        settings = QSettings(*SETTINGS)
        geometry = settings.value("window/geometry")
        if geometry is not None and self.restoreGeometry(geometry):
            if settings.value("window/maximized", False, type=bool):
                self.showMaximized()
            else:
                self.show()
            return

        screen = QGuiApplication.primaryScreen().availableGeometry()
        if screen.width() < 1500 or screen.height() < 900:
            self.showMaximized()  # small / laptop screen: use all of it
        else:
            width, height = int(screen.width() * 0.85), int(screen.height() * 0.88)
            self.resize(width, height)
            self.move(screen.center().x() - width // 2, screen.center().y() - height // 2)
            self.show()

    def closeEvent(self, event):
        for panel in (self.ct3d_panel, self.image3d_panel):
            if panel is not None:
                panel.shutdown()
        settings = QSettings(*SETTINGS)
        settings.setValue("window/geometry", self.saveGeometry())
        settings.setValue("window/maximized", self.isMaximized())
        super().closeEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_responsive_layout()
        self.toast.reposition()

    def eventFilter(self, watched, event):
        if watched is self.output_card and event.type() == QEvent.Type.Resize:
            self.drop_overlay.setGeometry(self.output_card.rect())
            self.output_veil.setGeometry(self.output_card.rect())
        return super().eventFilter(watched, event)

    def _apply_responsive_layout(self):
        """Adapt the layout to the current window size."""
        width, height = self.width(), self.height()
        short = height < SHORT_WINDOW_BELOW

        # Sidebar: full or badges only; shorter rows on short windows
        self.sidebar.set_compact(width < COMPACT_SIDEBAR_BELOW)
        self.sidebar.set_dense(height < 800)

        # Side panel width
        if width >= 1600:
            panel = 360
        elif width >= 1250:
            panel = 320
        else:
            panel = 290
        self.side_panel.setFixedWidth(panel + SCROLLBAR_ROOM)

        # Spacing and title size
        gap = 12 if short else 16
        if short:
            self.main_layout.setContentsMargins(18, 12, 18, 10)
        else:
            self.main_layout.setContentsMargins(28, 22, 28, 16)
        self.main_layout.setSpacing(gap)
        self.content_row.setSpacing(gap)
        self.side_layout.setSpacing(gap)
        self.title_label.setStyleSheet(f"font-size: {19 if short else 24}px;")
        self.summary_label.setVisible(height >= 620)
        self._update_hint()

        # Header buttons: text + icon, or icon only
        icon_only = width < ICON_BUTTONS_BELOW
        for button, text in ((self.load_button, "  Load Image"),
                             (self.report_button, "  Report"),
                             (self.save_button, "  Save Output")):
            button.setText("" if icon_only else text)

        self._set_explanation()  # re-wrap the About text for the new width

    # ================================================================ steps
    def select_step(self, number):
        """Show the page of a step, running it first if needed."""
        self.current_step = number
        step = STEPS[number - 1]
        module = step["module"]

        self.breadcrumb.setText(f"{step['stage'].upper()}   ·   STEP {number} OF {len(STEPS)}")
        self.title_label.setText(step["title"])
        self.load_button.setVisible(number == 1)
        self.save_button.setVisible(not step.get("page"))

        if step.get("page") == "ct3d":
            self._show_ct3d_page()
            return
        self.content_stack.setCurrentWidget(self.steps_page)

        # Settings card and view switch only for steps that have them
        spec = getattr(module, "PARAMS", None)
        self.params_card.setVisible(bool(spec))
        if spec:
            self.params_card.set_params(spec, self._params(number))
        views = getattr(module, "VIEWS", None)
        self.view_switch.setVisible(bool(views))
        if views:
            self.view_switch.set_options([(view, view) for view in views])
            self.view_switch.set_value(self.views.get(number, views[0]))

        if module is None:
            self.summary_label.setText("This step has not been built yet.")
            self._set_explanation("It will be added in an upcoming part of the assignment.")
            self.code_view.set_code("")
            self._show_stats([])
            self.image_canvas.show_empty(
                "lock", "Coming soon", "This step is not part of the app yet.")
        else:
            self.summary_label.setText(module.SUMMARY)
            self._set_explanation(module.EXPLANATION)
            self._show_step_output(number, module)
            self._update_code(number, module)

        self._update_result_card(number)
        self._update_navigation()
        self._animate_page()

    def _show_ct3d_page(self):
        """Step 9: the picture of step 1, after steps 2-8, as an estimated 3D model.
        A full CT scan can be opened there instead, for a real 3D model."""
        if self.step9_stack is None:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                from src.gui.image3d_panel import Image3DPanel
                self.image3d_panel = Image3DPanel()
            except ImportError as error:
                QApplication.restoreOverrideCursor()
                QMessageBox.warning(
                    self, "3D Lung Modeling needs more packages",
                    f"{error}\n\nInstall them with:\n  py -m pip install -r requirements.txt")
                self.content_stack.setCurrentWidget(self.steps_page)
                return
            QApplication.restoreOverrideCursor()
            panel = self.image3d_panel
            panel.status.connect(lambda text: self.statusBar().showMessage(text, 6000))
            panel.notify.connect(lambda text, kind: self.toast.show_message(text, kind))
            panel.open_scan_requested.connect(lambda: self._set_step9_mode("scan"))
            self.step9_stack = QStackedWidget()
            self.step9_stack.addWidget(panel)
            self.content_stack.addWidget(self.step9_stack)
        self.content_stack.setCurrentWidget(self.step9_stack)
        self._set_step9_mode(self.step9_mode)
        self._update_navigation()
        fade_in(self.header_widget, 240)

    def _set_step9_mode(self, mode):
        """'picture': estimated 3D of the step-1 picture. 'scan': a real CT scan."""
        self.step9_mode = mode
        if mode == "scan":
            if self.ct3d_panel is None:
                from src.gui.ct3d_panel import CT3DPanel
                panel = self.ct3d_panel = CT3DPanel()
                panel.status.connect(lambda text: self.statusBar().showMessage(text))
                panel.notify.connect(lambda text, kind: self.toast.show_message(text, kind))
                panel.scan_changed.connect(self._on_ct3d_scan)
                panel.ready.connect(lambda: self.sidebar.set_step_state(CT3D_STEP, "done"))
                panel.back_requested.connect(lambda: self._set_step9_mode("picture"))
                self.step9_stack.addWidget(panel)
            self.step9_stack.setCurrentWidget(self.ct3d_panel)
            title, summary = self.ct3d_header
            self.title_label.setText(title)
            self.summary_label.setText(summary or "Open a whole CT scan (.nii file or DICOM "
                                                  "folder) for a real 3D model")
            return

        panel = self.image3d_panel
        self.step9_stack.setCurrentWidget(panel)
        self.title_label.setText(STEPS[CT3D_STEP - 1]["title"])
        if "I" not in self.results:
            self.summary_label.setText(STEPS[CT3D_STEP - 1]["summary"])
            panel.show_missing(lambda: self.sidebar.select(1))
            return
        name = self.results.get("file_name", "your picture")
        self.summary_label.setText(f"{name} after steps 1–8, as a 3D model "
                                   "(depth estimated from the outlines)")
        if not self._run_all_now():          # steps 2-8 first, if any is missing
            return
        panel.show_results(self.results)
        self.sidebar.set_step_state(CT3D_STEP, "done")

    def _on_ct3d_scan(self, title, summary):
        self.ct3d_header = (title, summary)
        if self.current_step == CT3D_STEP and self.step9_mode == "scan":
            self.title_label.setText(title)
            self.summary_label.setText(summary)

    # ---------------------------------------------------------------- step helpers
    def _params(self, number):
        """Chosen settings of a step (its defaults until the user changes them)."""
        module = STEPS[number - 1]["module"]
        if number not in self.params:
            self.params[number] = {p["name"]: p["default"]
                                   for p in getattr(module, "PARAMS", [])}
        return self.params[number]

    def _update_code(self, number, module):
        if hasattr(module, "matlab_code"):
            try:     # some steps also show numbers they computed (e.g. the auto SE size)
                code = module.matlab_code(self._params(number), self.results)
            except TypeError:
                code = module.matlab_code(self._params(number))
            self.code_view.set_code(code)
        else:
            self.code_view.set_code(module.MATLAB_CODE)

    def _run_module(self, number, module):
        if getattr(module, "PARAMS", None):
            return module.run(self.results, self._params(number))
        return module.run(self.results)

    def _plot_function(self, number, module):
        views = getattr(module, "VIEWS", None)
        if not views:
            return module.plot
        view = self.views.get(number, views[0])
        return lambda figure, results: module.plot(figure, results, view)

    def _invalidate_from(self, number):
        """Forget the results of a step and every step after it."""
        for step in STEPS[number - 1:]:
            module = step["module"]
            if module is None:
                if step.get("page") and step["number"] > number:
                    self.sidebar.set_step_state(step["number"], "todo")
                continue
            for name in module.PRODUCES:
                self.results.pop(name, None)
            if step["number"] > number:
                self.sidebar.set_step_state(step["number"], "todo")

    def _on_params_changed(self, values):
        number = self.current_step
        module = STEPS[number - 1]["module"]
        self.params[number] = values
        self._invalidate_from(number)
        self._show_step_output(number, module)
        self._update_code(number, module)
        self._update_result_card(number)
        self._update_navigation()
        self.output_veil.play(300)
        fade_in(self.code_view, 300, 60)
        later = [s["number"] for s in STEPS[number:] if s["module"]]
        note = f" · steps {later[0]}+ will re-run" if later else ""
        self.statusBar().showMessage(f"Step {number} re-run with new settings{note}", 5000)

    def _on_view_changed(self, view):
        number = self.current_step
        module = STEPS[number - 1]["module"]
        self.views[number] = view
        self._update_hint()
        if self.image_canvas.has_plot():
            self.image_canvas.show_plot(self._plot_function(number, module), self.results)
            self.output_veil.play(260)

    def _show_step_output(self, number, module):
        missing = [name for name in module.REQUIRES if name not in self.results]
        if number == 1 and "I" not in self.results:
            self._show_stats([])
            has_sample = config.SAMPLE_IMAGE.exists()
            self.image_canvas.show_empty(
                "upload", "Load a lung CT scan",
                "Choose an image file, or drag and drop it anywhere on this window. "
                "PNG, JPG, BMP, TIFF and DICOM (.dcm) are supported.",
                "Load Image", self.load_image, "open",
                "Use sample image" if has_sample else None, self.load_sample)
        elif missing:
            needed = step_that_produces(missing[0])
            self._show_stats([])
            self.image_canvas.show_empty(
                "lock", f"Complete Step {needed} first",
                f"This step needs the result of Step {needed} "
                f"({STEPS[needed - 1]['title']}).",
                f"Go to Step {needed}", lambda: self.sidebar.select(needed), "left")
        else:
            if any(name not in self.results for name in module.PRODUCES):
                try:
                    self.results.update(self._run_module(number, module))
                except Exception as error:
                    QMessageBox.critical(self, f"Step {number}", str(error))
                    return
                self.statusBar().showMessage(f"Step {number} finished", 4000)
            self.sidebar.set_step_state(number, "done")
            self.image_canvas.show_plot(self._plot_function(number, module), self.results)
            self._show_stats(module.stats(self.results))

    # ================================================================ actions
    def load_image(self, path=None):
        """Step 1: load an image file as grayscale (from the dialog or drag & drop)."""
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select lung CT image", str(config.IMAGES_DIR),
                "Images (" + " ".join("*" + ext for ext in IMAGE_EXTENSIONS) + ");;All files (*)")
            if not path:
                return
        try:
            loaded = step1_load_image.load(path)
        except Exception as error:
            self.toast.show_message("Could not open that file as an image", "error")
            QMessageBox.critical(self, "Load Image", str(error))
            return

        self.results = loaded            # new image: every later step starts over
        self.sidebar.reset_states()
        height, width = loaded["I"].shape
        self.image_status.setText(f"{loaded['file_name']}  ·  {width} × {height}")
        if self.current_step == 1:
            self.select_step(1)
        else:
            self.sidebar.select(1)
        self.toast.show_message(f"Loaded {loaded['file_name']}  ·  {width} × {height}",
                                action_text="Next step", callback=self.go_next)

    def load_sample(self):
        if config.SAMPLE_IMAGE.exists():
            self.load_image(str(config.SAMPLE_IMAGE))
        else:
            self.toast.show_message("Sample image not found in the images folder", "error")

    def save_output(self):
        """Save the current figure into the output folder (for the report)."""
        if not self.image_canvas.has_plot():
            return
        config.OUTPUT_DIR.mkdir(exist_ok=True)
        # e.g. step3_median_filter_3_zeros_compare.png
        title = STEPS[self.current_step - 1]["title"].lower()
        for value in self.params.get(self.current_step, {}).values():
            title += f" {value}"
        if self.view_switch.isVisible():
            title += " " + self.view_switch.value().lower()
        name = "_".join("".join(c if c.isalnum() else " " for c in title).split())
        path = config.OUTPUT_DIR / f"step{self.current_step}_{name}.png"
        self.image_canvas.save(path)
        self.toast.show_message(f"Saved  {path.name}", action_text="Open folder",
                                callback=self.open_output_folder)

    # ---------------------------------------------------------------- run all / report
    def _run_all_now(self):
        """Run every missing step at once (no animation). Returns False on an error."""
        for step in STEPS[1:]:
            if step["module"] is None:
                continue
            try:
                run_step(step["number"], self.results, self._params(step["number"]))
            except Exception as error:
                QMessageBox.critical(self, f"Step {step['number']}", str(error))
                return False
            self.sidebar.set_step_state(step["number"], "done")
        return True

    def run_all(self):
        """Run steps 2..last one after another, ticking them off in the sidebar, then
        open the last step with the result."""
        if "I" not in self.results:
            self.toast.show_message("Load an image first", "error")
            return
        numbers = [step["number"] for step in STEPS[1:] if step["module"]]
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

        def next_step(index=0):
            if index == len(numbers):
                QApplication.restoreOverrideCursor()
                self.statusBar().showMessage("All steps finished", 5000)
                self.sidebar.select(numbers[-1])
                verdict = self.results.get("verdict")
                text = {1: "Abnormal: tumour-like region found", 0: "Normal: no tumour found",
                        None: "No lungs found in this image"}.get(verdict, "Done")
                self.toast.show_message(f"All steps done  ·  {text}",
                                        action_text="Export report",
                                        callback=self.export_report)
                return
            number = numbers[index]
            self.statusBar().showMessage(f"Running step {number}: {STEPS[number - 1]['title']}…")
            try:
                run_step(number, self.results, self._params(number))
            except Exception as error:
                QApplication.restoreOverrideCursor()
                self._update_navigation()
                self.sidebar.select(number)
                QMessageBox.critical(self, f"Step {number}", str(error))
                return
            self.sidebar.set_step_state(number, "done")
            QTimer.singleShot(140, lambda: next_step(index + 1))   # lets the sidebar animate

        next_step()

    def export_report(self):
        """Run every step, then write a PDF with all views, code and numbers."""
        if "I" not in self.results:
            self.toast.show_message("Load an image first", "error")
            return
        config.OUTPUT_DIR.mkdir(exist_ok=True)
        stem = Path(self.results.get("file_name", "image")).stem
        path, _ = QFileDialog.getSaveFileName(
            self, "Export report", str(config.OUTPUT_DIR / f"report_{stem}.pdf"),
            "PDF files (*.pdf)")
        if not path:
            return
        from src.report import write_report   # imported here: only needed for reports

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if not self._run_all_now():
                return

            def progress(done, total):
                self.statusBar().showMessage(f"Writing report… part {done} of {total}")
                QApplication.processEvents()

            pages = write_report(path, self.results, self.params, on_page=progress)
        except PermissionError:
            QMessageBox.critical(self, "Export report",
                                 "Could not write the file. Is it open in a PDF viewer?")
            return
        except Exception as error:
            QMessageBox.critical(self, "Export report", str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(f"Report saved: {path}", 6000)
        self.toast.show_message(f"Report saved  ·  {pages} pages", action_text="Open",
                                callback=lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(path)))
        self._update_result_card(self.current_step)

    def open_output_folder(self):
        config.OUTPUT_DIR.mkdir(exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(config.OUTPUT_DIR)))

    def go_previous(self):
        if self.current_step > 1:
            self.sidebar.select(self.current_step - 1)

    def go_next(self):
        if self.current_step < len(STEPS):
            self.sidebar.select(self.current_step + 1)

    def show_about(self):
        QMessageBox.about(
            self, "About LungScan",
            "<h3>LungScan</h3>"
            "<p>Lung cancer detection from CT images<br>"
            "CSC-321 Digital Image Processing — Assignment 01</p>"
            "<p>Data collection → Pre-processing → Segmentation → "
            "Feature extraction → SVM classification</p>"
            "<p><b>Shortcuts</b><br>"
            "Ctrl+O open image · Ctrl+Shift+S sample image<br>"
            "Ctrl+S save output · Ctrl+Shift+O output folder<br>"
            "Ctrl+← / Ctrl+→ previous / next step<br>"
            "Ctrl+R run all steps · Ctrl+E export PDF report</p>")

    # ================================================================ drag & drop
    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if urls and Path(urls[0].toLocalFile()).suffix.lower() in IMAGE_EXTENSIONS:
            event.acceptProposedAction()
            self.drop_overlay.fade(True)

    def dragLeaveEvent(self, event):
        self.drop_overlay.fade(False)

    def dropEvent(self, event):
        self.drop_overlay.fade(False)
        self.load_image(event.mimeData().urls()[0].toLocalFile())
