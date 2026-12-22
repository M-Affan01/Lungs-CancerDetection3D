"""Left sidebar: logo, steps grouped by pipeline stage, and overall progress.

Each step row is drawn by StepDelegate:
    (badge)  title
The badge shows the step number, a green tick when done,
or a lock when the step has not been written yet.

Animations:
- the blue highlight slides from the old step to the new one
- the progress bar fills smoothly
"""

from PyQt6.QtCore import (
    QEasingCurve, QPropertyAnimation, QRect, QRectF, QSize, Qt, QVariantAnimation,
    pyqtSignal,
)
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QProgressBar,
    QStyle, QStyledItemDelegate, QVBoxLayout,
)

from src.gui import styles
from src.gui.widgets import icon_font
from src.steps import STEPS

ROLE_KIND = Qt.ItemDataRole.UserRole          # "header" or "step"
ROLE_NUMBER = Qt.ItemDataRole.UserRole + 1    # step number
ROLE_STATE = Qt.ItemDataRole.UserRole + 2     # "todo", "done" or "soon"

FULL_WIDTH = 260
COMPACT_WIDTH = 72
PROGRESS_SCALE = 100  # progress bar runs 0..(steps x 100) so it can fill smoothly


class StepDelegate(QStyledItemDelegate):
    def __init__(self, parent):
        super().__init__(parent)
        self.compact = False  # badges only (narrow window)
        self.dense = False    # shorter rows (short window)

    def sizeHint(self, option, index):
        if index.data(ROLE_KIND) == "header":
            if self.compact:
                height = 13 if self.dense else 17
            else:
                height = 28 if self.dense else 34
        else:
            height = 36 if self.dense else 42
        return QSize(option.rect.width(), height)

    def paint(self, painter, option, index):
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if index.data(ROLE_KIND) == "header":
            self._paint_header(painter, option.rect, index)
        else:
            self._paint_step(painter, option, index)
        painter.restore()

    def _paint_header(self, painter, rect, index):
        if self.compact:  # just a short divider line
            painter.setPen(QPen(QColor(styles.SIDEBAR_HOVER), 1))
            y = rect.center().y()
            painter.drawLine(rect.left() + 22, y, rect.right() - 22, y)
            return
        font = QFont("Segoe UI", 8)
        font.setWeight(QFont.Weight.Bold)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1)
        painter.setFont(font)
        painter.setPen(QColor(styles.SIDEBAR_MUTED))
        painter.drawText(rect.adjusted(22, 0, -10, -6),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
                         index.data(Qt.ItemDataRole.DisplayRole).upper())

    def _paint_step(self, painter, option, index):
        rect = option.rect
        state = index.data(ROLE_STATE)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

        # hover background (the selected highlight is painted by StepList)
        row = QRectF(rect.adjusted(10, 2, -10, -2))
        if hovered and not selected:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(styles.SIDEBAR_HOVER))
            painter.drawRoundedRect(row, 8, 8)

        # badge (centred in compact mode)
        size = 24
        left = row.center().x() - size / 2 if self.compact else row.left() + 12
        badge = QRectF(left, row.center().y() - size / 2, size, size)
        self._paint_badge(painter, badge, state, selected, index.data(ROLE_NUMBER))
        if self.compact:
            return

        # title
        if selected:
            color = "white"
        elif state == "soon":
            color = styles.SIDEBAR_MUTED
        else:
            color = styles.SIDEBAR_TEXT
        font = QFont("Segoe UI", 10)
        font.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Normal)
        painter.setFont(font)
        painter.setPen(QColor(color))
        text_rect = QRect(int(badge.right()) + 12, rect.top(),
                          int(row.right() - badge.right()) - 20, rect.height())
        text = painter.fontMetrics().elidedText(
            index.data(Qt.ItemDataRole.DisplayRole), Qt.TextElideMode.ElideRight,
            text_rect.width())
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter, text)

    @staticmethod
    def _paint_badge(painter, badge, state, selected, number):
        if state == "done":
            painter.setPen(QPen(QColor("white"), 1.5) if selected else Qt.PenStyle.NoPen)
            painter.setBrush(QColor(styles.SUCCESS))
            painter.drawEllipse(badge)
            painter.setPen(QColor("white"))
            painter.setFont(icon_font(11))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, styles.ICON["check"])
        elif state == "soon":
            painter.setPen(QPen(QColor("#93c5fd" if selected else "#334155"), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(badge)
            painter.setPen(QColor("white" if selected else "#64748b"))
            painter.setFont(icon_font(10))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, styles.ICON["lock"])
        else:
            painter.setPen(QPen(QColor("white" if selected else "#475569"), 1.5))
            painter.setBrush(QColor("white") if selected else Qt.BrushStyle.NoBrush)
            painter.drawEllipse(badge)
            font = QFont("Segoe UI", 9)
            font.setWeight(QFont.Weight.Bold)
            painter.setFont(font)
            painter.setPen(QColor(styles.ACCENT if selected else styles.SIDEBAR_TEXT))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, str(number))


class StepList(QListWidget):
    """List that paints one blue highlight and slides it between rows."""

    def __init__(self):
        super().__init__()
        self._animated_rect = None
        self._slide = QVariantAnimation(self)
        self._slide.setDuration(260)
        self._slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._slide.valueChanged.connect(self._on_slide)
        self._slide.finished.connect(self._on_slide_done)
        self.currentItemChanged.connect(self._start_slide)

    def _row_rect(self, item):
        if item is None or item.data(ROLE_KIND) != "step":
            return None
        return QRectF(self.visualItemRect(item)).adjusted(10, 2, -10, -2)

    def _start_slide(self, current, previous):
        start = self._animated_rect or self._row_rect(previous)
        end = self._row_rect(current)
        if start is None or end is None or not self.isVisible():
            self.viewport().update()
            return
        self._slide.stop()
        self._slide.setStartValue(start)
        self._slide.setEndValue(end)
        self._slide.start()

    def _on_slide(self, rect):
        self._animated_rect = rect
        self.viewport().update()

    def _on_slide_done(self):
        self._animated_rect = None
        self.viewport().update()

    def paintEvent(self, event):
        rect = self._animated_rect or self._row_rect(self.currentItem())
        if rect is not None:
            painter = QPainter(self.viewport())
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(styles.ACCENT))
            painter.drawRoundedRect(rect, 8, 8)
            painter.end()
        super().paintEvent(event)


class Sidebar(QFrame):
    step_selected = pyqtSignal(int)  # sends the step number

    def __init__(self):
        super().__init__()
        self.setObjectName("sidebar")
        self.setFixedWidth(FULL_WIDTH)
        self.compact = False
        self.rows = {}  # step number -> list row

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 20, 0, 16)
        layout.setSpacing(0)
        layout.addLayout(self._build_brand())
        layout.addSpacing(16)
        layout.addWidget(self._build_step_list(), 1)
        layout.addLayout(self._build_progress())

        self._progress_animation = QPropertyAnimation(self.progress, b"value", self)
        self._progress_animation.setDuration(500)
        self._progress_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.update_progress()

    def _build_brand(self):
        logo = QLabel(styles.ICON["lungs"])
        logo.setObjectName("brandLogo")
        logo.setFont(icon_font(18))
        logo.setFixedSize(38, 38)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo.setToolTip("LungScan — Lung cancer detection")

        title = QLabel("LungScan")
        title.setObjectName("brandTitle")
        subtitle = QLabel("Cancer detection · CSC-321 DIP")
        subtitle.setObjectName("brandSubtitle")
        self.brand_texts = [title, subtitle]
        texts = QVBoxLayout()
        texts.setSpacing(0)
        texts.addWidget(title)
        texts.addWidget(subtitle)

        self.brand_row = QHBoxLayout()
        self.brand_row.setContentsMargins(20, 0, 12, 0)
        self.brand_row.setSpacing(12)
        self.brand_row.addWidget(logo)
        self.brand_row.addLayout(texts)
        self.brand_row.addStretch()
        return self.brand_row

    def _build_step_list(self):
        self.step_list = StepList()
        self.step_list.setObjectName("stepList")
        self.delegate = StepDelegate(self.step_list)
        self.step_list.setItemDelegate(self.delegate)
        self.step_list.setMouseTracking(True)
        self.step_list.setCursor(Qt.CursorShape.PointingHandCursor)
        self.step_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        stage = None
        for step in STEPS:
            if step["stage"] != stage:  # new group header
                stage = step["stage"]
                header = QListWidgetItem(stage)
                header.setData(ROLE_KIND, "header")
                header.setFlags(Qt.ItemFlag.NoItemFlags)
                self.step_list.addItem(header)

            item = QListWidgetItem(step["title"])
            item.setData(ROLE_KIND, "step")
            item.setData(ROLE_NUMBER, step["number"])
            item.setData(ROLE_STATE, "todo" if step["module"] or step.get("page") else "soon")
            item.setToolTip(f"Step {step['number']}: {step['title']}")
            self.step_list.addItem(item)
            self.rows[step["number"]] = self.step_list.row(item)

        self.step_list.currentItemChanged.connect(self._on_item_changed)
        return self.step_list

    def _build_progress(self):
        self.progress_label = QLabel("Pipeline progress")
        self.progress_label.setObjectName("progressLabel")
        self.progress_value = QLabel()
        self.progress_value.setObjectName("progressValue")

        # [space] label [space] value [space]: the stretch of each space is
        # switched in set_compact() to right-align or centre the value
        top = QHBoxLayout()
        top.addStretch(0)
        top.addWidget(self.progress_label)
        top.addStretch(1)
        top.addWidget(self.progress_value)
        top.addStretch(0)

        self.progress = QProgressBar()
        self.progress.setObjectName("progress")
        self.progress.setTextVisible(False)
        self.progress.setMaximum(len(STEPS) * PROGRESS_SCALE)
        self.progress.setFixedHeight(6)

        self.progress_box = QVBoxLayout()
        self.progress_box.setContentsMargins(20, 12, 20, 0)
        self.progress_box.setSpacing(8)
        self.progress_box.addLayout(top)
        self.progress_box.addWidget(self.progress)
        self._progress_row = top
        return self.progress_box

    # ------------------------------------------------------------ public
    def set_compact(self, compact):
        """Compact = badges only (for narrow windows).

        Switched instantly on purpose: animating the width would resize the
        matplotlib chart on every frame and make the whole window stutter.
        """
        if compact == self.compact:
            return
        self.compact = compact
        self.setFixedWidth(COMPACT_WIDTH if compact else FULL_WIDTH)
        self.delegate.compact = compact
        for label in self.brand_texts:
            label.setVisible(not compact)
        self.brand_row.setContentsMargins(17 if compact else 20, 0, 12, 0)
        self.progress_label.setVisible(not compact)
        for index, (normal, small) in {0: (0, 1), 2: (1, 0), 4: (0, 1)}.items():
            self._progress_row.setStretch(index, small if compact else normal)
        self.progress_box.setContentsMargins(*(12, 12, 12, 0) if compact else (20, 12, 20, 0))
        self.step_list.doItemsLayout()
        self.step_list.viewport().update()

    def set_dense(self, dense):
        """Dense = shorter rows, so all steps fit on short screens."""
        if dense == self.delegate.dense:
            return
        self.delegate.dense = dense
        self.layout().setContentsMargins(0, 14 if dense else 20, 0, 12 if dense else 16)
        self.layout().itemAt(1).changeSize(0, 10 if dense else 16)  # gap under logo
        self.layout().invalidate()
        self.step_list.doItemsLayout()

    def set_step_state(self, number, state):
        """state: 'todo', 'done' or 'soon'."""
        self.step_list.item(self.rows[number]).setData(ROLE_STATE, state)
        self.update_progress()

    def reset_states(self):
        """Mark every written step as not done (used when a new image is loaded)."""
        for step in STEPS:
            if step["module"] or step.get("page"):
                self.step_list.item(self.rows[step["number"]]).setData(ROLE_STATE, "todo")
        self.update_progress()

    def update_progress(self):
        done = sum(1 for row in self.rows.values()
                   if self.step_list.item(row).data(ROLE_STATE) == "done")
        self.progress_value.setText(f"{done} / {len(STEPS)}")
        self.progress.setToolTip(f"{done} of {len(STEPS)} steps done")
        target = done * PROGRESS_SCALE
        if self._progress_animation.endValue() == target:
            return
        self._progress_animation.stop()
        self._progress_animation.setStartValue(self.progress.value())
        self._progress_animation.setEndValue(target)
        self._progress_animation.start()

    def select(self, number):
        self.step_list.setCurrentRow(self.rows[number])

    def _on_item_changed(self, item, _previous):
        if item is not None and item.data(ROLE_KIND) == "step":
            self.step_selected.emit(item.data(ROLE_NUMBER))
