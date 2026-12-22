"""Reusable widgets: icons, stat cards, empty state, code block, toast, drop overlay."""

import re

from PyQt6.QtCore import (
    QEasingCurve, QPoint, QPointF, QPropertyAnimation, QRect, QRectF, QSize, Qt,
    QTimer, QVariantAnimation, pyqtSignal,
)
from PyQt6.QtGui import (
    QColor, QFont, QGuiApplication, QIcon, QPainter, QPen, QPixmap,
    QSyntaxHighlighter, QTextCharFormat,
)
from PyQt6.QtWidgets import (
    QButtonGroup, QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel,
    QPlainTextEdit, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from src.gui import styles
from src.gui.styles import ICON, ICON_FONTS


# ================================================================ icons
def icon_font(pixel_size):
    font = QFont()
    font.setFamilies(ICON_FONTS)
    font.setPixelSize(pixel_size)
    return font


def glyph_icon(name, color, size=16):
    """Turn a font glyph into a QIcon so it can be used on buttons."""
    ratio = 2  # draw at 2x so it stays sharp on high-DPI screens
    pixmap = QPixmap(size * ratio, size * ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setFont(icon_font(size * ratio - 4))
    painter.setPen(QColor(color))
    painter.drawText(QRect(0, 0, size * ratio, size * ratio),
                     Qt.AlignmentFlag.AlignCenter, ICON[name])
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return QIcon(pixmap)


def icon_label(name, pixel_size, object_name="cardIcon"):
    label = QLabel(ICON[name])
    label.setObjectName(object_name)
    label.setFont(icon_font(pixel_size))
    return label


def card_title(icon_name, text):
    """Row with a small icon and a bold title, used at the top of cards."""
    row = QHBoxLayout()
    row.setSpacing(8)
    row.addWidget(icon_label(icon_name, 15))
    title = QLabel(text)
    title.setObjectName("cardTitle")
    row.addWidget(title)
    row.addStretch()
    return row


# ================================================================ segmented control
class SegmentedControl(QFrame):
    """Row of pill buttons where exactly one is selected (like a radio group).

    options : list of (value, text)
    Emits value_changed(value) only when the user clicks.
    """

    value_changed = pyqtSignal(object)

    def __init__(self, options=()):
        super().__init__()
        self.setObjectName("segmented")
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.group.idClicked.connect(self._on_click)
        self.values = []
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(3, 3, 3, 3)
        self.row.setSpacing(2)
        self.set_options(options)

    def set_options(self, options):
        for button in self.group.buttons():
            self.group.removeButton(button)
            button.setParent(None)
            button.deleteLater()
        self.values = [value for value, _text in options]
        for index, (_value, text) in enumerate(options):
            button = QPushButton(str(text).replace("&", "&&"))  # & would mark a shortcut key
            button.setObjectName("segment")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.group.addButton(button, index)
            self.row.addWidget(button)

    def set_value(self, value):
        """Select a value without emitting value_changed."""
        if value in self.values:
            self.group.button(self.values.index(value)).setChecked(True)

    def value(self):
        index = self.group.checkedId()
        return self.values[index] if index >= 0 else None

    def _on_click(self, index):
        self.value_changed.emit(self.values[index])


class ParamsCard(QFrame):
    """'Settings' card: one control per step parameter, plus a Reset button.

    Emits params_changed(dict) whenever the user changes a setting.
    """

    params_changed = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        self.spec = []
        self.values = {}
        self.controls = {}

        header = card_title("settings", "Settings")
        self.reset_button = QPushButton(" Reset")
        self.reset_button.setObjectName("ghost")
        self.reset_button.setIcon(glyph_icon("reset", styles.MUTED, 13))
        self.reset_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_button.setToolTip("Back to the assignment's default settings")
        self.reset_button.clicked.connect(self.reset)
        header.addWidget(self.reset_button)

        self.body = QVBoxLayout()
        self.body.setSpacing(10)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 16)
        layout.setSpacing(10)
        layout.addLayout(header)
        layout.addLayout(self.body)

    def set_params(self, spec, values):
        """Build the controls for a step's PARAMS list and show `values`."""
        while self.body.count():
            widget = self.body.takeAt(0).widget()  # keep it: the item forgets it once reparented
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self.spec, self.values, self.controls, self.labels = spec, dict(values), {}, {}

        for param in spec:
            label = QLabel(param["label"])
            label.setObjectName("paramLabel")
            control = SegmentedControl(param["options"])
            control.set_value(values[param["name"]])
            control.value_changed.connect(
                lambda value, name=param["name"]: self._on_change(name, value))
            self.body.addWidget(label)
            self.body.addWidget(control)
            self.controls[param["name"]] = control
            self.labels[param["name"]] = label
        self._update_enabled()
        self._update_reset()

    def _update_enabled(self):
        """Dim settings that do not apply ('only_for': {other_param: value})."""
        for param in self.spec:
            rule = param.get("only_for", {})
            active = all(self.values.get(key) == value for key, value in rule.items())
            self.controls[param["name"]].setEnabled(active)
            self.labels[param["name"]].setEnabled(active)
            self.controls[param["name"]].setToolTip(
                "" if active else "Not used by the selected " +
                ", ".join(key for key in rule))

    def defaults(self):
        return {param["name"]: param["default"] for param in self.spec}

    def reset(self):
        if self.values == self.defaults():
            return
        self.values = self.defaults()
        for name, control in self.controls.items():
            control.set_value(self.values[name])
        self._update_enabled()
        self._update_reset()
        self.params_changed.emit(dict(self.values))

    def _on_change(self, name, value):
        if self.values.get(name) == value:
            return
        self.values[name] = value
        self._update_enabled()
        self._update_reset()
        self.params_changed.emit(dict(self.values))

    def _update_reset(self):
        self.reset_button.setVisible(self.values != self.defaults())


# ================================================================ stat card
# "142.41", "69,832", "48.7 %", "301 px" -> can count up; "0 – 255" cannot
COUNTABLE = re.compile(r"^(\d[\d,]*)(\.\d+)?(\s*[%a-z]*)$")


class ResultCard(QFrame):
    """Final decision of the pipeline: status icon + words (never colour alone)."""

    STYLES = {   # verdict -> (icon, colour, background, title, detail prefix)
        1: ("warning", "#dc2626", "#fef2f2", "Abnormal", "Cancerous region found"),
        0: ("check", "#16a34a", "#f0fdf4", "Normal", "No tumour-like region found"),
        None: ("info", "#64748b", "#f1f5f9", "No lungs found", "Is this a chest CT scan?"),
    }

    def __init__(self):
        super().__init__()
        self.setObjectName("resultCard")
        self.icon = QLabel()
        self.icon.setFixedSize(44, 44)
        self.icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        kicker = QLabel("SVM RESULT")
        kicker.setObjectName("resultKicker")
        self.title = QLabel()
        self.title.setObjectName("resultTitle")
        self.detail = QLabel()
        self.detail.setObjectName("resultDetail")
        self.detail.setWordWrap(True)

        texts = QVBoxLayout()
        texts.setSpacing(1)
        texts.addWidget(kicker)
        texts.addWidget(self.title)
        texts.addWidget(self.detail)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(14)
        layout.addWidget(self.icon, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addLayout(texts, 1)

    def set_result(self, verdict, features=None, regions=0):
        icon, colour, background, title, prefix = self.STYLES[verdict]
        self.setStyleSheet(f"#resultCard {{ background: {background}; "
                           f"border: 1px solid {colour}; }}")
        self.icon.setFont(icon_font(20))
        self.icon.setText(ICON[icon])
        self.icon.setStyleSheet(f"background: {colour}; color: white; border-radius: 22px;")
        self.title.setText(title)
        detail = prefix
        if features and verdict is not None:
            detail += (f" · {regions} regions checked<br>Largest candidate: area "
                       f"{features['area']:,} px, eccentricity {features['eccentricity']:.3f}")
        self.detail.setText(detail)


class StatCard(QFrame):
    """Small box with a label on top and a big value below.

    hint  : optional explanation shown as a tooltip (marked with an (i) icon)
    """

    def __init__(self, label, value, hint=None):
        super().__init__()
        self.setObjectName("statCard")
        self.final_text = str(value)

        label_widget = QLabel(label)
        label_widget.setObjectName("statLabel")
        if hint:
            label_widget.setText(
                f"{label} <span style=\"font-family:'{ICON_FONTS[0]}','{ICON_FONTS[1]}';"
                f"font-size:9px;\">{ICON['info']}</span>")
            self.setToolTip(hint)

        self.value_label = QLabel(self.final_text)
        self.value_label.setObjectName("statValue")
        self.value_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 9)
        layout.setSpacing(1)
        layout.addWidget(label_widget)
        layout.addWidget(self.value_label)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def count_up(self, duration=700):
        """Animate the number from 0 up to its value (only for plain numbers)."""
        match = COUNTABLE.match(self.final_text)
        if not match:
            return
        whole, fraction, suffix = match.groups()
        target = float(whole.replace(",", "") + (fraction or ""))
        decimals = len(fraction) - 1 if fraction else 0
        use_commas = "," in whole

        def show(value):
            text = f"{value:,.{decimals}f}" if use_commas else f"{value:.{decimals}f}"
            self.value_label.setText(text + suffix)

        self._count_animation = QVariantAnimation(self)
        self._count_animation.setStartValue(0.0)
        self._count_animation.setEndValue(target)
        self._count_animation.setDuration(duration)
        self._count_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._count_animation.valueChanged.connect(show)
        self._count_animation.finished.connect(lambda: self.value_label.setText(self.final_text))
        show(0.0)
        self._count_animation.start()


# ================================================================ empty state
class PulseIcon(QWidget):
    """Round icon with a soft ring that gently pulses outwards."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(116, 116)
        self.glyph = ""
        self.phase = 0.0
        self.animation = QVariantAnimation(self)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.setDuration(1900)
        self.animation.setLoopCount(-1)
        self.animation.setEasingCurve(QEasingCurve.Type.OutQuad)
        self.animation.valueChanged.connect(self._tick)

    def set_glyph(self, glyph):
        self.glyph = glyph
        self.update()

    def _tick(self, value):
        self.phase = value
        self.update()

    def showEvent(self, event):
        self.animation.start()
        super().showEvent(event)

    def hideEvent(self, event):
        self.animation.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        center = QPointF(self.width() / 2, self.height() / 2)
        painter.setPen(Qt.PenStyle.NoPen)

        ring = QColor(styles.ACCENT)
        ring.setAlphaF(0.22 * (1 - self.phase))
        painter.setBrush(ring)
        radius = 36 + 20 * self.phase
        painter.drawEllipse(center, radius, radius)

        painter.setBrush(QColor(styles.ACCENT_SOFT))
        painter.drawEllipse(center, 36, 36)

        painter.setPen(QColor(styles.ACCENT))
        painter.setFont(icon_font(30))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.glyph)


class EmptyState(QWidget):
    """Pulsing icon + title + message + up to two buttons, shown when there is no output."""

    def __init__(self):
        super().__init__()
        self._primary_callback = None
        self._secondary_callback = None

        self.icon = PulseIcon()
        self.title = QLabel()
        self.title.setObjectName("emptyTitle")
        self.message = QLabel()
        self.message.setObjectName("emptyText")
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setFixedWidth(400)

        self.primary = QPushButton()
        self.primary.clicked.connect(lambda: self._primary_callback and self._primary_callback())
        self.secondary = QPushButton()
        self.secondary.setObjectName("secondary")
        self.secondary.clicked.connect(
            lambda: self._secondary_callback and self._secondary_callback())
        for button in (self.primary, self.secondary):
            button.setCursor(Qt.CursorShape.PointingHandCursor)

        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        buttons.addStretch()
        buttons.addWidget(self.primary)
        buttons.addWidget(self.secondary)
        buttons.addStretch()

        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addStretch()
        layout.addWidget(self.icon, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.title, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.message, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addSpacing(8)
        layout.addLayout(buttons)
        layout.addStretch()

    def set_content(self, icon, title, message, button_text=None, callback=None,
                    button_icon=None, secondary_text=None, secondary_callback=None):
        self.icon.set_glyph(ICON[icon])
        self.title.setText(title)
        self.message.setText(message)

        self._primary_callback = callback
        self.primary.setVisible(button_text is not None)
        if button_text:
            self.primary.setText("  " + button_text)
            self.primary.setIcon(glyph_icon(button_icon, "white") if button_icon else QIcon())

        self._secondary_callback = secondary_callback
        self.secondary.setVisible(secondary_text is not None)
        if secondary_text:
            self.secondary.setText(secondary_text)


# ================================================================ code block
class MatlabHighlighter(QSyntaxHighlighter):
    """Colours MATLAB code: functions, strings, numbers and comments."""

    FUNCTIONS = (r"\b(imread|imshow|figure|imhist|medfilt2|imadjust|graythresh|"
                 r"imbinarize|strel|imopen|imerode|imdilate|regionprops|fitcsvm|"
                 r"predict|bwareaopen|imfill)\b")

    def __init__(self, document):
        super().__init__(document)
        self.rules = [
            (re.compile(self.FUNCTIONS), self._format("#93c5fd", bold=True)),
            (re.compile(r"\b\d+(\.\d+)?\b"), self._format("#fdba74")),
            (re.compile(r"'[^']*'"), self._format("#86efac")),
            (re.compile(r"%.*$"), self._format("#64748b", italic=True)),
        ]

    @staticmethod
    def _format(color, bold=False, italic=False):
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        if bold:
            fmt.setFontWeight(QFont.Weight.Bold)
        fmt.setFontItalic(italic)
        return fmt

    def highlightBlock(self, text):
        for pattern, fmt in self.rules:
            for match in pattern.finditer(text):
                self.setFormat(match.start(), match.end() - match.start(), fmt)


class CodeView(QFrame):
    """Card that shows the MATLAB code of the current step, with a Copy button."""

    def __init__(self):
        super().__init__()
        self.setObjectName("card")

        header = card_title("chart", "MATLAB equivalent")
        self.copy_button = QPushButton()
        self.copy_button.setObjectName("ghost")
        self.copy_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.copy_button.setToolTip("Copy the code to the clipboard")
        self.copy_button.clicked.connect(self.copy)
        self._reset_copy_button()
        header.addWidget(self.copy_button)

        self.editor = QPlainTextEdit()
        self.editor.setObjectName("code")
        self.editor.setReadOnly(True)
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.highlighter = MatlabHighlighter(self.editor.document())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 14)
        layout.setSpacing(8)
        layout.addLayout(header)
        layout.addWidget(self.editor)

    def _reset_copy_button(self):
        self.copy_button.setText(" Copy")
        self.copy_button.setIcon(glyph_icon("copy", styles.MUTED, 14))

    def set_code(self, code):
        self.editor.setPlainText(code)
        self.copy_button.setEnabled(bool(code))
        self._reset_copy_button()
        lines = max(code.count("\n") + 1, 2)
        self.editor.setFixedHeight(min(lines, 8) * 20 + 22)

    def copy(self):
        QGuiApplication.clipboard().setText(self.editor.toPlainText())
        self.copy_button.setText(" Copied")
        self.copy_button.setIcon(glyph_icon("check", styles.SUCCESS, 14))
        QTimer.singleShot(1600, self._reset_copy_button)


# ================================================================ toast
class Toast(QFrame):
    """Small notification that slides up and then hides.

    It sits centred on the footer row of `anchor` (the main content area),
    in the empty space between the Previous and Next buttons, so it never
    covers the output or the side panel.
    """

    KINDS = {"success": ("check", styles.SUCCESS),
             "info": ("info", styles.ACCENT),
             "error": ("info", "#dc2626")}

    def __init__(self, parent, anchor):
        super().__init__(parent)
        self.anchor = anchor
        self.setObjectName("toast")
        self.hide()
        self._callback = None
        self._hiding = False

        self.icon = QLabel()
        self.icon.setFont(icon_font(14))
        self.text = QLabel()
        self.text.setObjectName("toastText")
        self.action = QPushButton()
        self.action.setObjectName("toastAction")
        self.action.setCursor(Qt.CursorShape.PointingHandCursor)
        self.action.clicked.connect(self._on_action)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 10, 10, 10)
        layout.setSpacing(10)
        layout.addWidget(self.icon)
        layout.addWidget(self.text)
        layout.addWidget(self.action)

        self.effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.effect)
        self.fade = QPropertyAnimation(self.effect, b"opacity", self)
        self.fade.setDuration(220)
        self.fade.finished.connect(self._on_fade_done)
        self.slide = QPropertyAnimation(self, b"pos", self)
        self.slide.setDuration(320)
        self.slide.setEasingCurve(QEasingCurve.Type.OutBack)

        self.hide_timer = QTimer(self)
        self.hide_timer.setSingleShot(True)
        self.hide_timer.timeout.connect(self.dismiss)

    def show_message(self, text, kind="success", action_text=None, callback=None,
                     duration=3800):
        glyph, color = self.KINDS[kind]
        self.icon.setText(ICON[glyph])
        self.icon.setStyleSheet(f"color: {color};")
        self.text.setText(text)
        self._callback = callback
        self.action.setVisible(action_text is not None)
        self.action.setText(action_text or "")
        self.adjustSize()

        start_opacity = self.effect.opacity() if self.isVisible() else 0.0
        target = self._target_pos()
        self._hiding = False
        self.move(target + QPoint(0, 18))
        self.show()
        self.raise_()
        self.slide.stop()
        self.slide.setStartValue(target + QPoint(0, 18))
        self.slide.setEndValue(target)
        self.slide.start()
        self.fade.stop()
        self.fade.setStartValue(start_opacity)
        self.fade.setEndValue(1.0)
        self.fade.start()
        self.hide_timer.start(duration)

    def dismiss(self):
        self._hiding = True
        self.fade.stop()
        self.fade.setStartValue(self.effect.opacity())
        self.fade.setEndValue(0.0)
        self.fade.start()

    def reposition(self):
        if self.isVisible() and self.slide.state() != QPropertyAnimation.State.Running:
            self.move(self._target_pos())

    def _target_pos(self):
        area = self.anchor.geometry()  # in parent coordinates
        bottom_margin = self.anchor.layout().contentsMargins().bottom()
        footer_middle = area.bottom() - bottom_margin - 20  # footer buttons are ~40px tall
        return QPoint(area.left() + (area.width() - self.width()) // 2,
                      footer_middle - self.height() // 2)

    def _on_fade_done(self):
        if self._hiding:
            self.hide()

    def _on_action(self):
        if self._callback:
            self._callback()
        self.dismiss()


# ================================================================ fade veil
class FadeVeil(QWidget):
    """White layer over a card that fades away, so the card seems to fade in.

    Used for the output card instead of an opacity effect: matplotlib canvases
    render grey inside a QGraphicsOpacityEffect.
    """

    def __init__(self, parent, color="white", radius=12):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.color = QColor(color)
        self.radius = radius
        self.alpha = 0.0
        self.hide()
        self.animation = QVariantAnimation(self)
        self.animation.setStartValue(1.0)
        self.animation.setEndValue(0.0)
        self.animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.animation.valueChanged.connect(self._tick)
        self.animation.finished.connect(self.hide)
        self._delay = QTimer(self)
        self._delay.setSingleShot(True)
        self._delay.timeout.connect(self.animation.start)

    def play(self, duration=340, delay=0):
        self.animation.stop()
        self.animation.setDuration(duration)
        self.setGeometry(self.parentWidget().rect())
        self.alpha = 1.0
        self.show()
        self.raise_()
        self._delay.start(delay)

    def _tick(self, value):
        self.alpha = value
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(self.alpha)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self.color)
        # inset by 1px so the card's border stays visible
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1),
                                self.radius - 1, self.radius - 1)


# ================================================================ drop overlay
class DropOverlay(QWidget):
    """Dashed 'Drop to load' panel shown over the output card while dragging a file."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()
        self.alpha = 0.0
        self.animation = QVariantAnimation(self)
        self.animation.setDuration(180)
        self.animation.valueChanged.connect(self._tick)
        self.animation.finished.connect(lambda: self.alpha == 0 and self.hide())

    def _tick(self, value):
        self.alpha = value
        self.update()

    def fade(self, visible):
        if visible:
            self.setGeometry(self.parentWidget().rect())
            self.show()
            self.raise_()
        self.animation.stop()
        self.animation.setStartValue(self.alpha)
        self.animation.setEndValue(1.0 if visible else 0.0)
        self.animation.start()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(self.alpha)
        box = QRectF(self.rect()).adjusted(6, 6, -6, -6)
        fill = QColor(styles.ACCENT_SOFT)
        fill.setAlpha(240)
        painter.setBrush(fill)
        painter.setPen(QPen(QColor(styles.ACCENT), 2, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(box, 12, 12)

        painter.setPen(QColor(styles.ACCENT))
        painter.setFont(icon_font(40))
        icon_box = QRectF(box.left(), box.center().y() - 64, box.width(), 56)
        painter.drawText(icon_box, Qt.AlignmentFlag.AlignCenter, ICON["upload"])
        font = QFont("Segoe UI", 13)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.drawText(QRectF(box.left(), box.center().y(), box.width(), 30),
                         Qt.AlignmentFlag.AlignCenter, "Drop to load this image")
