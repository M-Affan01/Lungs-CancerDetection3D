"""Output area: shows either an empty-state message or a matplotlib figure.

Hover layer (drawn with Qt widgets on top of the figure, so the plot never
has to be redrawn while the mouse moves):
- over an image     -> tooltip with the pixel value and its x, y position
- over a histogram  -> vertical crosshair snapped to the gray level, a dot on
                       the curve, and a tooltip with the pixel count
- over a curve      -> the same crosshair, with "input → output"
A histogram or curve axes is recognised by its `hover_counts` attribute
(one value per gray level), and may set `hover_template` for the tooltip
text (see src/utils/plotting.py).
"""

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import QFrame, QLabel, QStackedWidget

from src.gui.widgets import EmptyState

TOOLTIP_GAP = 14


class CompactToolbar(NavigationToolbar2QT):
    """matplotlib toolbar with only the useful buttons."""
    toolitems = [item for item in NavigationToolbar2QT.toolitems
                 if item[0] in ("Home", "Back", "Forward", "Pan", "Zoom")]


class ImageCanvas(QStackedWidget):
    def __init__(self):
        super().__init__()
        self.empty_state = EmptyState()

        self.figure = Figure(figsize=(6, 4.5), dpi=100, layout="constrained")
        self.figure.patch.set_facecolor("white")
        self.canvas = FigureCanvasQTAgg(self.figure)

        self.toolbar = CompactToolbar(self.canvas, None, coordinates=False)
        self.toolbar.setIconSize(QSize(18, 18))

        self.addWidget(self.empty_state)
        self.addWidget(self.canvas)
        self._build_hover_layer()

    # ------------------------------------------------------------ public
    def show_empty(self, *args, **kwargs):
        """Show a message instead of a figure (see EmptyState.set_content)."""
        self.empty_state.set_content(*args, **kwargs)
        self.setCurrentWidget(self.empty_state)
        self.toolbar.setVisible(False)
        self._hide_hover()

    def show_plot(self, plot_function, results):
        """Clear the figure, let a step draw on it, then show it."""
        self._hide_hover()
        self.figure.clear()
        plot_function(self.figure, results)
        self.canvas.draw()
        self.setCurrentWidget(self.canvas)
        self.toolbar.setVisible(True)

    def has_plot(self):
        return self.currentWidget() is self.canvas

    def save(self, path):
        self.figure.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")

    # ------------------------------------------------------------ hover layer
    def _build_hover_layer(self):
        self.crosshair = QFrame(self.canvas)
        self.crosshair.setObjectName("crosshair")
        self.hover_dot = QFrame(self.canvas)
        self.hover_dot.setObjectName("hoverDot")
        self.hover_dot.setFixedSize(12, 12)
        self.tooltip = QLabel(self.canvas)
        self.tooltip.setObjectName("chartTooltip")
        self.tooltip.setTextFormat(Qt.TextFormat.RichText)
        for widget in (self.crosshair, self.hover_dot, self.tooltip):
            widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            widget.hide()

        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.canvas.mpl_connect("figure_leave_event", lambda _event: self._hide_hover())

    def _hide_hover(self):
        for widget in (self.crosshair, self.hover_dot, self.tooltip):
            widget.hide()

    def _to_qt(self, x, y):
        """matplotlib display coords (pixels, origin bottom-left) -> Qt widget coords."""
        ratio = self.canvas.device_pixel_ratio
        return x / ratio, self.canvas.height() - y / ratio

    def _on_mouse_move(self, event):
        axes = event.inaxes
        if axes is None or event.xdata is None:
            self._hide_hover()
            return

        counts = getattr(axes, "hover_counts", None)
        if counts is not None:
            text = self._hover_histogram(axes, counts, event.xdata)
        elif axes.images:
            text = self._hover_image(axes, event.xdata, event.ydata)
        else:
            text = None

        if text is None:
            self._hide_hover()
            return
        self.tooltip.setText(text)
        self.tooltip.adjustSize()
        mouse_x, mouse_y = self._to_qt(event.x, event.y)
        x = mouse_x + TOOLTIP_GAP
        y = mouse_y + TOOLTIP_GAP
        if x + self.tooltip.width() > self.canvas.width():
            x = mouse_x - TOOLTIP_GAP - self.tooltip.width()
        if y + self.tooltip.height() > self.canvas.height():
            y = mouse_y - TOOLTIP_GAP - self.tooltip.height()
        self.tooltip.move(int(x), int(y))
        self.tooltip.show()
        self.tooltip.raise_()

    def _hover_histogram(self, axes, counts, xdata):
        level = min(max(int(round(xdata)), 0), len(counts) - 1)
        count = counts[level].item()  # int for counts, float for percentages

        x0, y0, x1, y1 = axes.bbox.extents
        left, top = self._to_qt(x0, y1)
        _, bottom = self._to_qt(x0, y0)
        px, py = self._to_qt(*axes.transData.transform((level, count)))

        self.crosshair.setGeometry(int(px), int(top), 1, int(bottom - top))
        self.crosshair.show()
        self.hover_dot.move(int(px - 6), int(py - 6))
        self.hover_dot.show()
        self.hover_dot.raise_()
        series = getattr(axes, "hover_series", None)
        if series:  # one tooltip, every series: value first, line key in the series colour
            value_format = getattr(axes, "hover_series_format", "{:,} px")
            rows = "".join(
                f"<tr><td style='color:{color}; padding-right:6px'>━</td>"
                f"<td><b>{value_format.format(values[level].item())}</b></td>"
                f"<td style='color:#cbd5e1; padding-left:8px'>{name}</td></tr>"
                for name, color, values in reversed(series))
            return (f"<table cellspacing='0'>{rows}</table>"
                    f"<span style='color:#cbd5e1'>Gray level {level}</span>")
        value_text, label_text = getattr(axes, "hover_template",
                                         ("{value:,} px", "Gray level {level}"))
        return (f"<b style='font-size:14px'>{value_text.format(value=count, level=level)}</b><br>"
                f"<span style='color:#cbd5e1'>{label_text.format(value=count, level=level)}</span>")

    def _hover_image(self, axes, xdata, ydata):
        self.crosshair.hide()
        self.hover_dot.hide()
        image = axes.images[0].get_array()
        col, row = int(xdata + 0.5), int(ydata + 0.5)
        if not (0 <= row < image.shape[0] and 0 <= col < image.shape[1]):
            return None
        value = int(image[row, col])
        label = getattr(axes, "hover_label", "gray level")
        return (f"<b style='font-size:14px'>{value}</b>"
                f"<span style='color:#cbd5e1'> &nbsp;{label}</span><br>"
                f"<span style='color:#cbd5e1'>x {col}, y {row}</span>")
