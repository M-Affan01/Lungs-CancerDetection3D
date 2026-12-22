"""Force the app's light theme.

Without this, Windows dark mode makes Qt draw white text on our light
surfaces (the menu bar and some cards became unreadable).
"""

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont, QPalette

from src.gui import styles


def apply_light_theme(app):
    app.setStyle("Fusion")
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)  # Qt 6.8+
    except AttributeError:
        pass

    palette = QPalette()
    colors = {
        QPalette.ColorRole.Window: styles.MAIN_BG,
        QPalette.ColorRole.WindowText: styles.TEXT,
        QPalette.ColorRole.Base: "#ffffff",
        QPalette.ColorRole.AlternateBase: "#f8fafc",
        QPalette.ColorRole.Text: styles.TEXT,
        QPalette.ColorRole.Button: "#ffffff",
        QPalette.ColorRole.ButtonText: styles.TEXT,
        QPalette.ColorRole.ToolTipBase: styles.TEXT,
        QPalette.ColorRole.ToolTipText: "#ffffff",
        QPalette.ColorRole.Highlight: styles.ACCENT,
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.PlaceholderText: "#94a3b8",
        QPalette.ColorRole.Link: styles.ACCENT,
    }
    for role, color in colors.items():
        palette.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text,
                 QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#94a3b8"))
    app.setPalette(palette)
    app.setFont(QFont("Segoe UI", 10))
