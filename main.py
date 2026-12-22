"""Start the LungScan desktop app.

Run:  py main.py
"""

import sys
import traceback

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QApplication, QMessageBox

from src.gui.main_window import MainWindow
from src.gui.theme import apply_light_theme


def show_error(kind, value, tb):
    """Unexpected error: show it instead of letting PyQt close the app silently."""
    details = "".join(traceback.format_exception(kind, value, tb))
    print(details, file=sys.stderr)
    box = QMessageBox(QMessageBox.Icon.Critical, "Unexpected error",
                      f"Something went wrong: {value}\n\nThe app keeps running.")
    box.setDetailedText(details)
    box.exec()


def main():
    sys.excepthook = show_error
    # crisp rendering at 125% / 150% Windows scaling
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    apply_light_theme(app)  # stays light even when Windows is in dark mode
    window = MainWindow()
    window.show_fitted()    # sized to fit this screen
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
