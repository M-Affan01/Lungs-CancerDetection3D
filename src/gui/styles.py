"""Colours, icon glyphs and the Qt style sheet (QSS) for the whole app."""

# ---------------------------------------------------------------- colours
ACCENT = "#2563eb"
ACCENT_HOVER = "#1d4ed8"
ACCENT_SOFT = "#eff6ff"
SUCCESS = "#16a34a"

SIDEBAR_BG = "#151c27"
SIDEBAR_HOVER = "#212b3a"
SIDEBAR_TEXT = "#e2e8f0"
SIDEBAR_MUTED = "#64748b"

MAIN_BG = "#f1f4f8"
CARD_BORDER = "#e2e8f0"
TEXT = "#0f172a"
MUTED = "#64748b"

CODE_BG = "#0f172a"

# ---------------------------------------------------------------- icons
# Glyphs from the "Segoe Fluent Icons" / "Segoe MDL2 Assets" fonts (Windows 10/11)
ICON_FONTS = ["Segoe Fluent Icons", "Segoe MDL2 Assets"]
ICON = {
    "check": "\uE73E",
    "lock": "\uE72E",
    "upload": "\uE898",
    "photo": "\uE91B",
    "save": "\uE74E",
    "open": "\uE8E5",
    "left": "\uE76B",
    "right": "\uE76C",
    "copy": "\uE8C8",
    "info": "\uE946",
    "chart": "\uE9D2",
    "lungs": "\uE95E",   # "health" heart-pulse glyph used as the app logo
    "clock": "\uE823",
    "settings": "\uE713",
    "reset": "\uE72C",
    "play": "\uE768",
    "report": "\uE8A5",
    "warning": "\uE7BA",
    "camera": "\uE722",
    "list": "\uE8FD",
    "layers": "\uE81E",
    "cube": "\uF158",
}

# ---------------------------------------------------------------- style sheet
STYLE_SHEET = f"""
* {{
    font-family: "Segoe UI";
}}
QMainWindow, #mainArea {{
    background: {MAIN_BG};
}}

/* ---------------- sidebar ---------------- */
#sidebar {{
    background: {SIDEBAR_BG};
}}
#brandLogo {{
    background: {ACCENT};
    color: white;
    border-radius: 10px;
}}
#brandTitle {{
    color: white;
    font-size: 15px;
    font-weight: 600;
}}
#brandSubtitle {{
    color: {SIDEBAR_MUTED};
    font-size: 11px;
}}
#stepList {{
    background: transparent;
    border: none;
    outline: none;
}}
#progressLabel {{
    color: {SIDEBAR_MUTED};
    font-size: 11px;
}}
#progressValue {{
    color: {SIDEBAR_TEXT};
    font-size: 11px;
    font-weight: 600;
}}
QProgressBar#progress {{
    background: {SIDEBAR_HOVER};
    border: none;
    border-radius: 3px;
    max-height: 6px;
}}
QProgressBar#progress::chunk {{
    background: {SUCCESS};
    border-radius: 3px;
}}

/* ---------------- header ---------------- */
#breadcrumb {{
    color: {ACCENT};
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}}
#stepTitle {{
    color: {TEXT};
    font-size: 24px;
    font-weight: 600;
}}
#stepSummary {{
    color: {MUTED};
    font-size: 13px;
}}

/* ---------------- cards ---------------- */
#card {{
    background: white;
    border: 1px solid {CARD_BORDER};
    border-radius: 12px;
}}
#cardTitle {{
    color: {TEXT};
    font-size: 13px;
    font-weight: 600;
}}
#cardIcon {{
    color: {ACCENT};
}}
#resultCard {{
    border-radius: 12px;
}}
#resultKicker {{
    color: {MUTED};
    font-size: 11px;
    font-weight: 600;
}}
#resultTitle {{
    color: {TEXT};
    font-size: 19px;
    font-weight: 700;
}}
#resultDetail {{
    color: #334155;
    font-size: 11px;
}}
#statCard {{
    background: #f8fafc;
    border: 1px solid #eef2f7;
    border-radius: 8px;
}}
#statLabel {{
    color: {MUTED};
    font-size: 11px;
}}
#statValue {{
    color: {TEXT};
    font-size: 15px;
    font-weight: 600;
}}
#explanation, #placeholderText {{
    color: #334155;
    font-size: 12px;
}}
#placeholderText {{
    color: {MUTED};
}}

/* ---------------- empty state ---------------- */
#emptyIcon {{
    background: {ACCENT_SOFT};
    color: {ACCENT};
    border-radius: 36px;
}}
#emptyTitle {{
    color: {TEXT};
    font-size: 17px;
    font-weight: 600;
}}
#emptyText {{
    color: {MUTED};
    font-size: 13px;
}}

/* ---------------- code block ---------------- */
QPlainTextEdit#code {{
    background: {CODE_BG};
    color: #e2e8f0;
    border: none;
    border-radius: 8px;
    padding: 6px 10px;
    font-family: Consolas;
    font-size: 13px;
}}

/* ---------------- buttons ---------------- */
QPushButton {{
    background: {ACCENT};
    color: white;
    border: none;
    border-radius: 8px;
    padding: 9px 18px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton:hover {{
    background: {ACCENT_HOVER};
}}
QPushButton:disabled {{
    background: #cbd5e1;
    color: #f8fafc;
}}
QPushButton#secondary {{
    background: white;
    color: {TEXT};
    border: 1px solid {CARD_BORDER};
}}
QPushButton#secondary:hover {{
    border-color: {ACCENT};
    color: {ACCENT};
}}
QPushButton#secondary:disabled {{
    color: #cbd5e1;
    border-color: {CARD_BORDER};
}}
QPushButton#ghost {{
    background: transparent;
    color: {MUTED};
    padding: 4px 8px;
    font-weight: 500;
}}
QPushButton#ghost:hover {{
    color: {ACCENT};
    background: {ACCENT_SOFT};
}}

/* ---------------- segmented control (pill buttons) ---------------- */
#segmented {{
    background: #eef2f7;
    border-radius: 8px;
}}
QPushButton#segment {{
    background: transparent;
    color: {MUTED};
    border: none;
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 600;
}}
QPushButton#segment:hover {{
    color: {TEXT};
}}
QPushButton#segment:checked {{
    background: white;
    color: {ACCENT};
}}
QPushButton#segment:disabled {{
    color: #c3cad5;
}}
QPushButton#segment:checked:disabled {{
    background: #f6f8fb;
    color: #b4bfcd;
}}
#paramLabel {{
    color: {MUTED};
    font-size: 11px;
    font-weight: 600;
}}
#paramLabel:disabled {{
    color: #c3cad5;
}}

#outputHint {{
    color: #94a3b8;
    font-size: 11px;
}}

/* ---------------- chart hover layer ---------------- */
#chartTooltip {{
    background: rgba(15, 23, 42, 235);
    color: white;
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 12px;
}}
#crosshair {{
    background: #94a3b8;
}}
#hoverDot {{
    background: #257de0;
    border: 2px solid white;
    border-radius: 6px;
}}

/* ---------------- toast ---------------- */
#toast {{
    background: {TEXT};
    border-radius: 10px;
}}
#toastText {{
    color: white;
    font-size: 13px;
}}
QPushButton#toastAction {{
    background: transparent;
    color: #93c5fd;
    padding: 4px 10px;
    font-size: 12px;
}}
QPushButton#toastAction:hover {{
    background: rgba(255, 255, 255, 20);
}}

/* ---------------- scrolling side panel ---------------- */
#sideScroll, #sidePanel, #sideScroll QWidget#qt_scrollarea_viewport {{
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: #cbd5e1;
    border-radius: 4px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background: #94a3b8;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    height: 0;
    background: transparent;
}}
#stepList QScrollBar::handle:vertical {{
    background: #334155;
}}

/* ---------------- matplotlib toolbar ---------------- */
QToolBar {{
    /* must be a solid light colour: matplotlib draws white icons on dark/transparent bars */
    background: white;
    border: none;
    spacing: 2px;
}}
QToolBar QToolButton {{
    border-radius: 6px;
    padding: 3px;
}}
QToolBar QToolButton:hover, QToolBar QToolButton:checked {{
    background: {ACCENT_SOFT};
}}
QToolBar QLabel {{
    color: {MUTED};
    font-size: 11px;
}}

/* ---------------- menus, status bar, tooltips ---------------- */
QMenuBar {{
    background: white;
    color: {TEXT};
    border-bottom: 1px solid {CARD_BORDER};
}}
QMenuBar::item {{
    padding: 5px 10px;
}}
QMenuBar::item:selected {{
    background: {ACCENT_SOFT};
    color: {ACCENT};
}}
QMenu {{
    background: white;
    color: {TEXT};
    border: 1px solid {CARD_BORDER};
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background: {ACCENT_SOFT};
    color: {ACCENT};
}}
QStatusBar {{
    background: white;
    border-top: 1px solid {CARD_BORDER};
    color: {MUTED};
}}
QStatusBar QLabel {{
    color: {MUTED};
    padding: 0 8px;
}}
QToolTip {{
    background: {TEXT};
    color: white;
    border: none;
    padding: 5px 8px;
}}
"""

# ---------------------------------------------------------------- 3D CT Studio
STUDIO_SHEET = f"""
#loadingPanel {{
    background: white;
    border: 1px solid {CARD_BORDER};
    border-radius: 12px;
}}
QProgressBar#loadBar {{
    background: #eef2f7;
    border: none;
    border-radius: 4px;
    max-height: 8px;
}}
QProgressBar#loadBar::chunk {{
    background: {ACCENT};
    border-radius: 4px;
}}
#depthValue {{
    color: {TEXT};
    font-size: 12px;
    font-weight: 600;
}}
QSlider#depthSlider::groove:horizontal {{
    background: #e2e8f0;
    height: 4px;
    border-radius: 2px;
}}
QSlider#depthSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
QSlider#depthSlider::handle:horizontal {{
    background: white;
    border: 2px solid {ACCENT};
    width: 12px;
    height: 12px;
    margin: -6px 0;
    border-radius: 8px;
}}
QSlider#depthSlider::groove:horizontal:disabled, QSlider#depthSlider::sub-page:horizontal:disabled {{
    background: #eef2f7;
}}
QSlider#depthSlider::handle:horizontal:disabled {{
    border-color: #cbd5e1;
}}
QCheckBox {{
    color: {TEXT};
    font-size: 12px;
    spacing: 7px;
}}
QCheckBox:disabled {{
    color: #b4bfcd;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1.5px solid #cbd5e1;
    border-radius: 4px;
    background: white;
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
}}
QCheckBox::indicator:checked:disabled {{
    background: #cbd5e1;
    border-color: #cbd5e1;
}}
QComboBox#exampleBox {{
    background: white;
    color: {TEXT};
    border: 1px solid {CARD_BORDER};
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
    min-width: 150px;
}}
QComboBox#exampleBox:hover {{
    border-color: {ACCENT};
}}
QComboBox#exampleBox::drop-down {{
    border: none;
    width: 22px;
}}
QComboBox QAbstractItemView {{
    background: white;
    color: {TEXT};
    border: 1px solid {CARD_BORDER};
    selection-background-color: {ACCENT_SOFT};
    selection-color: {ACCENT};
    padding: 4px;
}}
QPushButton::menu-indicator {{
    subcontrol-position: right center;
    right: 8px;
}}
QTableWidget#noduleTable {{
    background: white;
    border: none;
    font-size: 12px;
    color: {TEXT};
    selection-background-color: {ACCENT_SOFT};
    selection-color: {ACCENT};
    outline: none;
}}
QTableWidget#noduleTable::item {{
    padding: 4px 6px;
    border-bottom: 1px solid #f1f5f9;
}}
QHeaderView::section {{
    background: #f8fafc;
    color: {MUTED};
    border: none;
    border-bottom: 1px solid {CARD_BORDER};
    padding: 5px 6px;
    font-size: 11px;
    font-weight: 600;
}}
"""
