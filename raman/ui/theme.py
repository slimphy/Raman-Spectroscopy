"""어두운 테마, 색상 상수, 글자 크기 배율."""

import weakref

from PyQt6.QtGui import QColor, QFont, QPalette
from PyQt6.QtWidgets import QApplication, QStyleFactory

ACCENT = "#4fc3f7"
PRIMARY = "#1e88e5"
DANGER = "#e53935"
OK = "#66bb6a"
WARN = "#ffb74d"
BG = "#1d1f23"
PANEL = "#25282d"
FIELD = "#2e3238"
BORDER = "#3b4048"
TEXT = "#e6e8eb"
MUTED = "#9aa1aa"
PLOT_BG = "#121315"

# 분석 구간/측정값 타일에 쓰는 구분 색
SERIES_COLORS = ["#4fc3f7", "#ff8a65", "#aed581", "#ba68c8", "#ffd54f", "#4db6ac"]

BASE_POINT_SIZE = 9.0
_scale = 1.0
_scaled_widgets = []  # (weakref, factor, bold)


def _stylesheet():
    return f"""
    QMainWindow::separator {{ background: {BORDER}; width: 3px; height: 3px; }}
    QDockWidget {{ color: {TEXT}; }}
    QDockWidget::title {{ background: {PANEL}; padding: 5px 8px; border-bottom: 1px solid {BORDER}; }}
    QToolBar {{ background: {PANEL}; border: none; border-bottom: 1px solid {BORDER}; spacing: 6px; padding: 3px 6px; }}
    QStatusBar {{ background: {PANEL}; border-top: 1px solid {BORDER}; }}
    QStatusBar::item {{ border: none; }}
    QTabWidget::pane {{ border: 1px solid {BORDER}; top: -1px; }}
    QTabBar::tab {{ background: {BG}; color: {MUTED}; padding: 6px 16px; border: 1px solid transparent; }}
    QTabBar::tab:selected {{ color: {TEXT}; background: {PANEL}; border: 1px solid {BORDER};
                             border-bottom: 2px solid {ACCENT}; }}
    QTabBar::tab:hover {{ color: {TEXT}; }}
    QPushButton, QToolButton {{ background: {FIELD}; color: {TEXT}; border: 1px solid {BORDER};
                                border-radius: 4px; padding: 4px 10px; }}
    QPushButton:hover, QToolButton:hover {{ border-color: {ACCENT}; }}
    QPushButton:pressed {{ background: #3a3f47; }}
    QPushButton:checked {{ background: #24496b; border-color: {ACCENT}; }}
    QPushButton:disabled, QToolButton:disabled {{ color: #5f656d; border-color: #30343a; }}
    QPushButton[role="primary"] {{ background: {PRIMARY}; border-color: {PRIMARY}; color: white; font-weight: bold; }}
    QPushButton[role="primary"]:disabled {{ background: #2a3a4a; border-color: #2a3a4a; color: #7f8a95; }}
    QPushButton[role="danger"] {{ background: #b71c1c; border-color: #d32f2f; color: white; font-weight: bold; }}
    QPushButton[role="danger"]:hover {{ background: {DANGER}; }}
    QPushButton[role="flat"] {{ background: transparent; border: none; padding: 2px 6px; }}
    QPushButton[role="flat"]:hover {{ color: {ACCENT}; }}
    QPushButton[role="jog"] {{ font-weight: bold; padding: 2px; }}
    QToolButton#sectionHeader {{ background: transparent; border: none; border-bottom: 1px solid {BORDER};
                                 border-radius: 0; color: {TEXT}; font-weight: bold; padding: 5px 2px;
                                 text-align: left; }}
    QToolButton#sectionHeader:hover {{ color: {ACCENT}; }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {FIELD}; color: {TEXT};
        border: 1px solid {BORDER}; border-radius: 3px; padding: 2px 4px; min-height: 20px; }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
    QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled {{ color: #5f656d; }}
    QComboBox QAbstractItemView {{ background: {FIELD}; color: {TEXT}; selection-background-color: #24496b; }}
    QListWidget, QTableWidget, QTreeWidget {{ background: {FIELD}; border: 1px solid {BORDER};
        alternate-background-color: #2a2e33; gridline-color: {BORDER}; }}
    QHeaderView::section {{ background: {PANEL}; color: {MUTED}; border: none; border-right: 1px solid {BORDER};
                            padding: 3px 6px; }}
    QProgressBar {{ background: {FIELD}; border: 1px solid {BORDER}; border-radius: 3px; text-align: center;
                    color: {TEXT}; min-height: 14px; }}
    QProgressBar::chunk {{ background: {PRIMARY}; border-radius: 2px; }}
    QScrollArea {{ border: none; background: transparent; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QFrame#tile {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; }}
    QFrame#card {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; }}
    QRadioButton#orderCard {{ background: {FIELD}; border: 1px solid {BORDER}; border-radius: 5px;
                              padding: 6px 8px; }}
    QRadioButton#orderCard:checked {{ border-color: {ACCENT}; background: #213447; }}
    QLabel[role="muted"] {{ color: {MUTED}; }}
    QLabel[role="hint"] {{ color: {MUTED}; font-style: italic; }}
    QLabel[role="pending"] {{ color: {WARN}; font-weight: bold; }}
    QLabel[role="lock"] {{ background: #4a3b10; color: #ffd54f; padding: 4px 8px; border-radius: 3px; }}
    QLabel[role="mono"] {{ font-family: Consolas, "D2Coding", monospace; }}
    QLabel[role="badge"] {{ background: #213447; color: {ACCENT}; border: 1px solid #2f5677;
                            border-radius: 9px; padding: 1px 8px; }}
    QLabel[role="summary"] {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 5px; padding: 6px 8px; }}
    QCheckBox, QRadioButton {{ spacing: 6px; }}
    QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
    """


def apply_theme(app: QApplication, scale: float = 1.0) -> None:
    app.setStyle(QStyleFactory.create("Fusion"))
    pal = QPalette()
    roles = {
        QPalette.ColorRole.Window: BG,
        QPalette.ColorRole.WindowText: TEXT,
        QPalette.ColorRole.Base: FIELD,
        QPalette.ColorRole.AlternateBase: "#2a2e33",
        QPalette.ColorRole.Text: TEXT,
        QPalette.ColorRole.Button: FIELD,
        QPalette.ColorRole.ButtonText: TEXT,
        QPalette.ColorRole.Highlight: "#24496b",
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.ToolTipBase: PANEL,
        QPalette.ColorRole.ToolTipText: TEXT,
        QPalette.ColorRole.PlaceholderText: MUTED,
    }
    for role, color in roles.items():
        pal.setColor(role, QColor(color))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#5f656d"))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor("#5f656d"))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#5f656d"))
    app.setPalette(pal)
    app.setStyleSheet(_stylesheet())
    set_font_scale(scale)


def font_scale() -> float:
    return _scale


def set_font_scale(scale: float) -> None:
    """앱 전체 글자 크기를 바꾸고, 큰 글씨로 등록된 위젯도 함께 갱신한다."""
    global _scale
    _scale = float(scale)
    app = QApplication.instance()
    font = QFont("Malgun Gothic")
    font.setPointSizeF(BASE_POINT_SIZE * _scale)
    app.setFont(font)
    alive = []
    for ref, factor, bold in _scaled_widgets:
        widget = ref()
        if widget is None:
            continue
        _apply_scaled(widget, factor, bold)
        alive.append((ref, factor, bold))
    _scaled_widgets[:] = alive
    # 이미 만들어진 위젯은 앱 폰트 변경을 자동으로 따라가지 않을 수 있다.
    for widget in app.allWidgets():
        if not any(ref() is widget for ref, _f, _b in _scaled_widgets):
            f = widget.font()
            f.setPointSizeF(BASE_POINT_SIZE * _scale)
            widget.setFont(f)


def _apply_scaled(widget, factor, bold):
    f = QFont(widget.font())
    f.setPointSizeF(BASE_POINT_SIZE * _scale * factor)
    f.setBold(bold)
    widget.setFont(f)


def scaled(widget, factor: float, bold: bool = False):
    """기본 글자 크기의 factor배로 표시하고, 배율 변경 시에도 비율을 유지한다."""
    _scaled_widgets.append((weakref.ref(widget), factor, bold))
    _apply_scaled(widget, factor, bold)
    return widget
