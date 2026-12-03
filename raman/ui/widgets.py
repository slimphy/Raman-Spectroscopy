"""여러 패널이 함께 쓰는 작은 위젯들."""

from collections import deque

import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox, QFrame,
                             QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
                             QSpinBox, QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from . import theme


def set_role(widget, role):
    widget.setProperty("role", role)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    return widget


def label(text, role=None, wrap=False):
    w = QLabel(text)
    if role:
        w.setProperty("role", role)
    if wrap:
        w.setWordWrap(True)
    return w


def button(text, role=None, tooltip=None, checkable=False):
    b = QPushButton(text)
    if role:
        b.setProperty("role", role)
    if tooltip:
        b.setToolTip(tooltip)
    b.setCheckable(checkable)
    return b


def not_yet(parent, feature):
    """시안 단계에서 아직 연결하지 않은 동작."""
    QMessageBox.information(
        parent, "UI 시안",
        f"'{feature}'\n\n화면 시안 단계라 실제 동작은 다음 단계에서 연결합니다.")


# ---------------------------------------------------------------- 입력 위젯
class _NoWheelMixin:
    """포커스가 없을 때는 마우스 휠로 값이 바뀌지 않게 한다.

    패널을 스크롤하다가 지나가는 입력칸의 값이 바뀌는 실수를 막는다.
    """

    def wheelEvent(self, event):  # noqa: N802 (Qt 이름)
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class DSpin(_NoWheelMixin, QDoubleSpinBox):
    pass


class ISpin(_NoWheelMixin, QSpinBox):
    pass


class Combo(_NoWheelMixin, QComboBox):
    pass


def dspin(value, lo, hi, decimals=3, step=1.0, suffix="", width=None, tooltip=None):
    w = DSpin()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    if suffix:
        w.setSuffix(suffix)
    w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    w.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    w.setAlignment(Qt.AlignmentFlag.AlignRight)
    w.setKeyboardTracking(False)
    if width:
        w.setMinimumWidth(width)
    if tooltip:
        w.setToolTip(tooltip)
    return w


def ispin(value, lo, hi, suffix="", width=None, tooltip=None):
    w = ISpin()
    w.setRange(lo, hi)
    w.setValue(value)
    if suffix:
        w.setSuffix(suffix)
    w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    w.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    w.setAlignment(Qt.AlignmentFlag.AlignRight)
    w.setKeyboardTracking(False)
    if width:
        w.setMinimumWidth(width)
    if tooltip:
        w.setToolTip(tooltip)
    return w


def combo(items, current=0, tooltip=None):
    w = Combo()
    w.addItems(items)
    w.setCurrentIndex(current)
    # 가장 긴 항목 길이만큼 넓어지지 않게 한다. 펼친 목록에서는 전체 글자가 보인다.
    w.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    w.setMinimumContentsLength(6)
    w.view().setMinimumWidth(w.view().sizeHintForColumn(0) + 24)
    w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    if tooltip:
        w.setToolTip(tooltip)
    return w


# ---------------------------------------------------------------- 레이아웃
class FitStack(QStackedWidget):
    """보이는 페이지 높이만큼만 자리를 차지하는 스택 (빈 공간이 남지 않게)."""

    def __init__(self):
        super().__init__()
        self.currentChanged.connect(self._fit)

    def addWidget(self, w):  # noqa: N802
        idx = super().addWidget(w)
        self._fit()
        return idx

    def _fit(self, *_):
        for i in range(self.count()):
            pol = QSizePolicy.Policy.Preferred if i == self.currentIndex() else QSizePolicy.Policy.Ignored
            self.widget(i).setSizePolicy(pol, pol)
        self.adjustSize()
        self.updateGeometry()


def compact(widget, min_width=56):
    """그리드 안 입력칸이 범위 문자열 길이만큼 넓어지지 않게 한다."""
    widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    widget.setMinimumWidth(min_width)
    return widget


class Section(QWidget):
    """제목을 눌러 접고 펼 수 있는 구역."""

    def __init__(self, title, collapsed=False, parent=None):
        super().__init__(parent)
        self._header = QToolButton()
        self._header.setObjectName("sectionHeader")
        self._header.setText(title)
        self._header.setCheckable(True)
        self._header.setChecked(not collapsed)
        self._header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._header.toggled.connect(self.set_open)

        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(6, 4, 2, 8)
        self.body_layout.setSpacing(5)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._header)
        lay.addWidget(self.body)
        self.set_open(not collapsed)

    def set_open(self, is_open):
        self._header.blockSignals(True)
        self._header.setChecked(is_open)
        self._header.blockSignals(False)
        self._header.setArrowType(Qt.ArrowType.DownArrow if is_open else Qt.ArrowType.RightArrow)
        self.body.setVisible(is_open)

    def add(self, widget):
        self.body_layout.addWidget(widget)
        return widget

    def add_layout(self, layout):
        self.body_layout.addLayout(layout)
        return layout


def scroll_column(*widgets, margins=(6, 4, 6, 6)):
    """세로로 쌓은 위젯 묶음. 공간이 모자랄 때만 스크롤이 생긴다."""
    inner = QWidget()
    lay = QVBoxLayout(inner)
    lay.setContentsMargins(*margins)
    lay.setSpacing(2)
    for w in widgets:
        lay.addWidget(w)
    lay.addStretch(1)
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(inner)
    area.setFrameShape(QFrame.Shape.NoFrame)
    return area, lay


def hbox(*items, spacing=4, margins=(0, 0, 0, 0)):
    lay = QHBoxLayout()
    lay.setSpacing(spacing)
    lay.setContentsMargins(*margins)
    for it in items:
        if it is None:
            lay.addStretch(1)
        elif isinstance(it, int):
            lay.addSpacing(it)
        elif isinstance(it, QWidget):
            lay.addWidget(it)
        else:
            lay.addLayout(it)
    return lay


# ---------------------------------------------------------------- 상태 표시
class LockBanner(QLabel):
    """잠긴 이유를 보여 준다. 이유가 없으면 숨는다."""

    def __init__(self):
        super().__init__()
        self.setProperty("role", "lock")
        self.setWordWrap(True)
        self.hide()

    def set_reason(self, reason):
        if reason:
            self.setText("🔒 " + reason)
            self.show()
        else:
            self.hide()


class StatusLight(QWidget):
    """● 점 + 이름. 상태: off / ok / busy / error."""

    COLORS = {"off": "#5f656d", "ok": theme.OK, "busy": theme.WARN, "error": theme.DANGER}

    def __init__(self, name):
        super().__init__()
        self._dot = QLabel("●")
        self._text = QLabel(name)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 0, 2, 0)
        lay.setSpacing(3)
        lay.addWidget(self._dot)
        lay.addWidget(self._text)
        self.set_state("off")

    def set_state(self, state, tooltip=None):
        self._dot.setStyleSheet(f"color: {self.COLORS.get(state, '#5f656d')};")
        if tooltip:
            self.setToolTip(tooltip)


class ApplyBar(QWidget):
    """값을 바꾸고 적용하지 않았으면 '변경됨 · 미적용'을 띄운다."""

    apply_requested = pyqtSignal()

    def __init__(self, text="적용"):
        super().__init__()
        self._pending = label("● 변경됨 · 미적용", "pending")
        self._btn = button(text, "primary")
        self._btn.clicked.connect(self._on_apply)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.addWidget(self._pending)
        lay.addStretch(1)
        lay.addWidget(self._btn)
        self._suspend = False
        self.mark_clean()

    def watch(self, *widgets):
        for w in widgets:
            for sig in ("valueChanged", "currentIndexChanged", "toggled", "textChanged"):
                if hasattr(w, sig):
                    getattr(w, sig).connect(self.mark_dirty)
                    break

    def mark_dirty(self, *_):
        if self._suspend:
            return
        self._pending.show()
        self._btn.setEnabled(True)

    def mark_clean(self):
        self._pending.hide()
        self._btn.setEnabled(False)

    def _on_apply(self):
        self.apply_requested.emit()
        self.mark_clean()


class ValueTile(QFrame):
    """측정값 하나를 큰 숫자 + 짧은 추세선으로 보여 준다.

    제목 옆 체크박스는 아래 '추세 그래프'에 이 값을 그릴지 정한다.
    """

    trend_toggled = pyqtSignal(bool)

    def __init__(self, title, unit, color, decimals=1, history=120, trend_on=True):
        super().__init__()
        self.setObjectName("tile")
        self.decimals = decimals
        self.unit = unit
        self._hist = deque(maxlen=history)

        self._title = QLabel(f"<span style='color:{color}'>■</span> {title}")
        self._title.setProperty("role", "muted")
        self._value = theme.scaled(QLabel("--"), 2.1, bold=True)
        self._unit = QLabel(unit)
        self._unit.setProperty("role", "muted")
        self._value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._spark = pg.PlotWidget()
        self._spark.setBackground(None)
        self._spark.hideAxis("left")
        self._spark.hideAxis("bottom")
        self._spark.setMouseEnabled(False, False)
        self._spark.setMenuEnabled(False)
        self._spark.hideButtons()
        self._spark.setFixedHeight(26)
        self._spark.getPlotItem().setContentsMargins(0, 0, 0, 0)
        self._curve = self._spark.plot(pen=pg.mkPen(color, width=1.5))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(0)
        self.chk_trend = QCheckBox()
        self.chk_trend.setChecked(trend_on)
        self.chk_trend.setToolTip("추세 그래프에 표시")
        self.chk_trend.toggled.connect(self.trend_toggled)
        lay.addLayout(hbox(self.chk_trend, self._title, None, spacing=2))
        lay.addLayout(hbox(self._value, self._unit, spacing=4))
        lay.addWidget(self._spark)
        self.setMinimumWidth(150)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def push(self, value):
        if value is None:
            self._value.setText("--")
            return
        self._value.setText(f"{value:,.{self.decimals}f}")
        self._hist.append(value)
        self._curve.setData(list(self._hist))

    def clear(self):
        self._hist.clear()
        self._curve.setData([])
        self._value.setText("--")


def make_plot(left=None, bottom=None):
    w = pg.PlotWidget()
    w.setBackground(theme.PLOT_BG)
    w.showGrid(x=True, y=True, alpha=0.18)
    if left:
        w.setLabel("left", left)
    if bottom:
        w.setLabel("bottom", bottom)
    return w


def check(text, checked=False, tooltip=None):
    c = QCheckBox(text)
    c.setChecked(checked)
    if tooltip:
        c.setToolTip(tooltip)
    return c


def hline():
    f = QFrame()
    f.setFrameShape(QFrame.Shape.HLine)
    f.setStyleSheet(f"color: {theme.BORDER};")
    return f


def vline():
    f = QFrame()
    f.setFrameShape(QFrame.Shape.VLine)
    f.setStyleSheet(f"color: {theme.BORDER};")
    return f


def card(layout=None):
    f = QFrame()
    f.setObjectName("card")
    if layout is not None:
        f.setLayout(layout)
    return f


__all__ = [n for n in dir() if not n.startswith("_")]
