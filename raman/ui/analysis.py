"""분석 구간 정의(온도 쌍, 채널, 수식)와 편집 패널.

라이브 스펙트럼, 측정값 패널, 맵 레이어, 데이터 탭이 같은 정의를 공유한다.
계산은 raman.analysis.spectral.compute_values가 한다 (RTsetup 계산식과 같음).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QFormLayout, QHeaderView,
                             QLineEdit, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..analysis.spectral import CHANNEL_MODES
from . import theme
from .widgets import button, combo, dspin, hbox, label

MODE_KEYS = list(CHANNEL_MODES)


@dataclass
class Definition:
    kind: str                     # "temp" | "channel" | "formula"
    name: str
    center: float = 520.7
    width: float = 20.0
    color: str = "#4fc3f7"
    mode: str = "integrate"       # 채널 방식
    bg: list = field(default_factory=lambda: [25.0, 50.0])   # 온도: 배경 구간 (중심, 폭)
    c_factor: float = 1.0         # 온도: 보정 계수 C
    expr: str = ""                # 수식: '{채널 이름}' 사칙연산
    uid: int = 0

    @property
    def unit(self):
        return {"temp": "℃", "channel": "a.u.", "formula": ""}[self.kind]

    @property
    def kind_label(self):
        return {"temp": "온도 쌍", "channel": "채널", "formula": "수식"}[self.kind]

    def detail(self):
        if self.kind == "temp":
            return f"배경 {self.bg[0]:g}±{self.bg[1] / 2:g} · C {self.c_factor:g}"
        if self.kind == "channel":
            return CHANNEL_MODES.get(self.mode, self.mode)
        return self.expr

    def item(self):
        d = asdict(self)
        d.pop("color", None)
        return d


class AnalysisDefs(QObject):
    changed = pyqtSignal()           # 항목 추가/삭제/이름·방식 변경
    geometry_changed = pyqtSignal()  # 중심·폭만 바뀜

    def __init__(self):
        super().__init__()
        self.items = []
        self._next = 1
        self.add("temp", "T1 (Si)", 520.7, 20.0)
        self.add("channel", "Si 520", 520.7, 14.0)

    def add(self, kind, name=None, center=520.7, width=20.0, **kw):
        n_kind = sum(1 for d in self.items if d.kind == kind) + 1
        if name is None:
            name = {"temp": f"T{n_kind}", "channel": f"채널 {n_kind}", "formula": f"수식 {n_kind}"}[kind]
        color = theme.SERIES_COLORS[(self._next - 1) % len(theme.SERIES_COLORS)]
        d = Definition(kind, name, center, width, color, uid=self._next, **kw)
        self._next += 1
        self.items.append(d)
        self.changed.emit()
        return d

    def remove(self, uid):
        self.items = [d for d in self.items if d.uid != uid]
        self.changed.emit()

    def by_uid(self, uid):
        for d in self.items:
            if d.uid == uid:
                return d
        return None

    def as_items(self):
        return [d.item() for d in self.items]

    # 저장 ------------------------------------------------------------
    def to_list(self):
        return [asdict(d) for d in self.items]

    def load_list(self, data):
        try:
            items = [Definition(**{k: v for k, v in d.items() if k in Definition.__dataclass_fields__})
                     for d in data]
        except TypeError:
            return
        if items:
            self.items = items
            self._next = max(d.uid for d in items) + 1
            self.changed.emit()


class ItemDialog(QDialog):
    """분석 항목 하나의 세부 설정 (방식, 배경 구간, C, 수식)."""

    def __init__(self, parent, d: Definition, names):
        super().__init__(parent)
        self.setWindowTitle(f"{d.kind_label} 설정")
        self.d = d
        f = QFormLayout()
        self.name = QLineEdit(d.name)
        f.addRow("이름", self.name)
        if d.kind != "formula":
            self.center = dspin(d.center, -5000, 5000, 2, 1.0, " cm⁻¹")
            self.width = dspin(d.width, 0.5, 2000, 2, 1.0, " cm⁻¹")
            f.addRow("중심" + (" (Stokes, anti-Stokes는 −중심)" if d.kind == "temp" else ""), self.center)
            f.addRow("폭", self.width)
        if d.kind == "channel":
            self.mode = combo([CHANNEL_MODES[k] for k in MODE_KEYS], MODE_KEYS.index(d.mode)
                              if d.mode in MODE_KEYS else 0)
            f.addRow("방식", self.mode)
        if d.kind == "temp":
            self.bg_c = dspin(d.bg[0], -5000, 5000, 1, 1.0, " cm⁻¹")
            self.bg_w = dspin(d.bg[1], 1, 2000, 1, 1.0, " cm⁻¹")
            self.cf = dspin(d.c_factor, 0.001, 1000, 4, 0.01)
            f.addRow("배경 구간 중심", self.bg_c)
            f.addRow("배경 구간 폭", self.bg_w)
            f.addRow("보정 계수 C", self.cf)
        if d.kind == "formula":
            self.expr = QLineEdit(d.expr)
            self.expr.setPlaceholderText("{Si 520} / {960 밴드}")
            f.addRow("식", self.expr)
            f.addRow(label("채널·온도는 {이름}으로 씁니다. 사용 가능: " + ", ".join(f"{{{n}}}" for n in names)
                           + "\n+ − × ÷ **, abs sqrt log log10 exp min max", "hint", wrap=True))
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(self._ok)
        box.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(f)
        lay.addWidget(box)

    def _ok(self):
        d = self.d
        d.name = self.name.text().strip() or d.name
        if d.kind != "formula":
            d.center, d.width = self.center.value(), self.width.value()
        if d.kind == "channel":
            d.mode = MODE_KEYS[self.mode.currentIndex()]
        if d.kind == "temp":
            d.bg = [self.bg_c.value(), self.bg_w.value()]
            d.c_factor = self.cf.value()
        if d.kind == "formula":
            d.expr = self.expr.text()
        self.accept()


class AnalysisDefsPanel(QWidget):
    COLS = ["이름", "종류", "중심 (cm⁻¹)", "폭", "세부"]

    def __init__(self, defs: AnalysisDefs):
        super().__init__()
        self.defs = defs
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, len(self.COLS)):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.cellDoubleClicked.connect(lambda r, _c: self._edit_row(r))

        add_temp = button("+ 온도 쌍", tooltip="Stokes / anti-Stokes 구간 한 쌍으로 온도를 계산합니다.")
        add_ch = button("+ 채널", tooltip="한 구간의 적분·최대값·피크 위치·무게중심")
        add_formula = button("+ 수식", tooltip="채널·온도 값을 조합한 계산식 (예: {A} / {B})")
        edit = button("세부…")
        remove = button("삭제")
        add_temp.clicked.connect(lambda: self.defs.add("temp"))
        add_ch.clicked.connect(lambda: self.defs.add("channel", center=960.0, width=40.0))
        add_formula.clicked.connect(self._add_formula)
        edit.clicked.connect(lambda: self._edit_row(self.table.currentRow()))
        remove.clicked.connect(self._remove_selected)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(label("분석 구간"))
        lay.addWidget(label("스펙트럼의 색 영역을 끌거나 표에서 숫자를 고칩니다. 줄을 두 번 누르면 "
                            "방식·배경 구간·보정 계수·수식을 바꿉니다.", "hint", wrap=True))
        lay.addWidget(self.table, 1)
        lay.addLayout(hbox(add_temp, add_ch, add_formula, None, edit, remove))
        self.defs.changed.connect(self.refresh)
        self.defs.geometry_changed.connect(self.refresh)
        self.refresh()

    def _add_formula(self):
        d = self.defs.add("formula")
        self._edit(d)

    def _edit_row(self, r):
        if r < 0 or r >= len(self.defs.items):
            return
        self._edit(self.defs.items[r])

    def _edit(self, d):
        names = [x.name for x in self.defs.items if x.kind != "formula"]
        if ItemDialog(self, d, names).exec():
            self.defs.changed.emit()

    def refresh(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.defs.items))
        for r, d in enumerate(self.defs.items):
            vals = [d.name, d.kind_label,
                    "" if d.kind == "formula" else f"{d.center:.1f}",
                    "" if d.kind == "formula" else f"{d.width:.1f}", d.detail()]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setData(Qt.ItemDataRole.UserRole, d.uid)
                if c in (1, 4) or (d.kind == "formula" and c in (2, 3)):
                    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if c == 0:
                    it.setForeground(QColor(d.color))
                self.table.setItem(r, c, it)
        self.table.blockSignals(False)

    def _on_item_changed(self, item):
        d = self.defs.by_uid(item.data(Qt.ItemDataRole.UserRole))
        if d is None:
            return
        col = item.column()
        try:
            if col == 0:
                d.name = item.text().strip() or d.name
                self.defs.changed.emit()
                return
            if col == 2:
                d.center = float(item.text())
            elif col == 3:
                d.width = max(0.5, float(item.text()))
        except ValueError:
            pass
        self.defs.geometry_changed.emit()

    def _remove_selected(self):
        rows = sorted({i.row() for i in self.table.selectedItems()})
        uids = [self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) for r in rows]
        for uid in uids:
            self.defs.remove(uid)
