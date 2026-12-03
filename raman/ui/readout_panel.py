"""측정값 디스플레이 (작은 도킹 패널) + 추세 그래프 (별도 도킹 패널).

기존 설정 패널 안의 온도 결과와 '실시간 온도 로그' 탭을 여기로 모은다.
측정값은 한 줄에 하나씩 작게 보여 주고, 추세 그래프는 버튼을 눌렀을 때만 따로 연다.
"""

import time
from collections import deque

import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QFrame, QGridLayout, QLabel, QScrollArea, QSizePolicy,
                             QVBoxLayout, QWidget)

from . import theme
from .widgets import button, hbox, label, make_plot


class ReadoutPanel(QWidget):
    trend_toggled = pyqtSignal(bool)  # 메인 창이 추세 그래프 패널을 열고 닫는다

    def __init__(self, defs):
        super().__init__()
        self.defs = defs
        self.rows = {}   # uid -> (체크박스, 값 라벨)
        self.logging = False
        self.log_t0 = None
        self.history = {}
        self.trend_shown = {}  # uid -> 추세 그래프 표시 여부 (기록은 항상 전부 한다)

        # 값 목록: [✓] ■ 이름 ........ 값 단위 -----------------------------
        self.grid = QGridLayout()
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(6)
        self.grid.setVerticalSpacing(2)
        self.grid.setColumnStretch(1, 1)

        self.btn_log = button("● 기록", checkable=True,
                              tooltip="측정값을 시간에 따라 기록합니다 (기존 '실시간 온도 로그' 탭).")
        self.btn_log.toggled.connect(self._toggle_log)
        self.btn_trend = button("추세 »", checkable=True,
                                tooltip="추세 그래프를 엽니다. 각 줄의 체크박스로 그래프에 그릴 항목을 고릅니다.")
        self.btn_trend.toggled.connect(self._on_trend_button)
        btn_csv = button("CSV")
        btn_csv.setToolTip("기록한 값을 CSV로 저장")
        btn_csv.clicked.connect(self.save_csv)
        self.lbl_log = label("기록 안 함", "muted")

        # 값 목록은 스크롤 영역 안에 둔다. 패널을 줄이면 목록이 스크롤되고,
        # 늘리면 항목이 많을 때 더 많이 보인다. (경계선으로 높이 조절 가능)
        rows_host = QWidget()
        rows_lay = QVBoxLayout(rows_host)
        rows_lay.setContentsMargins(0, 0, 0, 0)
        rows_lay.addLayout(self.grid)
        rows_lay.addStretch(1)
        self.rows_scroll = QScrollArea()
        self.rows_scroll.setWidgetResizable(True)
        self.rows_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.rows_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.rows_scroll.setWidget(rows_host)
        self.rows_scroll.setMinimumHeight(24)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(4)
        lay.addWidget(self.rows_scroll, 1)
        lay.addLayout(hbox(self.btn_log, self.btn_trend, btn_csv, spacing=4))
        lay.addWidget(self.lbl_log)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

        # 추세 그래프 (별도 패널에 들어간다) -------------------------------
        # 강도(a.u.)는 왼쪽 축, 온도(℃)는 오른쪽 축. 크기가 수십 배 달라도 둘 다 보이게 한다.
        self.trend = make_plot("강도 (a.u.)", "시간 (s)")
        self.legend = self.trend.addLegend(offset=(10, 5))
        pi = self.trend.getPlotItem()
        self.temp_vb = pg.ViewBox()
        pi.showAxis("right")
        pi.getAxis("right").setLabel("온도 (℃)")
        pi.scene().addItem(self.temp_vb)
        pi.getAxis("right").linkToView(self.temp_vb)
        self.temp_vb.setXLink(pi)
        pi.vb.sigResized.connect(self._sync_temp_vb)
        self.trend.setMinimumHeight(120)
        self.trend_curves = {}

        defs.changed.connect(self.rebuild)
        self.rebuild()

    # ---------------------------------------------------------------- 목록
    def rebuild(self):
        while self.grid.count():
            it = self.grid.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.rows.clear()
        self.trend.clear()
        for c in list(self.temp_vb.addedItems):
            self.temp_vb.removeItem(c)
        self.legend.clear()
        self.trend_curves.clear()

        for r, d in enumerate(self.defs.items):
            shown = self.trend_shown.setdefault(d.uid, True)
            chk = QCheckBox()
            chk.setChecked(shown)
            chk.setToolTip("추세 그래프에 표시")
            chk.toggled.connect(lambda on, uid=d.uid: self._set_shown(uid, on))
            name = QLabel(f"<span style='color:{d.color}'>■</span> {d.name}")
            name.setToolTip(f"{d.kind_label} · 중심 {d.center:.1f} cm⁻¹, 폭 {d.width:.1f}")
            value = theme.scaled(QLabel("--"), 1.2, bold=True)
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            value.setMinimumWidth(60)
            unit = label(d.unit, "muted")
            self.grid.addWidget(chk, r, 0)
            self.grid.addWidget(name, r, 1)
            self.grid.addWidget(value, r, 2)
            self.grid.addWidget(unit, r, 3)
            self.rows[d.uid] = (chk, value, 1 if d.kind == "temp" else 0)

            curve = pg.PlotDataItem(pen=pg.mkPen(d.color, width=1.5))
            if d.kind == "temp":
                self.temp_vb.addItem(curve)
            else:
                self.trend.getPlotItem().addItem(curve)
            self.legend.addItem(curve, f"{d.name} ({d.unit})")
            curve.setVisible(shown)
            self.trend_curves[d.uid] = curve
            self.history.setdefault(d.uid, (deque(maxlen=3000), deque(maxlen=3000)))
        self._refresh_curves()
        self._update_axes()

    def update_values(self, values):
        now = time.monotonic()
        for uid, v in values.items():
            row = self.rows.get(uid)
            if row is not None:
                _chk, lbl, decimals = row
                lbl.setText("--" if v is None else f"{v:,.{decimals}f}")
            if self.logging and v is not None:
                ts, vs = self.history[uid]
                ts.append(now - self.log_t0)
                vs.append(v)
                if self.trend.isVisible() and self.trend_shown.get(uid, True):
                    self.trend_curves[uid].setData(list(ts), list(vs))
        if self.logging:
            n = max((len(self.history[uid][0]) for uid in self.rows), default=0)
            self.lbl_log.setText(f"기록 중 · {n}점")

    # ---------------------------------------------------------------- 추세 그래프
    def _set_shown(self, uid, on):
        """추세 그래프에서 한 항목을 켜고 끈다. 꺼도 기록은 계속하므로 다시 켜면 전체가 보인다."""
        self.trend_shown[uid] = on
        curve = self.trend_curves.get(uid)
        if curve is not None:
            curve.setVisible(on)
            if on:
                ts, vs = self.history[uid]
                curve.setData(list(ts), list(vs))
        self.trend.getPlotItem().enableAutoRange()
        self.temp_vb.enableAutoRange()
        self._update_axes()

    def _update_axes(self):
        """켜진 항목이 없는 쪽 축은 숨긴다."""
        kinds = {d.uid: d.kind for d in self.defs.items}
        on = [kinds.get(uid) for uid, v in self.trend_shown.items() if v and uid in kinds]
        pi = self.trend.getPlotItem()
        pi.getAxis("left").setVisible("channel" in on)
        pi.getAxis("right").setVisible("temp" in on)

    def _sync_temp_vb(self):
        self.temp_vb.setGeometry(self.trend.getPlotItem().vb.sceneBoundingRect())
        self.temp_vb.linkedViewChanged(self.trend.getPlotItem().vb, self.temp_vb.XAxis)

    def _on_trend_button(self, on):
        self.btn_trend.setText("추세 «" if on else "추세 »")
        if on:
            self._refresh_curves()
        self.trend_toggled.emit(on)

    def set_trend_checked(self, on):
        """추세 패널을 창의 X로 닫았을 때 버튼 상태를 맞춘다."""
        if self.btn_trend.isChecked() != on:
            self.btn_trend.blockSignals(True)
            self.btn_trend.setChecked(on)
            self.btn_trend.setText("추세 «" if on else "추세 »")
            self.btn_trend.blockSignals(False)
            if on:
                self._refresh_curves()

    def _refresh_curves(self):
        for uid, curve in self.trend_curves.items():
            ts, vs = self.history[uid]
            curve.setData(list(ts), list(vs))

    # ---------------------------------------------------------------- 기록
    def save_csv(self):
        import csv
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        uids = [d.uid for d in self.defs.items if d.uid in self.history and self.history[d.uid][0]]
        if not uids:
            QMessageBox.information(self, "CSV 저장", "기록한 값이 없습니다. '● 기록'으로 먼저 기록하세요.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "측정값 기록 저장", "readout_log.csv", "CSV (*.csv)")
        if not path:
            return
        names = {d.uid: f"{d.name} ({d.unit})" if d.unit else d.name for d in self.defs.items}
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["시간 (s)"] + [names[u] for u in uids])
            # 항목마다 기록 시각이 같다 (한 프레임에서 함께 계산). 가장 긴 기록 기준으로 맞춘다.
            n = max(len(self.history[u][0]) for u in uids)
            base = max(uids, key=lambda u: len(self.history[u][0]))
            for i in range(n):
                row = [f"{self.history[base][0][i]:.3f}"]
                for u in uids:
                    vs = self.history[u][1]
                    row.append(f"{vs[i]:.6g}" if i < len(vs) else "")
                w.writerow(row)

    def _toggle_log(self, on):
        self.logging = on
        self.btn_log.setText("■ 중지" if on else "● 기록")
        if on:
            self.log_t0 = time.monotonic()
            for ts, vs in self.history.values():
                ts.clear()
                vs.clear()
            self.btn_trend.setChecked(True)
        else:
            self.lbl_log.setText("기록 멈춤")
