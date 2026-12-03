"""보정면 만들기: 기준점 배치 → 점마다 Z 스윕으로 표면 찾기 → 면 맞추기 → 맵핑에 적용/저장.

기존 Z-Corrected Mapping 탭의 기준점·자동 초점·보정면 기능을 옮겼다.
초점 판정은 맵핑 탭의 '표면 찾기' 규칙(불투명=최대 신호, 투명=신호 상승 지점)을 그대로 쓴다.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QAbstractItemView, QDialog, QFileDialog, QFormLayout, QHeaderView, QMessageBox,
                             QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..acquisition.zsurface import (ZC_MODEL_BOWING, ZC_MODEL_PLANE, ZC_MODEL_QUAD, ZSurfaceModel,
                                    zc_load_surface_plane, zc_save_surface_plane)
from . import theme
from .mapping_tab import FocusWorker
from .widgets import button, check, combo, dspin, hbox, ispin, label, make_plot

MODELS = [(ZC_MODEL_QUAD, "2차면 (6점 이상)"), (ZC_MODEL_BOWING, "등방 휨 (5점 이상)"), (ZC_MODEL_PLANE, "평면 (3점 이상)")]


class SurfaceDialog(QDialog):
    COLS = ["P", "X (µm)", "Y (µm)", "표면 Z", "대비", "상태", "잔차"]

    def __init__(self, tab):
        super().__init__(tab)
        self.tab = tab
        self.dm = tab.dm
        self.setWindowTitle("보정면 만들기 — 기준점 · 자동 초점")
        self.resize(980, 620)
        self.points = []     # dict(x, y, z, contrast, ok, use, reason)
        self.model = None
        self.worker = None

        self.grid_n = ispin(5, 2, 9, tooltip="스캔 영역 안에 n×n 격자로 기준점을 놓습니다.")
        self.grid_n.setPrefix("n = ")
        self.grid_n.setMinimumWidth(70)
        self.margin = dspin(5.0, 0, 45, 0, 1, " %", tooltip="영역 가장자리에서 띄울 거리")
        b_place = button("격자 배치")
        b_place.clicked.connect(self._place)
        b_add = button("현재 위치 추가")
        b_add.clicked.connect(self._add_here)
        self.start_z = dspin(0.0, -1000, 1000, 3, 0.1, " µm", tooltip="첫 기준점 스윕의 중심 Z")
        self.start_z.setMinimumWidth(110)
        b_cz = button("현재 Z")
        b_cz.clicked.connect(lambda: self.start_z.setValue(self.dm.pos[2]))
        self.zs = [dspin(v, -1000, 1000, 3, 0.5) for v in (-10.0, 10.0)]
        self.zstep = dspin(0.5, 0.01, 50, 3, 0.1)
        for w_ in (*self.zs, self.zstep):
            w_.setMinimumWidth(80)
        self.track = check("직전 점의 표면을 다음 점 스윕 중심으로", True)
        self.btn_run = button("▶ 측정", "primary")
        self.btn_run.clicked.connect(self._run)
        self.model_combo = combo([m[1] for m in MODELS])
        b_fit = button("면 맞추기")
        b_fit.clicked.connect(self._fit)
        f = QFormLayout()
        f.setHorizontalSpacing(8)
        f.addRow("배치", hbox(self.grid_n, label("여백", "muted"), self.margin, b_place, b_add))
        f.addRow("시작 중심 Z", hbox(self.start_z, b_cz, None))
        f.addRow("Z 범위 (중심 대비)", hbox(self.zs[0], label("~"), self.zs[1], label("간격"), self.zstep))
        f.addRow("", self.track)
        f.addRow("", hbox(self.btn_run, None, label("모델", "muted"), self.model_combo, b_fit))

        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self._use_changed)
        self.table.currentCellChanged.connect(lambda r, *_: self._show_curve(r))
        self.desc = label("기준점을 배치하고 ▶ 측정을 누르세요. '사용'을 끈 점은 면 맞추기에서 뺍니다.", "hint", wrap=True)

        self.curve_plot = make_plot("표면 신호", "Z (µm)")
        self.curve = self.curve_plot.plot(pen=pg.mkPen(theme.ACCENT), symbol="o", symbolSize=4,
                                          symbolBrush=theme.ACCENT, symbolPen=None)
        self.curve_line = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.WARN, width=2))
        self.curve_plot.addItem(self.curve_line)
        self.map_plot = make_plot("Y (µm)", "X (µm)")
        self.map_plot.setAspectLocked(True)
        self.scatter = pg.ScatterPlotItem(size=12)
        self.map_plot.addItem(self.scatter)
        self.surf_img = pg.ImageItem(axisOrder="row-major")
        self.surf_img.setZValue(-10)
        self.map_plot.addItem(self.surf_img)
        self.curves = {}

        b_save = button("파일로 저장…")
        b_save.clicked.connect(self._save)
        b_load = button("파일에서…")
        b_load.clicked.connect(self._load)
        b_apply = button("맵핑에 적용", "primary")
        b_apply.clicked.connect(self._apply)
        b_close = button("닫기")
        b_close.clicked.connect(self.close)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addLayout(f)
        ll.addWidget(self.table, 1)
        ll.addWidget(self.desc)
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.map_plot)
        right.addWidget(self.curve_plot)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([560, 420])
        lay = QVBoxLayout(self)
        lay.addWidget(split, 1)
        lay.addLayout(hbox(b_save, b_load, None, b_apply, b_close))
        self.start_z.setValue(self.dm.pos[2])
        self._place()

    # ---------------------------------------------------------------- 배치
    def _place(self):
        t = self.tab
        x0, x1 = t.x_start.value(), t.x_end.value()
        y0, y1 = t.y_start.value(), t.y_end.value()
        m = self.margin.value() / 100.0
        n = self.grid_n.value()
        xs = np.linspace(x0 + (x1 - x0) * m, x1 - (x1 - x0) * m, n)
        ys = np.linspace(y0 + (y1 - y0) * m, y1 - (y1 - y0) * m, n)
        self.points = []
        for j, y in enumerate(ys):
            row = xs if j % 2 == 0 else xs[::-1]   # ㄹ자 순서로 이동 거리를 줄인다
            for x in row:
                self.points.append({"x": float(x), "y": float(y), "z": np.nan, "contrast": np.nan,
                                    "ok": False, "use": True, "reason": "미측정"})
        self.model = None
        self._refresh()

    def _add_here(self):
        x, y, _ = self.dm.pos
        self.points.append({"x": x, "y": y, "z": np.nan, "contrast": np.nan, "ok": False, "use": True,
                            "reason": "미측정"})
        self._refresh()

    def _refresh(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.points))
        res = self.model.residuals if (self.model is not None and self.model.residuals is not None) else None
        used = [i for i, p in enumerate(self.points) if p["use"] and p["ok"]]
        for r, p in enumerate(self.points):
            rv = ""
            if res is not None and r in used and used.index(r) < len(res):
                rv = f"{res[used.index(r)]:+.3f}"
            vals = [str(r + 1), f"{p['x']:.2f}", f"{p['y']:.2f}",
                    "" if not np.isfinite(p["z"]) else f"{p['z']:.3f}",
                    "" if not np.isfinite(p["contrast"]) else f"{p['contrast']:.0%}",
                    "OK" if p["ok"] else p["reason"], rv]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if c == 0:
                    it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    it.setCheckState(Qt.CheckState.Checked if p["use"] else Qt.CheckState.Unchecked)
                    it.setToolTip("체크를 끄면 면 맞추기에서 뺍니다.")
                if c == 5 and not p["ok"] and p["reason"] != "미측정":
                    it.setForeground(pg.mkColor(theme.WARN))
                self.table.setItem(r, c, it)
        self.table.blockSignals(False)
        brushes = [pg.mkBrush(theme.OK if p["ok"] else (theme.WARN if p["reason"] != "미측정" else theme.MUTED))
                   for p in self.points]
        self.scatter.setData([p["x"] for p in self.points], [p["y"] for p in self.points], brush=brushes)

    def _use_changed(self, item):
        if item.column() == 0 and item.row() < len(self.points):
            self.points[item.row()]["use"] = item.checkState() == Qt.CheckState.Checked

    # ---------------------------------------------------------------- 측정
    def _run(self):
        if self.worker is not None:
            self.worker.stop()
            return
        if not (self.dm.cam_connected and self.dm.stage_connected):
            QMessageBox.warning(self, "기준점", "카메라와 스테이지를 먼저 연결하세요.")
            return
        if not self.points:
            return
        self._was_live = self.dm.live_running
        try:
            engine = self.tab.focus_engine((self.zs[0].value(), self.zs[1].value(), self.zstep.value()))
            self.dm.begin_scan()
        except Exception as exc:
            self.dm.end_scan()
            QMessageBox.warning(self, "기준점", str(exc))
            return
        self.worker = FocusWorker(engine, [(p["x"], p["y"]) for p in self.points], self.start_z.value(),
                                  self.track.isChecked())
        self.worker.point.connect(self._on_point)
        self.worker.ended.connect(self._done)
        self.btn_run.setText("■ 중지")
        self.worker.start()

    def _on_point(self, i, x, y, z, res):
        p = self.points[i]
        p.update(z=float(res["surface_z"]) if res["surface_ok"] else np.nan, contrast=float(res["contrast"]),
                 ok=bool(res["surface_ok"]), reason=res["surface_reason"] or "OK")
        self.curves[i] = (np.asarray(z), np.asarray(res["signal"]), p["z"])
        self._refresh()
        self.table.selectRow(i)
        self._show_curve(i)

    def _done(self, err):
        self.worker = None
        self.dm.end_scan()
        self.btn_run.setText("▶ 측정")
        if err:
            QMessageBox.warning(self, "기준점", err.split("\n\n")[0])
        if getattr(self, "_was_live", False):
            self.dm.start_live()
        n_ok = sum(p["ok"] for p in self.points)
        self.desc.setText(f"표면을 찾은 점 {n_ok}/{len(self.points)}. 못 찾은 점은 범위·규칙을 확인하세요.")

    def _show_curve(self, r):
        c = self.curves.get(r)
        if c is None:
            self.curve.setData([], [])
            self.curve_line.hide()
            return
        z, s, zf = c
        self.curve.setData(z, s)
        self.curve_line.setVisible(bool(np.isfinite(zf)))
        if np.isfinite(zf):
            self.curve_line.setPos(zf)

    # ---------------------------------------------------------------- 면
    def _fit(self):
        pts = [p for p in self.points if p["use"] and p["ok"]]
        if len(pts) < 3:
            QMessageBox.information(self, "면 맞추기", "표면을 찾은 점이 3개 이상 필요합니다.")
            return
        m = ZSurfaceModel(MODELS[self.model_combo.currentIndex()][0])
        m.fit([p["x"] for p in pts], [p["y"] for p in pts], [p["z"] for p in pts])
        self.model = m
        self.desc.setText(m.describe())
        t = self.tab
        xs = np.linspace(t.x_start.value(), t.x_end.value(), 60)
        ys = np.linspace(t.y_start.value(), t.y_end.value(), 60)
        xx, yy = np.meshgrid(xs, ys)
        zz = m.evaluate(xx.ravel(), yy.ravel()).reshape(xx.shape)
        self.surf_img.setImage(zz, autoLevels=True)
        self.surf_img.setColorMap(pg.colormap.get("viridis"))
        from PyQt6.QtCore import QRectF
        self.surf_img.setRect(QRectF(xs[0], ys[0], xs[-1] - xs[0], ys[-1] - ys[0]))
        self._refresh()

    def _save(self):
        if self.model is None:
            QMessageBox.information(self, "저장", "먼저 면을 맞추세요.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "보정면 저장", "surface.json", "보정면 (*.json)")
        if path:
            zc_save_surface_plane(path, self.model, {"points": [{k: (None if isinstance(v, float) and not np.isfinite(v)
                                                                     else v) for k, v in p.items()}
                                                                for p in self.points],
                                                     "rule": self.tab.rule_box.rule()})

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, "보정면 불러오기", "", "보정면 (*.json *.csv)")
        if not path:
            return
        try:
            self.model, payload = zc_load_surface_plane(path)
            pts = (payload.get("meta") or {}).get("points") if isinstance(payload, dict) else None
            if pts:
                self.points = [{**p, "z": np.nan if p.get("z") is None else p["z"],
                                "contrast": np.nan if p.get("contrast") is None else p["contrast"]} for p in pts]
            self.desc.setText(self.model.describe())
            self._refresh()
        except Exception as exc:
            QMessageBox.warning(self, "불러오기", str(exc))

    def _apply(self):
        if self.model is None:
            QMessageBox.information(self, "적용", "먼저 면을 맞추세요.")
            return
        self.tab.set_surface(self.model.to_dict())
        self.tab.z_ref.setCurrentIndex(1)
        self.tab.log.emit("보정면을 맵핑에 적용했습니다.")
        self.accept()

    def closeEvent(self, ev):  # noqa: N802
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(5000)
        super().closeEvent(ev)
