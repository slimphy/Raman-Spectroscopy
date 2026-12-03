"""라이브 탭: 카메라 영상 + 1D 스펙트럼 + 분석 구간 (기존 2D Live View·1D Spectrum 탭 통합)."""

from collections import deque

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QFileDialog, QMenu, QSplitter, QToolButton, QVBoxLayout, QWidget

from ..analysis.spectral import preprocess
from . import theme
from .analysis import AnalysisDefsPanel
from .widgets import button, check, combo, hbox, label, make_plot, set_role, vline


class LiveTab(QWidget):
    processed = pyqtSignal(object, object)   # (파수축, 처리한 스펙트럼) → 측정값 계산
    pixel_picked = pyqtSignal(float)         # 보정 모드에서 더블클릭한 픽셀 (피크 꼭대기로 맞춤)

    PICK_SNAP_PX = 6   # 더블클릭 위치에서 이 범위 안의 최대값으로 맞춘다

    def __init__(self, dm, defs):
        super().__init__()
        self.dm = dm
        self.defs = defs
        self._regions = {}
        self.accum = 1
        self._buf = deque(maxlen=1)
        self.peaknet = None
        self.current = None   # (x, y)
        self._pick_mode = False
        self._pick_lines = []

        self.lbl_state = label("● 정지 (F5로 시작)", "muted")
        self.btn_proc = QToolButton()
        self.btn_proc.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_proc.setToolTip("라이브 스펙트럼 전처리 (표시·측정값용, 맵핑 원본 저장에는 영향 없음)")
        menu = QMenu(self.btn_proc)
        self.chk_gauss = menu.addAction("Gaussian 평활")
        self.chk_als = menu.addAction("ALS 배경 제거")
        self.chk_ml = menu.addAction("PeakNet 피크 표시")
        for a in (self.chk_gauss, self.chk_als, self.chk_ml):
            a.setCheckable(True)
            a.toggled.connect(self._update_proc_label)
        self.chk_ml.toggled.connect(self._toggle_peaknet)
        self.btn_proc.setMenu(menu)
        self._update_proc_label()
        self.x_unit = combo(["Raman shift (cm⁻¹)", "픽셀"])
        self.x_unit.currentIndexChanged.connect(self._on_unit)
        self.chk_image = check("카메라 영상", True, tooltip="끄면 스펙트럼을 크게 봅니다.")
        self.chk_image.toggled.connect(lambda on: self.image_plot.setVisible(on))
        btn_save = button("스펙트럼 저장")
        btn_save.clicked.connect(self._save)
        self.btn_defs = button("분석 구간 »", checkable=True, tooltip="온도 쌍·채널·수식을 표로 편집합니다.")
        self.btn_defs.toggled.connect(self._toggle_defs)
        bar = hbox(self.lbl_state, None, self.btn_proc, self.x_unit, self.chk_image, vline(),
                   btn_save, self.btn_defs, spacing=8, margins=(4, 2, 4, 2))

        self.image_plot = make_plot()
        self.image_plot.invertY(True)
        self.image_plot.hideAxis("bottom")
        self.image_plot.setLabel("left", "행 (px)")
        self.image_plot.setMenuEnabled(False)
        self.image_plot.getPlotItem().vb.setDefaultPadding(0.0)
        self.img = pg.ImageItem(axisOrder="row-major")
        self.img.setColorMap(pg.colormap.get("inferno"))
        self.image_plot.addItem(self.img)

        self.spec_plot = make_plot("강도 (a.u.)", "Raman shift (cm⁻¹)")
        self.curve = self.spec_plot.plot(pen=pg.mkPen("#ffffff", width=1.2))
        self.peaks = pg.ScatterPlotItem(size=11, symbol="t", pen=pg.mkPen(theme.WARN, width=1.5),
                                        brush=pg.mkBrush(255, 183, 77, 160))
        self.spec_plot.addItem(self.peaks)
        self.cursor = pg.TextItem("", color=theme.ACCENT, anchor=(0, 1))
        self.spec_plot.addItem(self.cursor)
        self.spec_plot.scene().sigMouseClicked.connect(self._on_click)

        vsplit = QSplitter(Qt.Orientation.Vertical)
        vsplit.addWidget(self.image_plot)
        vsplit.addWidget(self.spec_plot)
        vsplit.setStretchFactor(1, 2)
        vsplit.setSizes([180, 380])
        self.defs_panel = AnalysisDefsPanel(defs)
        self.defs_panel.setMinimumWidth(320)
        self.defs_panel.hide()
        hsplit = QSplitter(Qt.Orientation.Horizontal)
        hsplit.addWidget(vsplit)
        hsplit.addWidget(self.defs_panel)
        hsplit.setStretchFactor(0, 1)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        lay.addLayout(bar)
        lay.addWidget(hsplit, 1)

        defs.changed.connect(self._rebuild_regions)
        defs.geometry_changed.connect(self._sync_regions)
        dm.live_frame.connect(self.show_frame)
        dm.live_state.connect(self.set_running)
        dm.calibration_changed.connect(self._on_calibration)
        self._rebuild_regions()
        self._on_calibration()

    # ---------------------------------------------------------------- 보정 픽셀 고르기
    def set_pick_mode(self, on):
        """보정 대화상자가 열려 있는 동안: 픽셀 축으로 보이고, 더블클릭하면 픽셀을 보낸다."""
        self._pick_mode = bool(on)
        self.x_unit.setEnabled(not on)
        if on:
            self.x_unit.setCurrentIndex(1)
            self.cursor.setText("더블클릭: 보정 점의 픽셀 넣기")
        else:
            self.cursor.setText("")
            self.set_pick_markers([])
            self._on_calibration()

    def set_pick_markers(self, pixels):
        for ln in self._pick_lines:
            self.spec_plot.removeItem(ln)
        self._pick_lines = []
        if not self._pick_mode:
            return
        for i, px in enumerate(pixels, start=1):
            ln = pg.InfiniteLine(px, angle=90, pen=pg.mkPen(theme.WARN, width=1, style=Qt.PenStyle.DashLine),
                                 label=f"점 {i}", labelOpts={"position": 0.95, "color": theme.WARN})
            self.spec_plot.addItem(ln)
            self._pick_lines.append(ln)

    def _snap_pixel(self, x_click):
        x, y = self.current
        k = int(np.clip(round(x_click), 0, y.size - 1))
        lo, hi = max(0, k - self.PICK_SNAP_PX), min(y.size, k + self.PICK_SNAP_PX + 1)
        k = lo + int(np.argmax(y[lo:hi]))
        if 0 < k < y.size - 1:   # 포물선 보간으로 서브픽셀 꼭대기
            a, b, c = y[k - 1], y[k], y[k + 1]
            d = a - 2 * b + c
            if d < 0:
                return k + float(np.clip(0.5 * (a - c) / d, -0.5, 0.5)), b
        return float(k), y[k]

    # ---------------------------------------------------------------- 상태
    def set_running(self, running):
        if running:
            self.lbl_state.setText("● 라이브 중")
            self.lbl_state.setStyleSheet(f"color: {theme.OK}; font-weight: bold;")
        else:
            self.lbl_state.setText("● 정지 (F5로 시작)")
            self.lbl_state.setStyleSheet("")
            set_role(self.lbl_state, "muted")

    def set_accum(self, n):
        self.accum = max(1, int(n))
        self._buf = deque(self._buf, maxlen=self.accum)

    def _update_proc_label(self, *_):
        n = sum(a.isChecked() for a in (self.chk_gauss, self.chk_als, self.chk_ml))
        self.btn_proc.setText(f"전처리 ({n})" if n else "전처리")

    def _on_calibration(self):
        cal = self.dm.calibrated
        self.x_unit.model().item(0).setEnabled(cal)
        self.x_unit.setCurrentIndex(1 if (self._pick_mode or not cal) else 0)
        self._on_unit(self.x_unit.currentIndex())

    def x_axis(self, n):
        if self.x_unit.currentIndex() == 1 or not self.dm.calibrated:
            return np.arange(n, dtype=float)
        return self.dm.waves(n)

    # ---------------------------------------------------------------- 프레임
    def show_frame(self, frame, spectrum):
        s = np.asarray(spectrum, dtype=float)
        if self._buf and self._buf[-1].shape != s.shape:
            self._buf.clear()
        self._buf.append(s)
        raw = np.mean(self._buf, axis=0) if len(self._buf) > 1 else s
        x = self.x_axis(raw.size)
        y = preprocess(raw, {"gaussian": self.chk_gauss.isChecked(), "als": self.chk_als.isChecked()})
        self.current = (x, y)
        if self.isVisible():
            self.curve.setData(x, y)
            if self.image_plot.isVisible():
                f = np.asarray(frame, dtype=np.float32)
                lo, hi = np.percentile(f, (1, 99.7))
                self.img.setImage(f, autoLevels=False, levels=(float(lo), float(max(hi, lo + 1))))
            if self.chk_ml.isChecked() and self.peaknet is not None and self.dm.calibrated:
                self._show_peaks(x, raw)
        # 측정값(온도·채널)은 항상 파수축 기준으로 계산한다.
        waves = self.dm.waves(y.size) if self.dm.calibrated else np.arange(y.size, dtype=float)
        self.processed.emit(waves, y)

    def _show_peaks(self, x, raw):
        try:
            res = self.peaknet.analyze(x, raw)
            px = np.array([p["center"] for p in res["peaks"]], dtype=float)
            o = np.argsort(x)
            py = np.interp(px, x[o], self.current[1][o])
            self.peaks.setData(px, py * 1.03)
        except Exception as exc:
            self.peaks.setData([], [])
            self.lbl_state.setText(f"PeakNet 오류: {exc}")

    def _toggle_peaknet(self, on):
        if not on:
            self.peaks.setData([], [])
            return
        if self.peaknet is None:
            try:
                import sys
                from ..config import ROOT
                sys.path.insert(0, str(ROOT / "Machine_Leaning"))
                from raman_peaknet_api import RamanPeakNet
                self.peaknet = RamanPeakNet()
            except Exception as exc:
                self.chk_ml.setChecked(False)
                self.lbl_state.setText(f"PeakNet을 쓸 수 없습니다 (torch 설치·모델 파일 확인): {exc}")

    def _on_unit(self, idx):
        self.spec_plot.setLabel("bottom", "픽셀" if idx == 1 else "Raman shift (cm⁻¹)")
        for regs in self._regions.values():
            for r in regs:
                r.setVisible(idx == 0)
        if self.current is not None:   # 라이브가 멈춰 있어도 바뀐 축으로 다시 그린다
            y = self.current[1]
            self.current = (self.x_axis(y.size), y)
            self.curve.setData(*self.current)
            self.peaks.setData([], [])
            self.spec_plot.enableAutoRange(axis="x")

    def _toggle_defs(self, on):
        self.defs_panel.setVisible(on)
        self.btn_defs.setText("분석 구간 «" if on else "분석 구간 »")

    def _on_click(self, ev):
        if self.current is None:
            return
        p = self.spec_plot.getPlotItem().vb.mapSceneToView(ev.scenePos())
        if self._pick_mode:
            if ev.double():
                px, py = self._snap_pixel(p.x())
                self.cursor.setText(f"픽셀 {px:.2f}")
                self.cursor.setPos(px, py)
                self.pixel_picked.emit(px)
            return
        x, y = self.current
        k = int(np.argmin(np.abs(x - p.x())))
        self.cursor.setText(f"{x[k]:.2f}, {y[k]:.0f}")
        self.cursor.setPos(x[k], y[k])

    def _save(self):
        if self.current is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "스펙트럼 저장", "spectrum.csv", "CSV (*.csv)")
        if path:
            x, y = self.current
            np.savetxt(path, np.c_[x, y], delimiter=",", header="x,intensity", comments="", fmt="%.6g")

    # ---------------------------------------------------------------- 분석 구간
    @staticmethod
    def _spans(d):
        if d.kind == "temp":
            return [(d.center, d.width), (-d.center, d.width), (d.bg[0], d.bg[1])]
        return [(d.center, d.width)]

    def _rebuild_regions(self):
        for regs in self._regions.values():
            for r in regs:
                self.spec_plot.removeItem(r)
        self._regions.clear()
        for d in self.defs.items:
            if d.kind == "formula":
                continue
            regs = []
            for i, (c, w) in enumerate(self._spans(d)):
                color = d.color if i < 2 else theme.MUTED
                col = pg.mkColor(color)
                col.setAlpha(45 if i < 2 else 30)
                r = pg.LinearRegionItem(values=(c - w / 2, c + w / 2), brush=pg.mkBrush(col),
                                        pen=pg.mkPen(color, width=1))
                r.setZValue(-5)
                r.setVisible(self.x_unit.currentIndex() == 0)
                r.sigRegionChangeFinished.connect(lambda reg, uid=d.uid, part=i: self._on_region(uid, reg, part))
                self.spec_plot.addItem(r)
                regs.append(r)
            self._regions[d.uid] = regs

    def _sync_regions(self):
        for d in self.defs.items:
            for r, (c, w) in zip(self._regions.get(d.uid, []), self._spans(d)):
                r.blockSignals(True)
                r.setRegion((c - w / 2, c + w / 2))
                r.blockSignals(False)

    def _on_region(self, uid, reg, part):
        d = self.defs.by_uid(uid)
        if d is None:
            return
        a, b = reg.getRegion()
        c, w = (a + b) / 2, b - a
        if part == 2:
            d.bg = [c, w]
        else:
            d.center = abs(c) if d.kind == "temp" else c
            d.width = w
        self.defs.geometry_changed.emit()
