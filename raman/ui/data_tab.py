"""데이터 탭: 저장된 측정을 열어 다시 분석하고 내보낸다.

따로 실행하던 SiC/Ga2O3 두께 분석(→ Z 우선 측정의 표면·계면·두께 레이어), MoS2 분석기,
대용량 CSV 뷰어를 이 탭으로 흡수했다.
"""

from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (QFileDialog, QHeaderView, QMessageBox, QProgressBar, QSplitter, QTreeWidget,
                             QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import config
from ..acquisition.plan import ScanPlan
from ..analysis.spectral import band_signal
from ..storage import export
from ..storage.maps import MapBuilder
from ..storage.scan_store import ScanStore, StoreError
from . import theme
from .widgets import Section, button, check, combo, hbox, label, make_plot, scroll_column


class Job(QThread):
    progress = pyqtSignal(int, int)
    done = pyqtSignal(object, str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(lambda a, b: self.progress.emit(int(a), int(b))), "")
        except Exception as exc:
            self.done.emit(None, f"{exc}\n\n{traceback.format_exc()}")


class DataTab(QWidget):
    log = pyqtSignal(str)

    def __init__(self, dm, defs, mapping_tab):
        super().__init__()
        self.dm = dm
        self.defs = defs
        self.mapping_tab = mapping_tab
        self.store = None
        self.builder = None
        self.job = None
        self._rect = QRectF(0, 0, 1, 1)
        self._pt = None

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["측정", "상태"])
        self.tree.setRootIsDecorated(False)
        self.tree.setAlternatingRowColors(True)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.itemDoubleClicked.connect(lambda it, _c: self.open(it.data(0, Qt.ItemDataRole.UserRole)))
        b_refresh = button("↻")
        b_refresh.setMaximumWidth(30)
        b_refresh.setToolTip("저장 폴더 다시 읽기")
        b_refresh.clicked.connect(self.refresh_list)
        b_open = button("폴더 열기…")
        b_open.clicked.connect(self._open_dialog)
        b_import = button("CSV 가져오기…", tooltip="예전 버전의 Raw_Hyperspectral_Data CSV를 새 형식으로 바꿔 엽니다.")
        b_import.clicked.connect(self._import)
        self.meta = label("목록에서 측정을 두 번 누르면 엽니다.", "muted", wrap=True)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(4, 4, 4, 4)
        ll.addLayout(hbox(label("측정 목록"), None, b_refresh, b_open, b_import))
        ll.addWidget(self.tree, 1)
        ll.addWidget(self.meta)
        left.setMinimumWidth(240)

        self.layer = combo([])
        self.layer.setMinimumContentsLength(10)
        self.layer.currentIndexChanged.connect(self._draw)
        self.plane = combo([])
        self.plane.currentIndexChanged.connect(self._draw)
        self.plane.hide()
        self.cmap = combo(["viridis", "inferno", "magma", "cividis", "turbo"])
        self.cmap.currentIndexChanged.connect(lambda: self.cbar.setColorMap(pg.colormap.get(self.cmap.currentText())))
        self.map_plot = make_plot("Y (µm)", "X (µm)")
        self.map_plot.setAspectLocked(True)
        self.img = pg.ImageItem(axisOrder="row-major")
        self.map_plot.addItem(self.img)
        self.cbar = pg.ColorBarItem(values=(0, 1), colorMap=pg.colormap.get("viridis"), width=14, interactive=True)
        self.cbar.setImageItem(self.img, insert_in=self.map_plot.getPlotItem())
        self.marker = pg.ScatterPlotItem(size=11, symbol="+", pen=pg.mkPen("#ffffff", width=2))
        self.map_plot.addItem(self.marker)
        self.map_plot.scene().sigMouseClicked.connect(self._on_click)
        self.spec = make_plot("강도", "Raman shift (cm⁻¹)")
        self.spec_curve = self.spec.plot(pen=pg.mkPen("#ffffff", width=1.2))
        self.prof = make_plot("표면 신호", "Z (µm)")
        self.prof_curve = self.prof.plot(pen=pg.mkPen(theme.ACCENT), symbol="o", symbolSize=4,
                                         symbolBrush=theme.ACCENT, symbolPen=None)
        self.prof_line = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.WARN, width=2))
        self.prof.addItem(self.prof_line)
        self.prof.hide()
        self.lbl_pt = label("", "hint")
        bottom = QSplitter(Qt.Orientation.Horizontal)
        bottom.addWidget(self.spec)
        bottom.addWidget(self.prof)
        mid_split = QSplitter(Qt.Orientation.Vertical)
        mid_split.addWidget(self.map_plot)
        mid_split.addWidget(bottom)
        mid_split.setSizes([480, 200])
        mid = QWidget()
        ml = QVBoxLayout(mid)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.addLayout(hbox(label("레이어", "muted"), self.layer, self.plane, label("색", "muted"), self.cmap, None,
                          margins=(4, 4, 4, 0)))
        ml.addWidget(mid_split, 1)
        ml.addWidget(self.lbl_pt)

        pipe = Section("분석 다시 적용")
        self.use_current = check("현재 분석 구간으로 계산", True,
                                 tooltip="끄면 측정할 때 저장한 분석 구간을 씁니다.")
        self.p_gauss = check("Gaussian 평활")
        self.p_als = check("ALS 배경 제거")
        self.p_mos2 = check("MoS2 E–A 간격 / 층수 (XY 맵)")
        for w in (self.use_current, self.p_gauss, self.p_als, self.p_mos2):
            pipe.add(w)
        pipe.add(label("원본 스펙트럼은 그대로 두고 레이어만 새로 계산합니다. "
                       "Z 우선 측정은 표면·계면·두께 레이어가 함께 나옵니다.", "hint", wrap=True))
        self.btn_run = button("다시 분석", "primary")
        self.btn_run.clicked.connect(self.reanalyze)
        self.bar = QProgressBar()
        self.bar.setMaximumHeight(14)
        self.bar.hide()
        pipe.add(self.btn_run)
        pipe.add(self.bar)

        exp = Section("내보내기")
        for text, fn in (("맵 레이어 CSV", self._exp_layers), ("전체 스펙트럼 CSV", self._exp_spectra),
                         ("HDF5", self._exp_h5), ("맵 이미지 PNG", self._exp_png),
                         ("선택 지점 CSV", self._exp_point), ("맵핑 설정 불러오기", self._load_plan)):
            b = button(text)
            b.clicked.connect(fn)
            exp.add(b)
        right, _ = scroll_column(pipe, exp)
        right.setMinimumWidth(230)
        right.setMaximumWidth(320)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(mid)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([280, 700, 260])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(split)
        self.refresh_list()

    # ---------------------------------------------------------------- 목록
    def data_dirs(self):
        dirs = {Path(self.mapping_tab.folder.text()), config.DEFAULT_DATA_DIR}
        return [d for d in dirs if d.exists()]

    def refresh_list(self):
        self.tree.clear()
        found = []
        for d in self.data_dirs():
            for p in d.iterdir():
                if (p / "scan.json").exists():
                    found.append(p)
        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in found[:300]:
            st = config.read_json(p / "status.json", {}) or {}
            it = QTreeWidgetItem([p.name, {"completed": "완료", "running": "측정 중/비정상 종료",
                                           "stopped": "중단", "error": "오류"}.get(st.get("state"), st.get("state", "?"))])
            it.setData(0, Qt.ItemDataRole.UserRole, str(p))
            it.setToolTip(0, str(p))
            self.tree.addTopLevelItem(it)

    def _open_dialog(self):
        path = QFileDialog.getExistingDirectory(self, "측정 폴더 열기", self.mapping_tab.folder.text())
        if path:
            self.open(path)

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(self, "예전 CSV 가져오기", "", "CSV (*.csv)")
        if not path:
            return
        out = self.mapping_tab.folder.text()
        self._start_job(lambda prog: export.import_legacy_csv(path, out, progress=prog),
                        lambda store: (self.refresh_list(), self.open(str(store.path))))

    # ---------------------------------------------------------------- 열기 / 분석
    def open(self, path):
        try:
            self.store = ScanStore(path)
        except StoreError as exc:
            QMessageBox.warning(self, "열기", str(exc))
            return
        plan = ScanPlan.from_dict(self.store.plan)
        st = self.store.read_status()
        m = self.store.meta
        self.meta.setText(
            f"<b>{Path(path).name}</b><br>{'Z 우선' if plan.order == 'z' else 'XY 우선'} · "
            f"{len(plan.xs)} × {len(plan.ys)}" + (f" × Z {len(plan.z_rel)}" if len(plan.z_rel) > 1 else "")
            + f"<br>상태: {st.get('state', '?')} · 완료 단위 {len(self.store.completed())}<br>"
            f"노출 {plan.exposure * 1000:.1f} ms · 셋업 {m.get('setup', '?')}<br>"
            f"보정: {m.get('calibration', {}).get('mode', 'none')} · 레이저 {m.get('laser_nm', 532)} nm")
        self.reanalyze()

    def reanalyze(self):
        if self.store is None or self.job is not None:
            return
        store = self.store
        items = self.defs.as_items() if self.use_current.isChecked() else (store.meta.get("items") or [])
        opts = {"gaussian": self.p_gauss.isChecked(), "als": self.p_als.isChecked()}
        laser = store.meta.get("laser_nm", 532.0)
        do_mos2 = self.p_mos2.isChecked()

        def work(prog):
            b = MapBuilder.from_store(store, items, laser, opts, progress=prog)
            summary = ""
            if do_mos2:
                extra, summary = export.mos2_layers(store)
                b.layers.update(extra)
            return b, summary

        self._start_job(work, self._built)

    def _built(self, result):
        self.builder, summary = result
        plan = self.builder.plan
        xs, ys = plan.xs, plan.ys
        nx, ny = len(xs), len(ys)
        dx = (xs[-1] - xs[0]) / (nx - 1) if nx > 1 else plan.x[2]
        dy = (ys[-1] - ys[0]) / (ny - 1) if ny > 1 else plan.y[2]
        self._rect = QRectF(xs[0] - dx / 2, ys[0] - dy / 2, dx * nx, dy * ny)
        cur = self.layer.currentText()
        self.layer.blockSignals(True)
        self.layer.clear()
        self.layer.addItems(self.builder.names())
        if cur in self.builder.names():
            self.layer.setCurrentText(cur)
        self.layer.blockSignals(False)
        self.plane.blockSignals(True)
        self.plane.clear()
        self.plane.addItems([f"Z {z:+g} µm" for z in (plan.z_rel if plan.order == "xy" else [0.0])])
        self.plane.setVisible(plan.order == "xy" and len(plan.z_rel) > 1)
        self.plane.blockSignals(False)
        self.prof.setVisible(plan.order == "z")
        self.map_plot.getPlotItem().vb.setRange(self._rect, padding=0.02)
        self._draw()
        if summary:
            QMessageBox.information(self, "MoS2 분석", summary)

    def _start_job(self, fn, on_done):
        self.btn_run.setEnabled(False)
        self.bar.show()
        self.bar.setRange(0, 0)
        self.job = Job(fn)

        def prog(a, b):
            self.bar.setRange(0, max(1, b))
            self.bar.setValue(a)

        def done(result, err):
            self.job = None
            self.btn_run.setEnabled(True)
            self.bar.hide()
            if err:
                QMessageBox.warning(self, "데이터", err.split("\n\n")[0])
            elif result is not None:
                on_done(result)
        self.job.progress.connect(prog)
        self.job.done.connect(done)
        self.job.start()

    # ---------------------------------------------------------------- 그리기
    def _draw(self, *_):
        if self.builder is None:
            return
        data = self.builder.layers.get(self.layer.currentText())
        if data is None:
            return
        k = max(0, self.plane.currentIndex()) if data.shape[0] > 1 else 0
        d = np.asarray(data[k], dtype=float)
        fin = d[np.isfinite(d)]
        if fin.size:
            lo, hi = float(fin.min()), float(fin.max())
            hi = hi if hi > lo else lo + 1
            self.img.setImage(d, autoLevels=False, levels=(lo, hi))
            self.img.setRect(self._rect)
            self.cbar.setLevels((lo, hi))

    def _on_click(self, ev):
        if self.builder is None:
            return
        p = self.map_plot.getPlotItem().vb.mapSceneToView(ev.scenePos())
        _nz, ny, nx = self.builder.shape
        xi = int(np.clip((p.x() - self._rect.left()) / self._rect.width() * nx, 0, nx - 1))
        yi = int(np.clip((p.y() - self._rect.top()) / self._rect.height() * ny, 0, ny - 1))
        self._show(xi, yi)

    def _show(self, xi, yi):
        b = self.builder
        k = max(0, self.plane.currentIndex()) if b.shape[0] > 1 else 0
        x, y = float(b.plan.xs[xi]), float(b.plan.ys[yi])
        self.marker.setData([x], [y])
        name = self.layer.currentText()
        v = b.layers[name][k, yi, xi] if name in b.layers else np.nan
        self.lbl_pt.setText(f"X {x:.3f}, Y {y:.3f} µm · {name} = {v:.4g}" if np.isfinite(v) else f"X {x:.3f}, Y {y:.3f} µm")
        loc = b.locator.get((k, yi, xi))
        self._pt = None
        if loc is None:
            return
        arrays, meta = self.store.load(loc[0])
        waves = self.store.waves
        if b.z_first:
            z, sp = arrays["z"], arrays["spectra"]
            sz = meta.get("surface_z")
            kk = int(np.argmin(np.abs(z - sz))) if sz is not None and np.isfinite(sz) else int(np.argmax(sp.max(axis=1)))
            self.spec_curve.setData(waves, sp[kk])
            rule = b.plan.surface_rule
            sig = band_signal(waves, sp, *rule["band"])
            self.prof_curve.setData(z, sig)
            self.prof_line.setVisible(sz is not None and bool(np.isfinite(sz)))
            if sz is not None and np.isfinite(sz):
                self.prof_line.setPos(sz)
            self._pt = ("profile", z, sp, sig)
        else:
            self.spec_curve.setData(waves, arrays["spectra"][loc[1]])
            self._pt = ("spectrum", arrays["spectra"][loc[1]])

    # ---------------------------------------------------------------- 내보내기
    def _need(self):
        if self.store is None or self.builder is None:
            QMessageBox.information(self, "내보내기", "먼저 측정을 여세요.")
            return False
        return True

    def _exp_layers(self):
        if self._need():
            path, _ = QFileDialog.getSaveFileName(self, "맵 레이어 CSV", f"{self.store.path.name}_layers.csv", "CSV (*.csv)")
            if path:
                export.layers_csv(self.builder, path)
                self.log.emit(f"내보냄: {path}")

    def _exp_spectra(self):
        if self._need():
            path, _ = QFileDialog.getSaveFileName(self, "전체 스펙트럼 CSV", f"{self.store.path.name}_spectra.csv",
                                                  "CSV (*.csv)")
            if path:
                store = self.store
                self._start_job(lambda prog: export.spectra_csv(store, path, prog) or path,
                                lambda p: self.log.emit(f"내보냄: {p}"))

    def _exp_h5(self):
        if self._need():
            path, _ = QFileDialog.getSaveFileName(self, "HDF5", f"{self.store.path.name}.h5", "HDF5 (*.h5)")
            if path:
                store = self.store
                self._start_job(lambda prog: export.hdf5(store, path) or path, lambda p: self.log.emit(f"내보냄: {p}"))

    def _exp_png(self):
        if self._need():
            path, _ = QFileDialog.getSaveFileName(self, "맵 이미지", f"{self.store.path.name}.png", "PNG (*.png)")
            if path:
                import pyqtgraph.exporters as ex
                ex.ImageExporter(self.map_plot.getPlotItem()).export(path)

    def _exp_point(self):
        if not self._need() or self._pt is None:
            QMessageBox.information(self, "내보내기", "맵에서 지점을 먼저 누르세요.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "선택 지점 CSV", "point.csv", "CSV (*.csv)")
        if not path:
            return
        waves = self.store.waves
        if self._pt[0] == "profile":
            _k, z, sp, sig = self._pt
            export.profile_csv(z, sp, waves, sig, path)
        else:
            np.savetxt(path, np.c_[waves, self._pt[1]], delimiter=",", header="x,intensity", comments="")

    def _load_plan(self):
        if self.store is None:
            return
        self.mapping_tab.load_plan(ScanPlan.from_dict(self.store.plan))
        self.log.emit("저장된 측정의 맵핑 설정을 맵핑 탭에 불러왔습니다.")
