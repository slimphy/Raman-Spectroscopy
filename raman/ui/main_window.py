"""메인 창: 상단 툴바 + 탭 3개(라이브/맵핑/데이터) + 도킹 패널 + 상태바."""

import logging
import time

import numpy as np
from PyQt6.QtCore import QSettings, Qt, QTimer
from PyQt6.QtGui import QAction, QActionGroup, QKeySequence
from PyQt6.QtWidgets import (QDockWidget, QLabel, QMainWindow, QMenu, QMessageBox, QProgressBar, QTabWidget,
                             QToolButton, QWidget)

from .. import config
from ..analysis.spectral import compute_values
from . import theme
from .analysis import AnalysisDefs
from .camera_panel import CameraPanel
from .data_tab import DataTab
from .devices import DeviceManager
from .dialogs import CalibrationDialog, LogDialog
from .live_tab import LiveTab
from .mapping_tab import MappingTab
from .optional_panels import Piak10Panel, VisionPanel
from .readout_panel import ReadoutPanel
from .stage_panel import StagePanel
from .widgets import StatusLight, button, combo, dspin, label, set_role

_LOG = logging.getLogger(__name__)
SETTINGS_ORG = "RamanLab"
SETTINGS_APP = "RamanUnified"
LAYOUT_VERSION = 3


class MainWindow(QMainWindow):
    def __init__(self, setup_key=None, fresh=False):
        super().__init__()
        self.setups = config.list_setups()
        if not self.setups:
            raise RuntimeError(f"셋업 프로파일이 없습니다: {config.SETUP_DIR}")
        self.settings = {} if fresh else config.load_settings()
        key = setup_key or self.settings.get("setup") or ("RT" if "RT" in self.setups else next(iter(self.setups)))
        if key not in self.setups:
            key = next(iter(self.setups))
        self.setup_key = key
        self.setup = self.setups[key]
        self.log_entries = []

        self.dm = DeviceManager(self.setup)
        self.defs = AnalysisDefs()

        self.setDockOptions(QMainWindow.DockOption.AnimatedDocks | QMainWindow.DockOption.AllowTabbedDocks
                            | QMainWindow.DockOption.AllowNestedDocks)
        self.setTabPosition(Qt.DockWidgetArea.AllDockWidgetAreas, QTabWidget.TabPosition.North)

        self.live_tab = LiveTab(self.dm, self.defs)
        self.mapping_tab = MappingTab(self.dm, self.defs, self.setup)
        self.data_tab = DataTab(self.dm, self.defs, self.mapping_tab)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self.live_tab, "라이브")
        self.tabs.addTab(self.mapping_tab, "맵핑")
        self.tabs.addTab(self.data_tab, "데이터")
        self.setCentralWidget(self.tabs)

        self.camera_panel = CameraPanel(self.dm)
        self.stage_panel = StagePanel(self.dm)
        self.readout_panel = ReadoutPanel(self.defs)
        self.piak_panel = Piak10Panel(self.dm, self.defs)
        self.vision_panel = VisionPanel(self.dm, self.mapping_tab)
        self.dock_camera = self._dock("카메라", "dock_camera", self.camera_panel)
        self.dock_stage = self._dock("스테이지", "dock_stage", self.stage_panel)
        self.dock_readout = self._dock("측정값", "dock_readout", self.readout_panel)
        self.dock_trend = self._dock("추세 그래프", "dock_trend", self.readout_panel.trend)
        self.dock_trend.hide()
        self.dock_piak = self._dock("PIAK10", "dock_piak", self.piak_panel)
        self.dock_vision = self._dock("Vision · 대물렌즈", "dock_vision", self.vision_panel)
        self.optional_docks = {"piak10": self.dock_piak, "vision": self.dock_vision}
        self.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)

        self._build_toolbar()
        self._build_statusbar()
        self._build_menus()
        self._connect()

        self.slow_timer = QTimer(self)
        self.slow_timer.timeout.connect(self._slow_tick)
        self.slow_timer.start(2000)

        self._restore_settings()
        restored = False if fresh else self._restore_layout()
        if not restored:
            self.apply_preset("auto")
        self._apply_setup(self.setup_key, initial=True)
        self._apply_scale_widths()
        self.log(f"시작 — 셋업 {self.setup['title']}")

    # ================================================================ 구성
    def _dock(self, title, name, widget):
        d = QDockWidget(title, self)
        d.setObjectName(name)
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable
                      | QDockWidget.DockWidgetFeature.DockWidgetFloatable
                      | QDockWidget.DockWidgetFeature.DockWidgetClosable)
        return d

    def _build_toolbar(self):
        tb = self.addToolBar("주 도구")
        tb.setObjectName("main_toolbar")
        tb.setMovable(False)
        self.light_cam = StatusLight("카메라")
        self.light_stage = StatusLight("스테이지")
        b_conn = QToolButton()
        b_conn.setText("연결")
        b_conn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        m = QMenu(b_conn)
        self.act_cam = m.addAction("카메라 연결 / 끊기")
        self.act_stage = m.addAction("스테이지 연결 / 끊기 (포트는 스테이지 패널)")
        m.addSeparator()
        self.act_all = m.addAction("모두 연결")
        b_conn.setMenu(m)
        tb.addWidget(self.light_cam)
        tb.addWidget(self.light_stage)
        tb.addWidget(b_conn)
        tb.addSeparator()
        tb.addWidget(label("셋업", "muted"))
        self.setup_combo = combo([v["title"] for v in self.setups.values()],
                                 tooltip="장비 연결을 끊은 상태에서만 바꿀 수 있습니다.")
        self.setup_combo.setCurrentIndex(list(self.setups).index(self.setup_key))
        self.setup_combo.setMinimumContentsLength(24)
        tb.addWidget(self.setup_combo)
        tb.addSeparator()
        self.btn_live = button("▶ 라이브", "primary", checkable=True)
        self.btn_live.setShortcut(QKeySequence("F5"))
        self.btn_live.setToolTip("라이브 시작/정지 (F5). 카메라가 연결되어 있지 않으면 먼저 연결합니다.")
        tb.addWidget(self.btn_live)
        tb.addWidget(label("노출", "muted"))
        self.tb_exposure = dspin(0.01, 0.0001, 60.0, 4, 0.001, " s", tooltip="Enter로 바로 적용됩니다.")
        self.tb_exposure.setMinimumWidth(78)
        tb.addWidget(self.tb_exposure)
        tb.addSeparator()
        self.lbl_pos = QLabel("X --  Y --  Z -- µm")
        self.lbl_pos.setProperty("role", "mono")
        tb.addWidget(self.lbl_pos)
        spacer = QWidget()
        spacer.setSizePolicy(spacer.sizePolicy().horizontalPolicy().Expanding,
                             spacer.sizePolicy().verticalPolicy().Preferred)
        tb.addWidget(spacer)
        self.btn_estop = button("■ 전체 정지", "danger", tooltip="스테이지 즉시 정지 + 측정 중단")
        tb.addWidget(self.btn_estop)

    def _build_statusbar(self):
        sb = self.statusBar()
        self.sb_sensor = label("센서 -- ℃", "muted")
        self.sb_calib = button("", "flat", tooltip="눌러서 파수축 보정 열기")
        self.sb_calib.clicked.connect(self.open_calibration)
        self.sb_progress = QProgressBar()
        self.sb_progress.setRange(0, 1000)
        self.sb_progress.setMaximumWidth(180)
        self.sb_progress.setMaximumHeight(14)
        self.sb_progress.hide()
        self.sb_eta = label("", "muted")
        self.sb_log = button("기록 0", "flat", tooltip="알림·오류 기록 보기")
        self.sb_log.clicked.connect(lambda: LogDialog(self, self.log_entries).exec())
        for w in (self.sb_sensor, self.sb_calib, self.sb_progress, self.sb_eta, self.sb_log):
            sb.addPermanentWidget(w)
        self._update_calib_label()

    def _build_menus(self):
        mb = self.menuBar()
        f = mb.addMenu("파일")
        f.addAction("설정 지금 저장", self.save_settings)
        f.addAction("데이터 폴더 열기", lambda: self._open_folder(self.mapping_tab.folder.text()))
        f.addAction("로그 폴더 열기", lambda: self._open_folder(str(config.LOG_DIR)))
        f.addSeparator()
        f.addAction("종료", self.close)
        dev = mb.addMenu("장비")
        dev.addAction("파수축 보정…", self.open_calibration)
        view = mb.addMenu("보기")
        for d in (self.dock_camera, self.dock_stage, self.dock_readout, self.dock_trend, self.dock_piak,
                  self.dock_vision):
            view.addAction(d.toggleViewAction())
        view.addSeparator()
        view.addAction("배치: 작은 화면", lambda: self.apply_preset("compact"))
        view.addAction("배치: 넓은 화면", lambda: self.apply_preset("wide"))
        view.addAction("배치: 패널 모두 띄우기 (팝업)", lambda: self.apply_preset("float"))
        view.addAction("배치 초기화", lambda: self.apply_preset("auto"))
        view.addSeparator()
        size_menu = view.addMenu("글자 크기")
        grp = QActionGroup(self)
        for pct in (85, 100, 115, 130, 150):
            a = QAction(f"{pct}%", self, checkable=True)
            a.setChecked(abs(theme.font_scale() * 100 - pct) < 1)
            a.triggered.connect(lambda _=False, p=pct: self.set_font_scale(p / 100))
            grp.addAction(a)
            size_menu.addAction(a)
        h = mb.addMenu("도움말")
        h.addAction("단축키", lambda: QMessageBox.information(
            self, "단축키", "F5  라이브 시작/정지\nCtrl+1/2/3  라이브/맵핑/데이터 탭\n"
                          "스테이지 패널 클릭 후  ←→↑↓ XY 이동, PgUp/PgDn Z 이동 (Z+ = 시료가 대물렌즈 쪽으로)"))
        for i in range(3):
            a = QAction(self)
            a.setShortcut(QKeySequence(f"Ctrl+{i + 1}"))
            a.triggered.connect(lambda _=False, k=i: self.tabs.setCurrentIndex(k))
            self.addAction(a)

    def _connect(self):
        dm = self.dm
        self.act_cam.triggered.connect(self._toggle_camera)
        self.act_stage.triggered.connect(self.stage_panel._toggle_connect)
        self.act_all.triggered.connect(self._connect_all)
        self.setup_combo.currentIndexChanged.connect(self._setup_changed)
        self.btn_live.toggled.connect(self._live_clicked)
        self.tb_exposure.valueChanged.connect(self._toolbar_exposure)
        self.camera_panel.applied.connect(self._camera_applied)
        self.camera_panel.accum.valueChanged.connect(self.live_tab.set_accum)
        self.live_tab.processed.connect(self._live_values)
        dm.camera_state.connect(lambda ok, msg: self.light_cam.set_state("ok" if ok else "off", msg))
        dm.stage_state.connect(lambda ok, msg: self.light_stage.set_state("ok" if ok else "off", msg))
        dm.live_state.connect(self._live_state)
        dm.position.connect(self._update_pos)
        dm.message.connect(self.log)
        dm.calibration_changed.connect(self._update_calib_label)
        self.readout_panel.trend_toggled.connect(self._show_trend)
        self.dock_trend.visibilityChanged.connect(
            lambda _v: self.readout_panel.set_trend_checked(not self.dock_trend.isHidden()))
        for src in (self.stage_panel, self.mapping_tab, self.data_tab, self.piak_panel, self.vision_panel):
            src.log.connect(self.log)
        self.mapping_tab.scan_started.connect(self._scan_started)
        self.mapping_tab.scan_progress.connect(self._scan_progress)
        self.mapping_tab.scan_finished.connect(self._scan_finished)
        self.mapping_tab.b_vision.clicked.connect(self.vision_panel.send_area)
        self.btn_estop.clicked.connect(self._estop)

    # ================================================================ 배치
    def apply_preset(self, name):
        if name == "auto":
            screen = self.screen().availableGeometry() if self.screen() else None
            name = "compact" if screen is not None and screen.width() < 1700 else "wide"
        docks = [self.dock_camera, self.dock_stage, self.dock_readout, self.dock_trend, self.dock_piak,
                 self.dock_vision]
        for d in docks:
            d.setFloating(False)
        if name == "float":
            for d in (self.dock_camera, self.dock_stage):
                d.setFloating(True)
                d.resize(300, 560)
            self.dock_camera.move(self.geometry().left() + 40, self.geometry().top() + 120)
            self.dock_stage.move(self.geometry().right() - 340, self.geometry().top() + 120)
            return
        for d in docks:   # 이미 붙어 있는 패널을 다시 배치하면 Qt가 엉뚱하게 합치므로 모두 떼고 다시 붙인다
            self.removeDockWidget(d)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_trend)
        if name == "wide":
            self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dock_camera)
            self.splitDockWidget(self.dock_camera, self.dock_readout, Qt.Orientation.Vertical)
            for d in (self.dock_stage, self.dock_piak, self.dock_vision):
                self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, d)
            self.tabifyDockWidget(self.dock_stage, self.dock_piak)
            self.tabifyDockWidget(self.dock_stage, self.dock_vision)
            self.resizeDocks([self.dock_camera, self.dock_stage], [270, 290], Qt.Orientation.Horizontal)
        else:
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_stage)
            self.splitDockWidget(self.dock_stage, self.dock_readout, Qt.Orientation.Vertical)
            for d in (self.dock_camera, self.dock_piak, self.dock_vision):
                self.tabifyDockWidget(self.dock_stage, d)
            self.resizeDocks([self.dock_stage], [280], Qt.Orientation.Horizontal)
        for d in (self.dock_camera, self.dock_stage, self.dock_readout):
            d.show()
        self.dock_stage.raise_()
        self.dock_trend.setVisible(self.readout_panel.btn_trend.isChecked())
        self.resizeDocks([self.dock_readout, self.dock_trend], [150, 220], Qt.Orientation.Vertical)
        self._apply_feature_visibility()

    def _show_trend(self, on):
        self.dock_trend.setVisible(on)
        if on:
            self.dock_trend.raise_()
            self.resizeDocks([self.dock_trend], [int(220 * theme.font_scale())], Qt.Orientation.Vertical)

    def _apply_scale_widths(self):
        s = theme.font_scale()
        for d in (self.dock_camera, self.dock_stage, self.dock_piak, self.dock_vision):
            d.widget().setMinimumWidth(int(235 * s))
        self.mapping_tab.apply_scale(s)
        self.resizeDocks([self.dock_stage], [int(280 * s)], Qt.Orientation.Horizontal)

    def _apply_feature_visibility(self):
        for feat, dock in self.optional_docks.items():
            on = feat in self.setup["features"]
            dock.toggleViewAction().setVisible(on)
            dock.setVisible(on)
        self.camera_panel.set_features(self.setup["features"])
        self.dock_stage.raise_()

    def _setup_changed(self, i):
        key = list(self.setups)[i]
        if key == self.setup_key:
            return
        try:
            self.dm.set_setup(self.setups[key])
        except RuntimeError as exc:
            QMessageBox.information(self, "셋업", str(exc))
            self.setup_combo.blockSignals(True)
            self.setup_combo.setCurrentIndex(list(self.setups).index(self.setup_key))
            self.setup_combo.blockSignals(False)
            return
        self._apply_setup(key)

    def _apply_setup(self, key, initial=False):
        self.setup_key = key
        self.setup = self.setups[key]
        self.dm.setup = self.setup
        self.mapping_tab.set_setup(self.setup)
        self.stage_panel.set_setup(self.setup)
        self._apply_feature_visibility()
        if not initial:
            self.log(f"셋업 변경: {self.setup['title']}")
        self.setWindowTitle(f"Raman 통합 제어 — {self.setup['title']}")

    def set_font_scale(self, scale):
        theme.set_font_scale(scale)
        self._apply_scale_widths()

    # ================================================================ 설정 저장
    def _restore_settings(self):
        s = self.settings
        if s.get("calibration"):
            self.dm.set_calibration(s["calibration"])
        if s.get("defs"):
            self.defs.load_list(s["defs"])
        self.camera_panel.restore(s.get("camera", {}))
        exp = s.get("camera", {}).get("exposure")
        if exp:
            self.tb_exposure.blockSignals(True)
            self.tb_exposure.setValue(exp)
            self.tb_exposure.blockSignals(False)
            self.dm.exposure = exp
        self.live_tab.set_accum(self.camera_panel.accum.value())
        self.stage_panel.restore(s.get("stage", {}))
        self.mapping_tab.restore(s.get("mapping", {}))
        self._update_calib_label()

    def save_settings(self):
        try:
            data = {"setup": self.setup_key, "calibration": self.dm.calibration, "defs": self.defs.to_list(),
                    "camera": self.camera_panel.state(), "stage": self.stage_panel.state(),
                    "mapping": self.mapping_tab.state()}
            config.save_settings(data)
        except Exception as exc:
            _LOG.exception("settings save")
            self.log(f"설정 저장 실패: {exc}")

    def _restore_layout(self):
        q = QSettings(SETTINGS_ORG, SETTINGS_APP)
        if q.value("layout_version", 0, int) != LAYOUT_VERSION:
            return False
        scale = float(q.value("font_scale", 1.0))
        if scale != 1.0:
            theme.set_font_scale(scale)
        geo, state = q.value("geometry"), q.value("state")
        if geo is not None:
            self.restoreGeometry(geo)
        return state is not None and self.restoreState(state, LAYOUT_VERSION)

    def closeEvent(self, ev):  # noqa: N802
        if self.mapping_tab.busy():
            r = QMessageBox.question(self, "종료", "측정 중입니다. 중단하고 종료할까요? (완료된 단위는 저장되어 있습니다)")
            if r != QMessageBox.StandardButton.Yes:
                ev.ignore()
                return
            self.mapping_tab.stop_all()
            for w in (self.mapping_tab.worker, self.mapping_tab.focus_worker):
                if w is not None:
                    w.wait(15000)
        self.save_settings()
        q = QSettings(SETTINGS_ORG, SETTINGS_APP)
        q.setValue("layout_version", LAYOUT_VERSION)
        q.setValue("geometry", self.saveGeometry())
        q.setValue("state", self.saveState(LAYOUT_VERSION))
        q.setValue("font_scale", theme.font_scale())
        for p in (self.piak_panel, self.vision_panel):
            try:
                p.shutdown()
            except Exception:
                pass
        self.dm.shutdown()
        super().closeEvent(ev)

    # ================================================================ 동작
    def log(self, msg):
        stamp = time.strftime("%H:%M:%S")
        self.log_entries.append(f"[{stamp}] {msg}")
        self.sb_log.setText(f"기록 {len(self.log_entries)}")
        self.statusBar().showMessage(msg, 5000)
        _LOG.info(msg)

    def _open_folder(self, path):
        import os
        from pathlib import Path
        Path(path).mkdir(parents=True, exist_ok=True)
        if hasattr(os, "startfile"):
            os.startfile(path)

    def _toggle_camera(self):
        if self.dm.cam_connected:
            if self.mapping_tab.busy():
                return
            self.dm.disconnect_camera()
            return
        self.statusBar().showMessage("카메라 연결 중…")
        if self.dm.connect_camera():
            self.dm.apply_camera(self.camera_panel.config())
            self.dm.cam.set_cooler(self.camera_panel.cooler.isChecked())

    def _connect_all(self):
        if not self.dm.cam_connected:
            self._toggle_camera()
        if not self.dm.stage_connected:
            self.stage_panel._toggle_connect()

    def _live_clicked(self, on):
        if on:
            if not self.dm.cam_connected:
                self._toggle_camera()
            if not self.dm.start_live():
                self._live_state(False)
        else:
            self.dm.stop_live()

    def _live_state(self, on):
        self.btn_live.blockSignals(True)
        self.btn_live.setChecked(on)
        self.btn_live.blockSignals(False)
        self.btn_live.setText("■ 라이브" if on else "▶ 라이브")

    def _live_values(self, waves, y):
        vals = compute_values(self.defs.as_items(), waves, y, self.dm.calibration.get("laser", 532.0))
        self.readout_panel.update_values({k: (None if v is None or not np.isfinite(v) else v)
                                          for k, v in vals.items()})

    def _slow_tick(self):
        if self.dm.cam_connected and not self.dm.scanning:
            t = self.dm.cam.get_temperature()
            if t is not None:
                self.sb_sensor.setText(f"센서 {t:.1f} ℃")
                self.camera_panel.update_sensor_temp(t)

    def _update_pos(self, x, y, z):
        self.lbl_pos.setText(f"X {x:9.3f}  Y {y:9.3f}  Z {z:8.3f} µm")

    def _toolbar_exposure(self, v):
        self.dm.set_exposure(v)
        self.camera_panel.set_exposure_quiet(v)
        self.mapping_tab.update_summary()

    def _camera_applied(self, cfg):
        self.tb_exposure.blockSignals(True)
        self.tb_exposure.setValue(cfg["exposure"])
        self.tb_exposure.blockSignals(False)
        self.dm.exposure = cfg["exposure"]
        self.mapping_tab.update_summary()
        self.save_settings()
        self.log(f"카메라 설정: 노출 {cfg['exposure'] * 1000:.1f} ms, ROI {cfg['roi']}, 비닝 {cfg['binning']}")

    def open_calibration(self):
        """모달이 아닌 창으로 연다: 열린 동안 라이브 스펙트럼을 더블클릭해 픽셀을 고를 수 있다."""
        dlg = getattr(self, "_calib_dlg", None)
        if dlg is not None:
            dlg.raise_()
            dlg.activateWindow()
            return
        dlg = self._calib_dlg = CalibrationDialog(self, self.dm)
        self.tabs.setCurrentWidget(self.live_tab)
        self.live_tab.set_pick_mode(True)
        self.live_tab.pixel_picked.connect(dlg.set_pixel)
        dlg.markers_changed.connect(self.live_tab.set_pick_markers)
        dlg._emit_markers()

        def closed(_r):
            self.live_tab.pixel_picked.disconnect(dlg.set_pixel)
            self.live_tab.set_pick_mode(False)
            self._calib_dlg = None
            self.save_settings()
            dlg.deleteLater()
        dlg.finished.connect(closed)
        dlg.show()

    def _update_calib_label(self):
        c = self.dm.calibration
        mode = {"quadratic": "3점", "linear": "Si 자동"}.get(c.get("mode"), "없음 (픽셀)")
        self.sb_calib.setText(f"보정: {mode}" + (f" ({c.get('laser', 532):.0f} nm)" if c.get("mode") != "none" else ""))

    def _scan_started(self, reason):
        self.btn_live.setEnabled(False)
        self.tb_exposure.setEnabled(False)
        self.setup_combo.setEnabled(False)
        self.camera_panel.set_locked(reason)
        self.stage_panel.set_locked(reason)
        self.sb_progress.show()
        self.sb_progress.setValue(0)
        self.save_settings()

    def _scan_progress(self, frac, eta):
        self.sb_progress.setValue(int(frac * 1000))
        self.sb_eta.setText("맵핑 " + eta)

    def _scan_finished(self, text):
        self.btn_live.setEnabled(True)
        self.tb_exposure.setEnabled(True)
        self.setup_combo.setEnabled(True)
        self.camera_panel.set_locked(None)
        self.stage_panel.set_locked(None)
        self.sb_progress.hide()
        self.sb_eta.setText(f"맵핑 {text}")
        self.data_tab.refresh_list()

    def _estop(self):
        self.mapping_tab.stop_all()
        if self.dm.stage is not None:
            try:
                self.dm.stage.stop_motion()
            except Exception as exc:
                self.log(f"정지 명령 실패: {exc}")
        self.dm.stop_stage_now()
        self.log("■ 전체 정지")
        set_role(self.btn_estop, "danger")
