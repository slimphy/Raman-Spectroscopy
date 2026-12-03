"""셋업 프로파일에서 켤 때만 나타나는 패널.

- PIAK10 (TCsetup): Thorlabs KIM101/KIM001 + PIAK10 관성 액추에이터 1D 위치 스캔
- Vision (codex): The Imaging Source 카메라(IC4) 영상에서 영역 선택 → 맵핑 영역, CSN210 대물렌즈 교체 + 오프셋 보정
"""

from __future__ import annotations

import csv
import time
import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import QFileDialog, QFormLayout, QMessageBox, QVBoxLayout, QWidget

from .. import config
from ..analysis.spectral import compute_values, frame_to_spectrum
from . import theme
from .widgets import (Section, StatusLight, button, check, combo, dspin, hbox, ispin, label, make_plot,
                      scroll_column)


# ====================================================================== PIAK10
class PiakScanWorker(QThread):
    point = pyqtSignal(int, int, object)     # 순서, step 위치, 스펙트럼
    ended = pyqtSignal(str)

    def __init__(self, piak, cam, positions, settle, n_avg, approach, exposure):
        super().__init__()
        self.piak, self.cam = piak, cam
        self.positions, self.settle, self.n_avg, self.approach, self.exposure = positions, settle, n_avg, approach, exposure
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        cam = self.cam
        try:
            cam.claim()
            cam.stop_capture()
            cam.set_exposure(self.exposure)
            if not cam.set_trigger_mode("SOFTWARE"):
                cam.set_trigger_mode("INTERNAL")
            cam.start_capture(8)
            timeout = int(max(1000, self.exposure * 3000 + 500))
            for i, target in enumerate(self.positions):
                if self._stop:
                    break
                if self.approach:
                    # 항상 같은 방향에서 접근 (관성 액추에이터 백래시)
                    self.piak.move_to(int(target) - int(self.approach), is_cancelled=lambda: self._stop)
                if not self.piak.move_to(int(target), is_cancelled=lambda: self._stop):
                    break
                time.sleep(self.settle)
                acc = None
                for _ in range(max(1, self.n_avg)):
                    s = frame_to_spectrum(cam.grab_fresh(timeout))
                    acc = s if acc is None else acc + s
                self.point.emit(i, int(target), acc / max(1, self.n_avg))
            self.ended.emit("")
        except Exception as exc:
            self.ended.emit(f"{exc}\n\n{traceback.format_exc()}")
        finally:
            try:
                cam.stop_capture()
                cam.set_trigger_mode("INTERNAL")
                cam.release()
            except Exception:
                pass


class Piak10Panel(QWidget):
    log = pyqtSignal(str)

    def __init__(self, dm, defs):
        super().__init__()
        self.dm, self.defs = dm, defs
        self.ctrl = None
        self.cal = None
        self.worker = None
        self.rows = []

        conn = Section("PIAK10 연결")
        self.light = StatusLight("미연결")
        self.dev = combo([], tooltip="KIM001(74…) / KIM101(97…) 일련번호")
        self.dev.setEditable(True)
        self.channel = ispin(1, 1, 4, tooltip="KIM101 채널")
        b_find = button("검색")
        b_find.clicked.connect(self._find)
        self.btn_conn = button("연결", "primary")
        self.btn_conn.clicked.connect(self._toggle)
        f = QFormLayout()
        f.addRow("장치", hbox(self.dev, b_find))
        f.addRow("채널", self.channel)
        conn.add_layout(f)
        conn.add_layout(hbox(self.light, None, self.btn_conn))
        self.lbl_cal = label("보정 파일: 없음 (기본값 사용)", "muted", wrap=True)
        b_cal = button("보정 파일…")
        b_cal.clicked.connect(self._pick_cal)
        conn.add(self.lbl_cal)
        conn.add(b_cal)

        pos = Section("위치")
        self.lbl_pos = theme.scaled(label("-- step", "mono"), 1.2, bold=True)
        pos.add(self.lbl_pos)
        self.jog = ispin(100, 1, 100000, " step")
        f2 = QFormLayout()
        f2.addRow("Jog", self.jog)
        pos.add_layout(f2)
        b1, b2, b0, bs = button("◀ −"), button("+ ▶"), button("영점"), button("정지", "danger")
        b1.clicked.connect(lambda: self._cmd(lambda: self.ctrl.move_relative(-self.jog.value())))
        b2.clicked.connect(lambda: self._cmd(lambda: self.ctrl.move_relative(self.jog.value())))
        b0.clicked.connect(lambda: self._cmd(self.ctrl.zero))
        bs.clicked.connect(lambda: self.ctrl and self.ctrl.stop())
        pos.add_layout(hbox(b1, b2, None, b0, bs))

        scan = Section("1D 스캔")
        self.s0, self.s1 = ispin(-4000, -100000, 100000, " step"), ispin(4000, -100000, 100000, " step")
        self.ds = ispin(200, 1, 100000, " step")
        self.settle = dspin(0.2, 0, 10, 2, 0.05, " s")
        self.avg = ispin(1, 1, 100, " 장")
        self.approach = ispin(0, 0, 10000, " step", tooltip="0보다 크면 각 위치에 항상 같은 방향에서 접근")
        f3 = QFormLayout()
        for name, w in (("시작", self.s0), ("끝", self.s1), ("간격", self.ds), ("대기", self.settle),
                        ("평균", self.avg), ("접근 거리", self.approach)):
            f3.addRow(name, w)
        scan.add_layout(f3)
        self.btn_scan = button("▶ 1D 스캔", "primary")
        self.btn_scan.clicked.connect(self._scan)
        scan.add(self.btn_scan)
        self.plot = make_plot(None, "위치 (µm)")
        self.plot.setFixedHeight(140)
        self.curve = self.plot.plot(pen=pg.mkPen(theme.ACCENT), symbol="o", symbolSize=4,
                                    symbolBrush=theme.ACCENT, symbolPen=None)
        scan.add(self.plot)
        scan.add(label("그래프는 분석 구간의 첫 항목입니다. 끝나면 CSV(값 + 전체 스펙트럼)로 저장합니다.", "hint", wrap=True))

        area, _ = scroll_column(conn, pos, scan)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(area)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self._load_default_cal()

    def _load_default_cal(self):
        try:
            from ..hardware import piak10
            path = piak10.find_latest_calibration()
            self.cal = piak10.load_calibration(path) if path else piak10.FALLBACK_CALIBRATION
            self.lbl_cal.setText(f"보정: {Path(path).name if path else '기본값'} · {self.cal.nm_per_step:.3f} nm/step")
        except Exception as exc:
            self.lbl_cal.setText(f"보정 파일 오류: {exc}")

    def _pick_cal(self):
        path, _ = QFileDialog.getOpenFileName(self, "PIAK10 보정 파일", "", "JSON (*.json)")
        if path:
            from ..hardware import piak10
            try:
                self.cal = piak10.load_calibration(path)
                self.lbl_cal.setText(f"보정: {Path(path).name} · {self.cal.nm_per_step:.3f} nm/step")
            except Exception as exc:
                QMessageBox.warning(self, "PIAK10", str(exc))

    def _controller(self):
        if self.ctrl is None:
            from ..hardware.piak10 import Piak10Controller
            self.ctrl = Piak10Controller()
        return self.ctrl

    def _find(self):
        try:
            devs = self._controller().list_devices()
            self.dev.clear()
            self.dev.addItems(devs)
            if not devs:
                QMessageBox.information(self, "PIAK10", "KIM001/KIM101 장치를 찾지 못했습니다.")
        except Exception as exc:
            QMessageBox.warning(self, "PIAK10", f"Kinesis를 불러오지 못했습니다:\n{exc}")

    def _toggle(self):
        try:
            c = self._controller()
            if c.is_connected:
                self.timer.stop()
                c.disconnect()
                self.light.set_state("off")
                self.light._text.setText("미연결")
                self.btn_conn.setText("연결")
                return
            c.connect(self.dev.currentText().strip(), self.channel.value())
            self.light.set_state("ok")
            self.light._text.setText(self.dev.currentText())
            self.btn_conn.setText("연결 끊기")
            self.timer.start(300)
        except Exception as exc:
            QMessageBox.warning(self, "PIAK10", str(exc))

    def _cmd(self, fn):
        if self.ctrl is None or not self.ctrl.is_connected:
            return
        try:
            fn()
        except Exception as exc:
            QMessageBox.warning(self, "PIAK10", str(exc))

    def _poll(self):
        try:
            p = self.ctrl.position()
            um = self.cal.distance_um(p) if self.cal else float("nan")
            self.lbl_pos.setText(f"{p:,d} step ≈ {um:,.3f} µm")
        except Exception:
            pass

    def _scan(self):
        if self.worker is not None:
            self.worker.stop()
            return
        if self.ctrl is None or not self.ctrl.is_connected or not self.dm.cam_connected:
            QMessageBox.warning(self, "PIAK10", "PIAK10과 카메라를 먼저 연결하세요.")
            return
        lo, hi, st = self.s0.value(), self.s1.value(), self.ds.value()
        positions = list(range(lo, hi + 1, st)) if hi >= lo else []
        if not positions:
            return
        self._was_live = self.dm.live_running
        self.dm.stop_live()
        self.rows = []
        self.worker = PiakScanWorker(self.ctrl, self.dm.cam, positions, self.settle.value(), self.avg.value(),
                                     self.approach.value(), self.dm.exposure)
        self.worker.point.connect(self._on_point)
        self.worker.ended.connect(self._done)
        self.btn_scan.setText("■ 중지")
        self.worker.start()

    def _on_point(self, i, steps, spec):
        waves = self.dm.waves(spec.size)
        vals = compute_values(self.defs.as_items(), waves, spec, self.dm.calibration.get("laser", 532.0))
        um = self.cal.distance_um(steps) if self.cal else float(steps)
        self.rows.append((steps, um, vals, spec))
        first = self.defs.items[0].uid if self.defs.items else None
        self.curve.setData([r[1] for r in self.rows], [r[2].get(first, np.nan) for r in self.rows])

    def _done(self, err):
        self.worker = None
        self.btn_scan.setText("▶ 1D 스캔")
        if err:
            QMessageBox.warning(self, "PIAK10", err.split("\n\n")[0])
        if self.rows:
            folder = Path(config.DEFAULT_DATA_DIR)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"PIAK10_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            waves = self.dm.waves(self.rows[0][3].size)
            items = self.defs.items
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["step", "distance_um"] + [d.name for d in items] + [f"{v:.3f}" for v in waves])
                for steps, um, vals, spec in self.rows:
                    w.writerow([steps, f"{um:.4f}"] + [f"{vals.get(d.uid, np.nan):.6g}" for d in items]
                               + [f"{v:.2f}" for v in spec])
            self.log.emit(f"PIAK10 스캔 저장: {path}")
        if getattr(self, "_was_live", False):
            self.dm.start_live()

    def shutdown(self):
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)
        if self.ctrl is not None and self.ctrl.is_connected:
            self.ctrl.disconnect()


# ====================================================================== Vision
class VisionPanel(QWidget):
    log = pyqtSignal(str)

    def __init__(self, dm, mapping_tab):
        super().__init__()
        from ..hardware import vision
        self.vision = vision
        self.dm, self.mapping_tab = dm, mapping_tab
        self.worker = None
        self.csn = None
        self.frame_size = None
        self.current_objective = None
        self.pending = None
        self.sent_objective = None
        cal_path = config.USER_DIR / "vision_calibration.json"
        if not cal_path.exists():
            cal_path = Path(__file__).resolve().parent.parent / "setups" / "vision_calibration.json"
        self.cal = vision.CalibrationStore(cal_path)

        self.view = make_plot()
        self.view.hideAxis("left")
        self.view.hideAxis("bottom")
        self.view.setAspectLocked(True)
        self.view.invertY(True)
        self.view.setMinimumHeight(170)
        self.img = pg.ImageItem(axisOrder="row-major")
        self.view.addItem(self.img)
        self.roi = pg.RectROI([100, 100], [200, 150], pen=pg.mkPen(theme.ACCENT, width=2))
        self.view.addItem(self.roi)

        cam = Section("Vision 카메라")
        self.light = StatusLight("꺼짐")
        self.btn_cam = button("켜기", "primary")
        self.btn_cam.clicked.connect(self._toggle_cam)
        self.auto = check("자동 밝기", True)
        self.auto.toggled.connect(lambda on: self.worker and self.worker.set_auto_brightness(on))
        cam.add_layout(hbox(self.light, None, self.auto, self.btn_cam))
        cam.add(self.view)
        self.scale_objective = combo(["20X", "100X"], tooltip="µm/px 보정에 쓸 대물렌즈")
        self.lbl_scale = label("", "muted")
        self.scale_objective.currentIndexChanged.connect(self._update_scale)
        cam.add_layout(hbox(label("배율", "muted"), self.scale_objective, self.lbl_scale))
        b_send = button("선택 영역 → 맵핑 영역", "primary")
        b_send.clicked.connect(self.send_area)
        cam.add(label("영상 오른쪽 = +X, 위 = +Y. 현재 스테이지 XY를 영상 중심으로 봅니다.", "hint", wrap=True))
        cam.add(b_send)

        obj = Section("대물렌즈 (CSN210)")
        self.csn_light = StatusLight("미연결")
        b_csn = button("연결")
        b_csn.clicked.connect(self._csn_connect)
        b_home = button("Home")
        b_home.clicked.connect(lambda: self.csn and self.csn.request("home"))
        b20, b100 = button("20X (1)"), button("100X (2)")
        b20.clicked.connect(lambda: self._objective("20X"))
        b100.clicked.connect(lambda: self._objective("100X"))
        self.lbl_obj = label("현재: 알 수 없음", "muted", wrap=True)
        obj.add_layout(hbox(self.csn_light, None, b_csn, b_home))
        obj.add_layout(hbox(b20, b100))
        obj.add(self.lbl_obj)
        obj.add(label("교체가 끝나면 XYZ 오프셋(100X→20X: X +68, Y +31, Z −72 µm)을 자동으로 보정하고, "
                      "Vision에서 보낸 맵핑 영역도 같이 옮깁니다.", "hint", wrap=True))

        area, _ = scroll_column(cam, obj)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(area)
        self._update_scale()

    def _update_scale(self):
        s = self.cal.average_scale(self.scale_objective.currentText())
        self.lbl_scale.setText(f"{s:.4f} µm/px" if s else "보정 없음")

    def _toggle_cam(self):
        if self.worker is not None:
            self.worker.request_stop()
            self.worker.wait(3000)
            self.worker = None
            self.btn_cam.setText("켜기")
            self.light.set_state("off")
            return
        mode = "ic4" if self.vision.ic4 is not None else "simulation"
        self.worker = self.vision.CameraWorker(mode, auto_brightness=self.auto.isChecked())
        self.worker.frame_ready.connect(self._frame)
        self.worker.connection_changed.connect(lambda ok, msg: (self.light.set_state("ok" if ok else "off"),
                                                                self.light._text.setText(msg)))
        self.worker.acquisition_error.connect(lambda m: self.log.emit(f"Vision: {m}"))
        self.worker.start()
        self.btn_cam.setText("끄기")

    def _frame(self, rgb):
        a = np.asarray(rgb)
        self.frame_size = (a.shape[1], a.shape[0])
        self.img.setImage(a, autoLevels=False, levels=(0, 255))

    def send_area(self):
        if self.frame_size is None:
            QMessageBox.information(self, "Vision", "카메라 영상이 있어야 영역을 바꿀 수 있습니다.")
            return
        scale = self.cal.average_scale(self.scale_objective.currentText())
        if not scale:
            QMessageBox.warning(self, "Vision", "이 배율의 µm/px 보정이 없습니다.")
            return
        (x0, y0), (w, h) = self.roi.pos(), self.roi.size()
        try:
            r = self.vision.roi_to_mapping_ranges((x0, y0, x0 + w, y0 + h), self.frame_size, scale)
            ax, ay, _ = self.dm.pos
            b = self.vision.translate_mapping_xy_bounds(r, ax, ay, decimals=1)
        except ValueError as exc:
            QMessageBox.warning(self, "Vision", str(exc))
            return
        self.mapping_tab.set_area(b["x_start"], b["x_end"], b["y_start"], b["y_end"])
        self.sent_objective = self.current_objective or self.scale_objective.currentText()
        self.log.emit(f"Vision 영역 → 맵핑 X {b['x_start']}~{b['x_end']}, Y {b['y_start']}~{b['y_end']} µm")

    # ---------------------------------------------------------------- CSN210
    def _csn_connect(self):
        if self.vision.csn210_vendor_app_running():
            QMessageBox.warning(self, "CSN210", "CSN210_Control.exe를 종료한 뒤 다시 시도하세요.")
            return
        if self.csn is None:
            self.csn = self.vision.CSN210Worker()
            self.csn.connection_changed.connect(lambda ok, info: self.csn_light.set_state("ok" if ok else "off"))
            self.csn.snapshot_ready.connect(self._snapshot)
            self.csn.command_finished.connect(self._csn_done)
        self.csn.request("connect")

    def _snapshot(self, snap):
        self.current_objective = self.vision.CSN_POSITION_TO_OBJECTIVE.get(snap.position_code)
        self.lbl_obj.setText(f"현재: {snap.position_text} ({self.current_objective or '?'})"
                             + (" · 충돌 감지!" if snap.collision else ""))
        if self.current_objective:
            self.scale_objective.setCurrentText(self.current_objective)

    def _objective(self, target):
        if self.csn is None:
            QMessageBox.information(self, "대물렌즈", "CSN210을 먼저 연결하세요.")
            return
        if self.current_objective is None:
            QMessageBox.warning(self, "대물렌즈", "현재 대물렌즈를 알 수 없습니다. Home 후 다시 시도하세요.")
            return
        if self.current_objective == target:
            return
        self.pending = (self.current_objective, target)
        self.csn.request("position1" if target == "20X" else "position2")

    def _csn_done(self, cmd, ok, msg):
        if not ok:
            self.log.emit(f"CSN210 {cmd} 실패: {msg}")
            self.pending = None
            return
        if cmd in ("position1", "position2") and self.pending:
            src, dst = self.pending
            self.pending = None
            dx, dy, dz = self.vision.objective_stage_delta_um(src, dst)
            if self.dm.stage_connected:
                self.dm.stage_cmd("대물렌즈 오프셋", lambda: self.dm.stage.move_relative(dx, dy, dz))
            else:
                QMessageBox.critical(self, "대물렌즈", "대물렌즈는 바뀌었지만 스테이지가 연결되어 있지 않아 오프셋을 보정하지 못했습니다.")
            if self.sent_objective == src:
                t = self.mapping_tab
                b = self.vision.translate_mapping_xy_bounds(
                    {"x_start": t.x_start.value(), "x_end": t.x_end.value(),
                     "y_start": t.y_start.value(), "y_end": t.y_end.value()}, dx, dy, decimals=1)
                t.set_area(b["x_start"], b["x_end"], b["y_start"], b["y_end"])
                self.sent_objective = dst
            self.log.emit(f"대물렌즈 {src} → {dst}: X {dx:+.1f}, Y {dy:+.1f}, Z {dz:+.1f} µm 보정")

    def shutdown(self):
        if self.worker is not None:
            self.worker.request_stop()
            self.worker.wait(3000)
        if self.csn is not None:
            self.csn.shutdown()
