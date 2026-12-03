"""main.py의 모든 기능에 PIAK10 레이저 위치 스캔 탭을 더한 실행 파일."""
import csv
import os
import sys
import time

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QThread, QTimer, Qt, pyqtSignal
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QProgressBar,
                             QPushButton, QSpinBox, QVBoxLayout, QWidget)

from main import MainWindow
from piak10_controller import (FALLBACK_CALIBRATION, Piak10Controller, Piak10Error,
                               find_latest_calibration, load_calibration)
from raman_math import apply_gaussian_1d, remove_als_baseline


class PiakScanWorker(QThread):
    point_signal = pyqtSignal(object)
    error_signal = pyqtSignal(str)
    scan_finished = pyqtSignal(bool)

    def __init__(self, main_window, piak, params):
        super().__init__()
        self.main_window = main_window
        self.piak = piak
        self.params = params
        self.is_running = True

    def stop(self):
        self.is_running = False

    def _cancelled(self):
        return not self.is_running

    def _approach(self, target, direction=1):
        """스캔 방향(direction: +1 정방향, -1 역방향)과 같은 방향으로 목표 위치에 접근한다."""
        backlash = self.params["approach_steps"] * direction
        if backlash != 0 and not self.piak.move_to(target - backlash, self._cancelled):
            return False
        return self.piak.move_to(target, self._cancelled)

    def _grab(self):
        cam = self.main_window.cam
        deadline = time.monotonic() + self.params["exposure"] + 2.0
        while self.is_running and time.monotonic() < deadline:
            frame = cam.grab_frame()
            if frame is not None and hasattr(frame, "ndim"):
                return frame
            self.msleep(10)
        if self.is_running:
            raise TimeoutError("카메라 프레임을 받지 못했습니다.")
        return None

    def _acquire_spectrum(self):
        # 이동 중 노출이 시작됐을 수 있는 프레임과 버퍼에 남은 프레임은 버린다.
        for _ in range(2):
            if self._grab() is None:
                return None
        frames = []
        for _ in range(self.params["frames"]):
            frame = self._grab()
            if frame is None:
                return None
            frames.append(np.sum(frame, axis=0) if frame.ndim == 2 else frame)
        return np.mean(frames, axis=0)

    def _process(self, spectrum):
        params = self.params
        if params["use_gaussian"]:
            spectrum = apply_gaussian_1d(spectrum, sigma=1.5)
        if params["use_ml"]:
            spectrum = self.main_window.spectrum_view.ml_processor.enhance_spectrum(spectrum)
        if params["use_als"]:
            spectrum = remove_als_baseline(spectrum, lam=1e4, p=0.01, niter=5)
        return spectrum

    def _x_axis(self, length):
        view = self.main_window.spectrum_view
        if len(view.x_axis) != length:
            return view.calibration_func(np.arange(length))
        return view.x_axis

    def _temperatures(self, x_axis, spectrum):
        temperatures = {}
        for pair in self.params["pairs"]:
            try:
                value = pair.update_temperature(x_axis, spectrum, is_mapping=True)
            except RuntimeError:  # 스캔 중 Pair가 삭제된 경우
                value = None
            temperatures[pair.pair_id] = np.nan if value is None else value
        return temperatures

    def _settle(self):
        end = time.monotonic() + self.params["settle"]
        while self.is_running and time.monotonic() < end:
            self.msleep(10)

    def run(self):
        cam = self.main_window.cam
        owns_capture = not self.params["was_measuring"]
        completed = False
        try:
            if owns_capture:
                cam.start_capture()
            steps = self.params["steps"]
            if self._approach(steps[0], self.params["direction"]):
                for index, target in enumerate(steps):
                    if not self.is_running:
                        break
                    if index > 0 and not self.piak.move_to(target, self._cancelled):
                        break
                    self._settle()
                    if not self.is_running:
                        break
                    spectrum = self._acquire_spectrum()
                    if spectrum is None:
                        break
                    processed = self._process(spectrum)
                    x_axis = self._x_axis(len(processed))
                    self.point_signal.emit({
                        "index": index,
                        "steps": target,
                        "position": self.piak.position(),
                        "temperatures": self._temperatures(x_axis, processed),
                        "x_axis": x_axis,
                        "raw": spectrum,
                        "processed": processed,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    })
                completed = self.is_running
                if completed and self.params["return_zero"]:
                    self._approach(0)
        except Exception as e:
            self.is_running = False
            self.piak.stop()
            self.error_signal.emit(str(e))
        finally:
            if owns_capture:
                cam.stop_capture()
            self.scan_finished.emit(completed)


class PiakScanViewWidget(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.piak = Piak10Controller()
        self.calibration = FALLBACK_CALIBRATION
        self.zero_set = False
        self.worker = None
        self.records = []
        self.curves = {}

        layout = QHBoxLayout(self)
        left = QWidget()
        left.setFixedWidth(400)
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self._build_connection_group())
        left_layout.addWidget(self._build_calibration_group())
        left_layout.addWidget(self._build_manual_group())
        left_layout.addWidget(self._build_scan_group())
        left_layout.addStretch()
        layout.addWidget(left)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setLabel("left", "Temperature (℃)")
        self.plot_widget.setLabel("bottom", "Distance from zero (μm)")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.addLegend()
        layout.addWidget(self.plot_widget, 1)

        self.position_timer = QTimer(self)
        self.position_timer.timeout.connect(self.update_position)

        path = find_latest_calibration()
        if path:
            self.apply_calibration_file(path)
        else:
            self.show_calibration()
        self.update_scan_preview()
        self.refresh_devices()
        self.update_controls()

    def _build_connection_group(self):
        group = QGroupBox("PIAK10 연결")
        grid = QGridLayout(group)
        self.combo_serial = QComboBox()
        self.combo_channel = QComboBox()
        self.combo_channel.addItems(["1", "2", "3", "4"])
        self.btn_refresh = QPushButton("검색")
        self.btn_refresh.clicked.connect(self.refresh_devices)
        self.btn_connect = QPushButton("연결")
        self.btn_connect.clicked.connect(self.toggle_connection)
        self.lbl_position = QLabel("위치: -- step")
        self.lbl_position.setStyleSheet("color: #00e5ff; font-weight: bold;")
        grid.addWidget(QLabel("S/N:"), 0, 0)
        grid.addWidget(self.combo_serial, 0, 1)
        grid.addWidget(self.btn_refresh, 0, 2)
        grid.addWidget(QLabel("채널:"), 1, 0)
        grid.addWidget(self.combo_channel, 1, 1)
        grid.addWidget(self.btn_connect, 1, 2)
        grid.addWidget(self.lbl_position, 2, 0, 1, 3)
        return group

    def _build_calibration_group(self):
        group = QGroupBox("Step 캘리브레이션 (actuator 1)")
        box = QVBoxLayout(group)
        self.lbl_calibration = QLabel()
        self.lbl_calibration.setWordWrap(True)
        self.btn_calibration = QPushButton("캘리브레이션 파일 선택")
        self.btn_calibration.clicked.connect(self.choose_calibration)
        box.addWidget(self.lbl_calibration)
        box.addWidget(self.btn_calibration)
        return group

    def _build_manual_group(self):
        group = QGroupBox("수동 이동 / 0점")
        grid = QGridLayout(group)
        self.spin_jog = QSpinBox()
        self.spin_jog.setRange(1, 100000)
        self.spin_jog.setValue(100)
        self.spin_jog.setSuffix(" step")
        self.btn_jog_minus = QPushButton("◀ −")
        self.btn_jog_plus = QPushButton("+ ▶")
        self.btn_motion_stop = QPushButton("정지")
        self.btn_zero = QPushButton("현재 위치를 0점으로 설정")
        self.btn_zero.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold;")
        self.btn_go_zero = QPushButton("0점으로 복귀")
        self.btn_jog_minus.clicked.connect(lambda: self.jog(-1))
        self.btn_jog_plus.clicked.connect(lambda: self.jog(1))
        self.btn_motion_stop.clicked.connect(self.stop_motion)
        self.btn_zero.clicked.connect(self.set_zero)
        self.btn_go_zero.clicked.connect(self.go_zero)
        grid.addWidget(self.btn_jog_minus, 0, 0)
        grid.addWidget(self.spin_jog, 0, 1)
        grid.addWidget(self.btn_jog_plus, 0, 2)
        grid.addWidget(self.btn_zero, 1, 0, 1, 3)
        grid.addWidget(self.btn_go_zero, 2, 0, 1, 2)
        grid.addWidget(self.btn_motion_stop, 2, 2)
        return group

    @staticmethod
    def _distance_spin(value, minimum=-10000.0, maximum=10000.0):
        spin = QDoubleSpinBox()
        spin.setDecimals(3)
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setSuffix(" μm")
        return spin

    def _build_scan_group(self):
        group = QGroupBox("거리별 온도 스캔 (0점 기준)")
        form = QFormLayout(group)
        self.spin_start = self._distance_spin(0.0)
        self.spin_end = self._distance_spin(10.0)
        self.spin_step = self._distance_spin(0.5, 0.001, 10000.0)
        self.spin_settle = QDoubleSpinBox()
        self.spin_settle.setRange(0.0, 60.0)
        self.spin_settle.setValue(0.3)
        self.spin_settle.setSuffix(" s")
        self.spin_frames = QSpinBox()
        self.spin_frames.setRange(1, 1000)
        self.spin_frames.setValue(10)
        self.spin_approach = QSpinBox()
        self.spin_approach.setRange(0, 10000)
        self.spin_approach.setValue(200)
        self.spin_approach.setSuffix(" step")
        self.combo_direction = QComboBox()
        self.combo_direction.addItems(["정방향 (시작 → 끝)", "역방향 (끝 → 시작)"])
        self.combo_direction.currentIndexChanged.connect(self.update_scan_preview)
        self.chk_return = QCheckBox("완료 후 0점으로 복귀")
        self.chk_return.setChecked(True)
        self.lbl_preview = QLabel()
        self.lbl_preview.setWordWrap(True)
        self.btn_scan = QPushButton("▶ 스캔 시작")
        self.btn_scan.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        self.btn_scan.clicked.connect(self.toggle_scan)
        self.progress = QProgressBar()
        self.btn_save = QPushButton("💾 CSV로 저장")
        self.btn_save.clicked.connect(self.save_csv)

        for spin in (self.spin_start, self.spin_end, self.spin_step):
            spin.valueChanged.connect(self.update_scan_preview)
        form.addRow("시작 거리:", self.spin_start)
        form.addRow("끝 거리:", self.spin_end)
        form.addRow("간격:", self.spin_step)
        form.addRow("정착 시간:", self.spin_settle)
        form.addRow("포인트당 프레임:", self.spin_frames)
        form.addRow("스캔 방향:", self.combo_direction)
        form.addRow("사전 접근 거리:", self.spin_approach)
        form.addRow(self.chk_return)
        form.addRow(self.lbl_preview)
        form.addRow(self.btn_scan)
        form.addRow(self.progress)
        form.addRow(self.btn_save)
        return group

    def settings_widgets(self):
        return {
            "channel": self.combo_channel,
            "jog_steps": self.spin_jog,
            "start_um": self.spin_start,
            "end_um": self.spin_end,
            "step_um": self.spin_step,
            "settle_s": self.spin_settle,
            "frames": self.spin_frames,
            "approach_steps": self.spin_approach,
            "direction": self.combo_direction,
            "return_zero": self.chk_return,
        }

    # --- 캘리브레이션 ---------------------------------------------------
    def apply_calibration_file(self, path):
        try:
            self.calibration = load_calibration(path)
        except (OSError, ValueError, KeyError, TypeError) as e:
            QMessageBox.warning(self, "캘리브레이션 오류", f"{path}\n{e}")
        self.show_calibration()
        self.update_scan_preview()

    def choose_calibration(self):
        path, _ = QFileDialog.getOpenFileName(self, "PIAK10 캘리브레이션", os.path.dirname(find_latest_calibration() or ""),
                                              "PIAK10 Map (*.json)")
        if path:
            self.apply_calibration_file(path)

    def show_calibration(self):
        c = self.calibration
        residual = "" if np.isnan(c.residual_max_nm) else f"<br>선형 잔차 최대: {c.residual_max_nm:.0f} nm"
        self.lbl_calibration.setText(
            f"{c.source}<br>"
            f"X: {c.nm_per_step_x:.3f} nm/step ({c.px_per_step_x:.5f} px/step)<br>"
            f"Y: {c.nm_per_step_y:.3f} nm/step ({c.px_per_step_y:.5f} px/step)<br>"
            f"<b>합성: {c.nm_per_step:.3f} nm/step</b><br>"
            f"측정 범위: {c.min_steps} ~ {c.max_steps} step{residual}")

    # --- 장치 제어 ------------------------------------------------------
    def refresh_devices(self):
        current = self.combo_serial.currentText()
        self.combo_serial.clear()
        try:
            self.combo_serial.addItems(self.piak.list_devices())
        except (OSError, Piak10Error) as e:
            print(f"[PIAK10] 장치 검색 실패: {e}")
        index = self.combo_serial.findText(current)
        if index >= 0:
            self.combo_serial.setCurrentIndex(index)

    def toggle_connection(self):
        try:
            if self.piak.is_connected:
                self.position_timer.stop()
                self.piak.disconnect()
                self.zero_set = False
                self.lbl_position.setText("위치: -- step")
            else:
                serial = self.combo_serial.currentText()
                if not serial:
                    QMessageBox.warning(self, "PIAK10", "연결할 장치가 없습니다. 검색을 눌러주세요.")
                    return
                self.piak.connect(serial, int(self.combo_channel.currentText()))
                self.position_timer.start(200)
        except (OSError, Piak10Error) as e:
            QMessageBox.warning(self, "PIAK10", str(e))
        self.update_controls()

    def update_position(self):
        steps = self.piak.position()
        text = f"위치: {steps} step"
        if self.zero_set:
            text += f"  |  0점에서 {self.calibration.distance_um(steps):+.3f} μm"
        else:
            text += "  |  0점 미설정"
        self.lbl_position.setText(text)

    def _run_command(self, command, *args):
        try:
            command(*args)
        except Piak10Error as e:
            QMessageBox.warning(self, "PIAK10", str(e))

    def jog(self, direction):
        self._run_command(self.piak.move_relative, direction * self.spin_jog.value())

    def stop_motion(self):
        self._run_command(self.piak.stop)

    def go_zero(self):
        self._run_command(self.piak.start_move_absolute, 0)

    def set_zero(self):
        if self.piak.is_moving():
            QMessageBox.warning(self, "PIAK10", "이동이 끝난 뒤 0점을 설정하세요.")
            return
        try:
            self.piak.zero()
        except Piak10Error as e:
            QMessageBox.warning(self, "PIAK10", str(e))
            return
        self.zero_set = True
        self.update_controls()

    def _is_scanning(self):
        return self.worker is not None and self.worker.isRunning()

    def update_controls(self):
        connected = self.piak.is_connected
        scanning = self._is_scanning()
        self.btn_connect.setText("연결 해제" if connected else "연결")
        self.btn_connect.setEnabled(not scanning)
        self.btn_refresh.setEnabled(not connected)
        self.combo_serial.setEnabled(not connected)
        self.combo_channel.setEnabled(not connected)
        self.btn_calibration.setEnabled(not scanning)
        for widget in (self.btn_jog_minus, self.btn_jog_plus, self.btn_zero, self.btn_go_zero, self.spin_jog):
            widget.setEnabled(connected and not scanning)
        self.btn_motion_stop.setEnabled(connected and not scanning)
        self.btn_scan.setEnabled(scanning or (connected and self.zero_set))
        self.btn_save.setEnabled(not scanning and bool(self.records))
        for widget in (self.spin_start, self.spin_end, self.spin_step, self.spin_settle, self.spin_frames,
                       self.spin_approach, self.combo_direction, self.chk_return):
            widget.setEnabled(not scanning)
        self.btn_scan.setText("⏹ 스캔 중단" if scanning else "▶ 스캔 시작")
        color = "#f44336" if scanning else "#4CAF50"
        self.btn_scan.setStyleSheet(f"background-color: {color}; color: white; font-weight: bold;")

    # --- 스캔 -----------------------------------------------------------
    def scan_steps(self):
        start, end, step = self.spin_start.value(), self.spin_end.value(), self.spin_step.value()
        if end <= start:
            return []
        count = int(round((end - start) / step)) + 1
        distances = start + np.arange(count) * step
        steps = [self.calibration.steps_for_distance(d) for d in distances]
        return sorted(set(steps), reverse=self.scan_direction() < 0)

    def scan_direction(self):
        return -1 if self.combo_direction.currentIndex() == 1 else 1

    def update_scan_preview(self):
        steps = self.scan_steps()
        if not steps:
            self.lbl_preview.setText("<span style='color:#ff9800'>끝 거리는 시작 거리보다 커야 합니다.</span>")
            return
        c = self.calibration
        text = f"{len(steps)} 포인트"
        if len(steps) > 1:
            spacing = abs(steps[1] - steps[0])
            text += f", 간격 {spacing} step ({spacing * c.nm_per_step / 1000:.3f} μm)"
        if min(steps) < c.min_steps or max(steps) > c.max_steps:
            text += "<br><span style='color:#ff9800'>캘리브레이션 측정 범위를 벗어납니다.</span>"
        if self.scan_direction() < 0:
            text += ("<br><span style='color:#ff9800'>역방향: 캘리브레이션은 정방향만 측정되어 있어 "
                     "거리는 정방향 nm/step으로 환산한 값입니다.</span>")
        self.lbl_preview.setText(text)

    def toggle_scan(self):
        if self._is_scanning():
            self.worker.stop()
            self.btn_scan.setEnabled(False)
        else:
            self.start_scan()

    def _scan_blocker(self):
        mw = self.main_window
        if not self.piak.is_connected or not self.zero_set:
            return "PIAK10을 연결하고 0점을 먼저 설정하세요."
        if not mw.cam.is_connected:
            return "카메라를 먼저 연결하세요."
        if not mw.spectrum_view.is_calibrated:
            return "온도 계산에는 Raman shift 보정이 필요합니다. 스펙트럼 축 보정을 먼저 적용하세요."
        if not mw.control_panel.active_pairs:
            return "온도를 계산할 Temp Pair를 하나 이상 추가하세요."
        if not self.scan_steps():
            return "끝 거리는 시작 거리보다 커야 합니다."
        return None

    def start_scan(self):
        blocker = self._scan_blocker()
        if blocker:
            QMessageBox.warning(self, "스캔 시작 불가", blocker)
            return
        mw = self.main_window
        try:
            exposure = float(mw.control_panel.exposure_input.text())
        except ValueError:
            QMessageBox.warning(self, "스캔 시작 불가", "노출 시간 값이 올바르지 않습니다.")
            return

        steps = self.scan_steps()
        c = self.calibration
        if min(steps) < c.min_steps or max(steps) > c.max_steps:
            reply = QMessageBox.question(
                self, "캘리브레이션 범위 초과",
                f"스캔 범위({min(steps)} ~ {max(steps)} step)가 캘리브레이션 측정 범위"
                f"({c.min_steps} ~ {c.max_steps} step)를 벗어납니다.\n계속하시겠습니까?")
            if reply != QMessageBox.StandardButton.Yes:
                return

        self.records = []
        self.scan_direction_label = "reverse" if self.scan_direction() < 0 else "forward"
        self.plot_widget.clear()
        self.plot_widget.addLegend()
        self.curves = {}
        pairs = list(mw.control_panel.active_pairs)
        for pair in pairs:
            self.curves[pair.pair_id] = self.plot_widget.plot(
                pen=pg.mkPen(pair.color_hex, width=2), symbol="o", symbolSize=6, symbolBrush=pair.color_hex,
                name=f"Pair {pair.pair_id}")
        self.pair_ids = [pair.pair_id for pair in pairs]
        self.progress.setRange(0, len(steps))
        self.progress.setValue(0)

        was_measuring = mw.is_measuring
        mw.live_view.timer.stop()
        view = mw.spectrum_view
        self.worker = PiakScanWorker(mw, self.piak, {
            "steps": steps,
            "pairs": pairs,
            "exposure": exposure,
            "frames": self.spin_frames.value(),
            "settle": self.spin_settle.value(),
            "approach_steps": self.spin_approach.value(),
            "direction": self.scan_direction(),
            "return_zero": self.chk_return.isChecked(),
            "was_measuring": was_measuring,
            "use_gaussian": view.chk_filter.isChecked(),
            "use_ml": view.chk_ml.isChecked(),
            "use_als": view.chk_als.isChecked(),
        })
        self.worker.point_signal.connect(self.on_point)
        self.worker.error_signal.connect(lambda message: QMessageBox.critical(self, "스캔 오류", message))
        self.worker.scan_finished.connect(self.on_scan_finished)
        mw.control_panel.setEnabled(False)
        self.worker.start()
        self.update_controls()

    def on_point(self, point):
        c = self.calibration
        steps = point["steps"]
        x_um, y_um = c.xy_um(steps)
        point.update(x_um=x_um, y_um=y_um, distance_um=c.distance_um(steps))
        self.records.append(point)
        self.progress.setValue(point["index"] + 1)

        distances = np.array([r["distance_um"] for r in self.records])
        for pair_id, curve in self.curves.items():
            temperatures = np.array([r["temperatures"][pair_id] for r in self.records])
            valid = ~np.isnan(temperatures)
            curve.setData(distances[valid], temperatures[valid])

        view = self.main_window.spectrum_view
        view.current_y_data = point["processed"]
        view.spectrum_line.setData(point["x_axis"], point["processed"])

    def on_scan_finished(self, _completed):
        if self.worker is not None:
            self.worker.wait()
        mw = self.main_window
        mw.control_panel.setEnabled(True)
        if mw.is_measuring:
            mw.live_view.timer.start(50)
        self.update_controls()

    def save_csv(self):
        if not self.records:
            return
        default_name = f"piak10_temperature_scan_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "PIAK10 스캔 저장", default_name, "CSV Files (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["Point", "Command(step)", "Counter(step)", "X(um)", "Y(um)", "Distance(um)"]
                                + [f"Pair {pair_id} Temp(C)" for pair_id in self.pair_ids] + ["Timestamp", "Direction"])
                for r in self.records:
                    writer.writerow([r["index"] + 1, r["steps"], r["position"], f"{r['x_um']:.4f}", f"{r['y_um']:.4f}",
                                     f"{r['distance_um']:.4f}"]
                                    + [f"{r['temperatures'][pair_id]:.2f}" for pair_id in self.pair_ids]
                                    + [r["timestamp"], self.scan_direction_label])

            spectra_path = os.path.splitext(path)[0] + "_spectra.csv"
            with open(spectra_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["Distance(um)"] + list(self.records[0]["x_axis"]))
                for r in self.records:
                    writer.writerow([f"{r['distance_um']:.4f}"] + list(r["raw"]))
        except OSError as e:
            QMessageBox.warning(self, "저장 실패", str(e))

    def shutdown(self):
        self.position_timer.stop()
        if self._is_scanning():
            self.worker.stop()
            self.worker.wait(30000)
        self.piak.disconnect()


class PiakMainWindow(MainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Raman Thermography Pro + PIAK10 Position Scan")
        self.piak_view = PiakScanViewWidget(self)
        self.tabs.addTab(self.piak_view, "🎯 PIAK10 Position Scan")
        self.load_settings()

    def _settings_widgets(self):
        widgets = super()._settings_widgets()
        if hasattr(self, "piak_view"):
            widgets["piak10"] = self.piak_view.settings_widgets()
        return widgets

    def closeEvent(self, event):
        self.piak_view.shutdown()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PiakMainWindow()
    window.show()
    sys.exit(app.exec())
