import sys
import app_diagnostics
import os
import serial.tools.list_ports
import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QTabWidget,
                             QGroupBox, QFormLayout, QLineEdit, QComboBox,
                             QRadioButton, QGridLayout, QScrollArea, QDoubleSpinBox,
                             QSpinBox, QSplitter, QCheckBox, QMessageBox, QListWidget,
                             QProgressBar, QListWidgetItem, QSizePolicy)
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QImage, QPixmap, QColor, QBrush
from PyQt6.QtCore import QThread, pyqtSignal
import pyqtgraph.exporters
from PyQt6.QtWidgets import QFileDialog
import time
import csv
import json
from calibration_settings import DEFAULT_SETTINGS, SETTINGS_PATH, load_settings, save_settings, validate_settings
import threading
from homoepi_storage import HomoepiSession

# 커스텀 모듈
from camera_controller import CameraController
from stage_controller import PiezoController
from raman_math import remove_als_baseline, calculate_temperature, apply_gaussian_1d, calibrate_raman_axis_quadratic
from Machine_Leaning.raman_peaknet_api import RamanPeakNet
import pandas as pd
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit


def defer_until_worker_finished(owner, worker, callback, key):
    """Keep the worker alive and poll completion without blocking Qt's event loop."""
    if worker is None or not worker.isRunning():
        return False
    if getattr(owner, key, None) is None:
        timer = QTimer(owner)
        setattr(owner, key, timer)
        started = time.monotonic()
        def poll():
            if worker.isRunning():
                if time.monotonic() - started > 15 and not getattr(timer, '_reported', False):
                    timer._reported = True
                    app_diagnostics.logging.warning('Still stopping %s after 15s', key)
                    app_diagnostics.faulthandler.dump_traceback(file=app_diagnostics._stacks, all_threads=True)
                return
            timer.stop()
            setattr(owner, key, None)
            timer.deleteLater()
            callback()
        timer.timeout.connect(poll)
        timer.start(100)
    return True


class DeviceShutdownWorker(QThread):
    def __init__(self, window):
        super().__init__(window)
        self.window = window

    def run(self):
        for name, action in (('camera disconnect', self.window.cam.disconnect),
                             ('DCAM uninitialize', self.window.cam.uninitialize_dcam),
                             ('stage disconnect', self.window.stage.disconnect)):
            try:
                app_diagnostics.logging.info('Shutdown: %s', name)
                action()
            except Exception:
                app_diagnostics.logging.exception('Shutdown failed: %s', name)


class RamanPeakNetProcessor:
    """최신 PeakNet 추론을 GUI의 스펙트럼 재구성 경로로 연결한다.

    라이브 뷰와 맵 워커가 하나의 모델을 공유하므로 추론은 직렬화한다.
    입력 규격을 만족하지 못하거나 추론이 실패하면 GUI를 중단하지 않고
    원본 스펙트럼으로 복귀한다.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self.net = None
        self.last_result = None
        self.last_error = None
        self._last_reported_error = None
        try:
            # 통합 가이드 권장대로 프로그램 시작 시 1회만 로드해 재사용한다.
            self.net = RamanPeakNet()
            print(f"Raman PeakNet {self.net.model_version} loaded on {self.net.device}")
        except Exception as exc:
            self._report_error(f"모델 로드 실패: {exc}")

    def _report_error(self, message):
        self.last_error = str(message)
        if self.last_error != self._last_reported_error:
            print(f"[Raman PeakNet] {self.last_error}")
            self._last_reported_error = self.last_error

    def reconstruct_spectrum(self, x_axis, spectrum, calibrated, return_result=False):
        raw = np.asarray(spectrum, dtype=float)

        def finish(output, result=None):
            self.last_result = result
            return (output, result) if return_result else output

        if not calibrated:
            self._report_error("라만 파수축 보정 전이므로 ML 추론을 건너뜁니다.")
            return finish(raw.copy())
        if self.net is None:
            self._report_error("모델이 로드되지 않아 ML 추론을 건너뜁니다.")
            return finish(raw.copy())

        x = np.asarray(x_axis, dtype=float)
        try:
            # analyze() 입력에는 평활화/배경 제거 전의 원자료만 전달한다.
            with self._lock:
                result = self.net.analyze(x, raw, reconstruct=True)
            result_x = np.asarray(result["x"], dtype=float)
            recon = np.asarray(result["recon"], dtype=float)
            # API는 x를 정렬하므로 재구성 결과를 GUI의 원래 축 순서로 돌린다.
            output = np.interp(x, result_x, recon)
            self.last_error = None
            self._last_reported_error = None
            return finish(output, result)
        except Exception as exc:
            self._report_error(f"추론 실패: {exc}")
            return finish(raw.copy())


def sigmoid(z, A, B, z0, k):
    return A + (B - A) / (1 + np.exp(-(z - z0) / (np.abs(k) + 1e-3)))


def interface_sigmoid(z, bg, amp, z_intf, w):
    return bg + amp / (1 + np.exp((z - z_intf) / (np.abs(w) + 1e-3)))


class VirtualChannel:
    def __init__(self, name, mode="integrate", center=450, width=15):
        self.name = name
        self.mode = mode
        self.center = center
        self.width = width

    def get_intensity(self, spectrum, x_axis):
        mask = (x_axis >= self.center - self.width / 2) & (x_axis <= self.center + self.width / 2)
        if not np.any(mask): return np.nan
        region_data = spectrum[mask]
        region_x = x_axis[mask]

        if self.mode == "integrate":
            return float(np.sum(region_data))
        elif self.mode == "max":
            return float(np.max(region_data))
        elif self.mode == "mean":
            return float(np.mean(region_data))
        elif self.mode == "position":
            idx = np.argmax(region_data)
            return float(region_x[idx])
        elif self.mode == "com":
            bg_subtracted = region_data - np.min(region_data)
            sum_val = np.sum(bg_subtracted)
            if sum_val <= 0: return np.nan
            return float(np.sum(bg_subtracted * region_x) / sum_val)
        else:
            return float(np.sum(region_data))


class CustomFormula:
    def __init__(self, name, expression):
        self.name = name
        self.expression = expression

    def evaluate(self, ch_values):
        try:
            expr = self.expression
            for ch_name in sorted(ch_values.keys(), key=len, reverse=True):
                val = ch_values[ch_name]
                if val is None or np.isnan(val): return np.nan
                expr = expr.replace(ch_name, str(val))
            return float(eval(expr, {"__builtins__": None}, {}))
        except Exception:
            return np.nan


class TempPair:
    def __init__(self, pair_id, main_window, ui_parent_layout, color_hex='#00e5ff'):
        self.pair_id = pair_id
        self.main_window = main_window
        self.color_hex = color_hex

        self.lbl_temp = QLabel(f"Pair {self.pair_id}: -- ℃")
        self.lbl_temp.setStyleSheet(f"""
            QLabel {{
                background-color: #2b2b2b; color: {self.color_hex}; 
                font-weight: bold; font-size: 14px; padding: 4px;
                border-radius: 4px; border: 1px solid #555555;
            }}
        """)

        anti_color = QColor(self.color_hex);
        anti_color.setAlpha(80)
        brush_anti = QBrush(anti_color, Qt.BrushStyle.BDiagPattern)
        pen_anti = pg.mkPen(color=self.color_hex, width=2, style=Qt.PenStyle.DashLine)

        stokes_color = QColor(self.color_hex);
        stokes_color.setAlpha(50)
        brush_stokes = QBrush(stokes_color, Qt.BrushStyle.SolidPattern)
        pen_stokes = pg.mkPen(color=self.color_hex, width=2, style=Qt.PenStyle.SolidLine)

        bg_color = QColor(self.color_hex);
        bg_color.setAlpha(30)
        brush_bg = QBrush(bg_color, Qt.BrushStyle.FDiagPattern)
        pen_bg = pg.mkPen(color=self.color_hex, width=1, style=Qt.PenStyle.DotLine)

        self.region_anti = pg.LinearRegionItem(values=[-530, -510], brush=brush_anti, pen=pen_anti)
        self.region_stokes = pg.LinearRegionItem(values=[510, 530], brush=brush_stokes, pen=pen_stokes)
        self.region_bg = pg.LinearRegionItem(values=[0, 50], brush=brush_bg, pen=pen_bg)

        self.main_window.spectrum_view.plot_widget.addItem(self.region_anti)
        self.main_window.spectrum_view.plot_widget.addItem(self.region_stokes)
        self.main_window.spectrum_view.plot_widget.addItem(self.region_bg)

        self.control_widget = QWidget()
        layout = QHBoxLayout(self.control_widget)
        layout.setContentsMargins(0, 0, 0, 0)

        lbl_title = QLabel(f"<b style='color:{self.color_hex};'>■ P{self.pair_id}</b>")
        layout.addWidget(lbl_title)

        self.btn_delete = QPushButton("❌");
        self.btn_delete.setFixedWidth(30);
        self.btn_delete.clicked.connect(self.delete_self)
        layout.addWidget(self.btn_delete)

        layout.addWidget(QLabel("Anti:"))
        self.spin_anti_c = QDoubleSpinBox();
        self.spin_anti_c.setRange(-4000, 4000);
        self.spin_anti_c.setValue(-520.0);
        layout.addWidget(self.spin_anti_c)
        self.spin_anti_w = QDoubleSpinBox();
        self.spin_anti_w.setRange(1, 1000);
        self.spin_anti_w.setValue(30.0);
        layout.addWidget(self.spin_anti_w)

        layout.addWidget(QLabel("| Stokes:"))
        self.spin_stokes_c = QDoubleSpinBox();
        self.spin_stokes_c.setRange(-4000, 4000);
        self.spin_stokes_c.setValue(520.0);
        layout.addWidget(self.spin_stokes_c)
        self.spin_stokes_w = QDoubleSpinBox();
        self.spin_stokes_w.setRange(1, 1000);
        self.spin_stokes_w.setValue(30.0);
        layout.addWidget(self.spin_stokes_w)

        layout.addWidget(QLabel("| BG:"))
        self.spin_bg_c = QDoubleSpinBox();
        self.spin_bg_c.setRange(-4000, 4000);
        self.spin_bg_c.setValue(0);
        layout.addWidget(self.spin_bg_c)
        self.spin_bg_w = QDoubleSpinBox();
        self.spin_bg_w.setRange(1, 1000);
        self.spin_bg_w.setValue(50.0);
        layout.addWidget(self.spin_bg_w)

        layout.addWidget(QLabel("| C:"))
        self.spin_c_factor = QDoubleSpinBox();
        self.spin_c_factor.setRange(0.001, 100.0);
        self.spin_c_factor.setDecimals(3);
        self.spin_c_factor.setValue(1.000);
        layout.addWidget(self.spin_c_factor)

        ui_parent_layout.addWidget(self.control_widget)

        self.region_anti.sigRegionChanged.connect(self.update_spinboxes_from_region)
        self.region_stokes.sigRegionChanged.connect(self.update_spinboxes_from_region)
        self.region_bg.sigRegionChanged.connect(self.update_spinboxes_from_region)

        self.spin_anti_c.valueChanged.connect(self.update_region_from_spinboxes)
        self.spin_anti_w.valueChanged.connect(self.update_region_from_spinboxes)
        self.spin_stokes_c.valueChanged.connect(self.update_region_from_spinboxes)
        self.spin_stokes_w.valueChanged.connect(self.update_region_from_spinboxes)
        self.spin_bg_c.valueChanged.connect(self.update_region_from_spinboxes)
        self.spin_bg_w.valueChanged.connect(self.update_region_from_spinboxes)
        self._updating = False

    def update_spinboxes_from_region(self):
        if self._updating: return
        self._updating = True
        anti_min, anti_max = self.region_anti.getRegion()
        self.spin_anti_c.setValue((anti_max + anti_min) / 2);
        self.spin_anti_w.setValue(anti_max - anti_min)
        stokes_min, stokes_max = self.region_stokes.getRegion()
        self.spin_stokes_c.setValue((stokes_max + stokes_min) / 2);
        self.spin_stokes_w.setValue(stokes_max - stokes_min)
        bg_min, bg_max = self.region_bg.getRegion()
        self.spin_bg_c.setValue((bg_max + bg_min) / 2);
        self.spin_bg_w.setValue(bg_max - bg_min)
        self._updating = False

    def update_region_from_spinboxes(self):
        if self._updating: return
        self._updating = True
        ac, aw = self.spin_anti_c.value(), self.spin_anti_w.value();
        self.region_anti.setRegion([ac - aw / 2, ac + aw / 2])
        sc, sw = self.spin_stokes_c.value(), self.spin_stokes_w.value();
        self.region_stokes.setRegion([sc - sw / 2, sc + sw / 2])
        bc, bw = self.spin_bg_c.value(), self.spin_bg_w.value();
        self.region_bg.setRegion([bc - bw / 2, bc + bw / 2])
        self._updating = False

    def update_temperature(self, x_axis, spectrum, is_mapping=False):
        anti_min, anti_max = self.region_anti.getRegion()
        stokes_min, stokes_max = self.region_stokes.getRegion()
        bg_min, bg_max = self.region_bg.getRegion()

        anti_mask = (x_axis >= anti_min) & (x_axis <= anti_max)
        stokes_mask = (x_axis >= stokes_min) & (x_axis <= stokes_max)
        bg_mask = (x_axis >= bg_min) & (x_axis <= bg_max)

        if np.any(anti_mask) and np.any(stokes_mask) and np.any(bg_mask):
            bg_baseline = np.median(spectrum[bg_mask])
            anti_net = np.mean(spectrum[anti_mask]) - bg_baseline
            stokes_net = np.mean(spectrum[stokes_mask]) - bg_baseline

            if anti_net > 0 and stokes_net > 0:
                try:
                    laser_wl_nm = self.main_window.control_panel.spin_laser.value()
                except:
                    laser_wl_nm = 532.0

                v0 = 1e7 / laser_wl_nm
                vm = abs(self.spin_stokes_c.value())
                ratio = anti_net / stokes_net
                C = self.spin_c_factor.value()

                K = ((v0 + vm) / (v0 - vm)) ** 4
                ln_term = (C * K) / ratio

                if ln_term > 1.0:
                    temp_K = (1.43877 * vm) / np.log(ln_term)
                    temp_C = temp_K - 273.15
                    if not is_mapping: self.lbl_temp.setText(f"Pair {self.pair_id}: {temp_C:.1f} ℃")
                    return temp_C
                else:
                    if not is_mapping: self.lbl_temp.setText(f"Pair {self.pair_id}: 에러 (Ratio)")
                    return None

        if not is_mapping: self.lbl_temp.setText(f"Pair {self.pair_id}: -- ℃")
        return None

    def delete_self(self):
        try:
            self.main_window.spectrum_view.plot_widget.removeItem(self.region_anti)
            self.main_window.spectrum_view.plot_widget.removeItem(self.region_stokes)
            self.main_window.spectrum_view.plot_widget.removeItem(self.region_bg)
        except:
            pass
        self.lbl_temp.deleteLater()
        self.control_widget.deleteLater()
        if self in self.main_window.control_panel.active_pairs:
            self.main_window.control_panel.active_pairs.remove(self)


# -------------------------------------------------------------------
# 🚨 [안정화] 맵핑 워커 (Continuous Fly-Scan 완벽 복구 버전)
# -------------------------------------------------------------------
class MappingWorker(QThread):
    progress_signal = pyqtSignal(int)
    finished_signal = pyqtSignal()
    row_finished_signal = pyqtSignal(int)

    # XY 스캔 기하. 기본값은 기존 동작이다: X가 빠른 축이고, 행마다 방향을
    # 뒤집는 ㄹ자 경로. 서브클래스가 덮어써서 빠른 축을 Y로 바꾸거나
    # 단방향 스캔으로 만들 수 있다. main_MF_piezo가 그렇게 한다.
    FAST_AXIS = 'x'
    # True면 모든 줄을 배열 순서(- → +)로만 측정하고, 줄이 끝나면 측정 없이
    # 다음 줄의 시작단으로 되돌아간다. 모든 줄이 같은 방향에서 접근하므로
    # 스틱슬립 히스테리시스가 줄마다 부호를 바꾸지 않는다.
    UNIDIRECTIONAL = False

    def __init__(self, main_window, scan_params, map_layers_ref, exposure_time=0.01):
        super().__init__()
        self.main_window = main_window
        self.params = scan_params
        self.map_layers = map_layers_ref
        self.exposure_time = exposure_time
        self.is_running = True

    def run(self):
        cam = self.main_window.cam
        stage = self.main_window.stage

        x_axis = self.main_window.spectrum_view.x_axis
        active_pairs = self.main_window.control_panel.active_pairs
        virtual_channels = self.main_window.mapping_view.virtual_channels
        formulas = self.main_window.mapping_view.formulas

        map_type = self.params['map_type']
        use_hw_trigger = self.main_window.control_panel.chk_hw_trigger.isChecked()
        original_speed = self.main_window.control_panel.spin_speed.value()

        x_points = np.arange(self.params['x_start'], self.params['x_end'] + self.params['x_step'] / 2,
                             self.params['x_step'])
        y_points = np.arange(self.params['y_start'], self.params['y_end'] + self.params['y_step'] / 2,
                             self.params['y_step'])
        z_points = np.arange(self.params['z_start'], self.params['z_end'] + self.params['z_step'] / 2,
                             self.params['z_step'])

        if "Z 1D" in map_type:
            # 고정된 XY 좌표에서 Z만 왕복 스캔
            slow_pts, mid_pts, fast_pts = [self.params['x_start']], [self.params['y_start']], z_points
            slow_ax, mid_ax, fast_ax = 'x', 'y', 'z'
            fast_step = self.params['z_step']
        elif "XYZ" in map_type:
            # XYZ: Y 행을 따라 X를 ㄹ자로 이동하고, 각 고정 XY에서 Z 전체를 스캔
            slow_pts, mid_pts, fast_pts = y_points, x_points, z_points
            slow_ax, mid_ax, fast_ax = 'y', 'x', 'z'
            fast_step = self.params['z_step']
        elif self.FAST_AXIS == 'y':
            # XY: X를 한 열씩 옮기며 Y를 빠른 축으로 스캔
            slow_pts, mid_pts, fast_pts = [self.params['z_start']], x_points, y_points
            slow_ax, mid_ax, fast_ax = 'z', 'x', 'y'
            fast_step = self.params['y_step']
        else:
            # XY: 각 Y 행에서 X를 정/역방향으로 번갈아 스캔
            slow_pts, mid_pts, fast_pts = [self.params['z_start']], y_points, x_points
            slow_ax, mid_ax, fast_ax = 'z', 'y', 'x'
            fast_step = self.params['x_step']

        current_pt = 0
        xy_scan_count = 0  # XYZ에서 Z 스캔 방향을 XY 포인트마다 교대하기 위한 카운터
        save_full = self.params.get('save_full', False)
        f_csv = None;
        writer = None
        camera_started_for_mapping = False
        mapping_started = time.monotonic()
        stage_move_time_s = 0.0
        camera_time_s = 0.0

        if save_full:
            f_csv = open(f"Raw_Hyperspectral_Data_{time.strftime('%Y%m%d_%H%M%S')}.csv", 'w', newline='')
            writer = csv.writer(f_csv)
            writer.writerow(['X(um)', 'Y(um)', 'Z(um)'] + list(x_axis))

        try:
            if use_hw_trigger and cam.is_connected and stage.is_connected:
                cam.stop_capture()
                cam.set_trigger_mode("EXTERNAL")
                cam.start_capture()
                cam.grab_frame()
                stage.set_trigger_out(axis=fast_ax, value='0.0')
                time.sleep(0.1)
            elif cam.is_connected and not getattr(cam, 'is_capturing', False):
                cam.start_capture(verbose=False)
                camera_started_for_mapping = True

            for si, s_val in enumerate(slow_pts):
                if not self.is_running: break

                # XYZ에서는 X도 Y 행마다 방향을 바꿔 ㄹ자 경로로 이동한다.
                current_mid_pts = mid_pts
                if "XYZ" in map_type and si % 2 == 1:
                    current_mid_pts = mid_pts[::-1]

                for mi, m_val in enumerate(current_mid_pts):
                    if not self.is_running: break

                    if "XYZ" in map_type:
                        # 고정 XY마다 Z 방향을 위→아래 / 아래→위로 교대
                        is_forward = (xy_scan_count % 2 == 0)
                    elif self.UNIDIRECTIONAL:
                        is_forward = True
                    else:
                        is_forward = (mi % 2 == 0)
                    current_fast_vals = fast_pts if is_forward else fast_pts[::-1]

                    if use_hw_trigger and stage.is_connected:
                        stage.set_speed(original_speed)

                        prep_val = current_fast_vals[0] - fast_step if is_forward else current_fast_vals[0] + fast_step
                        logical_coords = {'x': 0.0, 'y': 0.0, 'z': 0.0}
                        logical_coords[slow_ax] = s_val;
                        logical_coords[mid_ax] = m_val;
                        logical_coords[fast_ax] = prep_val

                        stage.set_trigger_out(axis=fast_ax, value='0')
                        stage.move_to_logical(logical_coords['x'], logical_coords['y'], logical_coords['z'],
                                              wait_ack=True)

                        # 🚨 필수 복구 1: 스테이지가 완벽하게 정지할 때까지 아주 짧은 대기 시간 부여
                        time.sleep(0.05)

                        # 🚨 필수 복구 2: 역방향 스캔 시 반드시 음수(-) 트리거 값을 주어야 함!
                        trig_val = fast_step if is_forward else -fast_step
                        stage.set_trigger_out(axis=fast_ax, value=f"{trig_val:.3f}")

                        sync_speed = abs(fast_step) / (self.exposure_time + 0.003)
                        stage.set_speed(sync_speed)

                        logical_coords[fast_ax] = current_fast_vals[-1]
                        stage.move_to_logical(logical_coords['x'], logical_coords['y'], logical_coords['z'],
                                              wait_ack=False)

                    for fi, f_val in enumerate(current_fast_vals):
                        if not self.is_running: break

                        logical_coords = {'x': 0.0, 'y': 0.0, 'z': 0.0}
                        logical_coords[slow_ax] = s_val;
                        logical_coords[mid_ax] = m_val;
                        logical_coords[fast_ax] = f_val

                        if not use_hw_trigger and stage.is_connected:
                            move_started = time.monotonic()
                            stage.move_to_logical(logical_coords['x'], logical_coords['y'], logical_coords['z'],
                                                  wait_ack=False)
                            stage_move_time_s += time.monotonic() - move_started
                            mapping_settle_s = float(
                                getattr(stage, 'SOFTWARE_MAPPING_SETTLE_S', 0.005)
                            )
                            if mapping_settle_s > 0:
                                time.sleep(mapping_settle_s)

                        frame = None
                        camera_started = time.monotonic()
                        if cam.is_connected:
                            if use_hw_trigger:
                                temp_frame = cam.grab_frame()
                                if temp_frame is not None and hasattr(temp_frame, 'ndim'): frame = temp_frame
                            else:
                                frame_deadline = time.monotonic() + max(
                                    0.25, self.exposure_time + 0.20)
                                while self.is_running and time.monotonic() < frame_deadline:
                                    remaining_ms = int(
                                        max(10, (frame_deadline - time.monotonic()) * 1000)
                                    )
                                    temp_frame = cam.grab_frame(
                                        timeout_ms=min(100, remaining_ms)
                                    )
                                    if temp_frame is not None and hasattr(temp_frame, 'ndim'):
                                        frame = temp_frame;
                                        break
                                    time.sleep(0.002)
                        else:
                            time.sleep(self.exposure_time)
                            frame = np.random.randint(0, 40, (480, 640), dtype=np.uint8)
                        camera_time_s += time.monotonic() - camera_started

                        spectrum_1d = np.full(len(x_axis), np.nan)
                        if frame is not None and hasattr(frame, 'ndim'):
                            if frame.ndim == 2:
                                raw_1d = np.sum(frame, axis=0)
                            else:
                                raw_1d = frame
                            min_len = min(len(raw_1d), len(x_axis))
                            spectrum_1d[:min_len] = raw_1d[:min_len]

                        if save_full and writer is not None:
                            writer.writerow(
                                [logical_coords['x'], logical_coords['y'], logical_coords['z']] + list(spectrum_1d))

                        if "Z 1D" in map_type:
                            zi = fi if is_forward else len(current_fast_vals) - 1 - fi
                            yi, xi = 0, 0
                            idx = (0, zi)
                        elif "XYZ" in map_type:
                            # 저장 배열은 XY 평면 기준. 같은 XY에서 얻은 각 Z 측정값은
                            # 기존 동작과 동일하게 해당 XY 셀에 순차 반영된다.
                            yi = si
                            xi = mi if si % 2 == 0 else len(mid_pts) - 1 - mi
                            zi = fi if is_forward else len(current_fast_vals) - 1 - fi
                            idx = (yi, xi)
                        else:
                            zi = 0
                            fast_index = (
                                fi if is_forward
                                else len(current_fast_vals) - 1 - fi
                            )
                            # 저장 배열은 항상 (Y, X)이다. 빠른 축이 무엇이든
                            # 셀 위치는 같은 좌표를 가리켜야 한다.
                            if fast_ax == 'y':
                                yi, xi = fast_index, mi
                            else:
                                yi, xi = mi, fast_index
                            idx = (yi, xi)

                        if save_full:
                            if "RAW_SPECTRA" not in self.map_layers:
                                if "Z 1D" in map_type:
                                    shape_3d = (1, len(z_points), len(x_axis))
                                else:
                                    shape_3d = (len(y_points), len(x_points), len(x_axis))
                                self.map_layers["RAW_SPECTRA"] = np.full(shape_3d, np.nan)
                            self.map_layers["RAW_SPECTRA"][idx[0] if "Z 1D" not in map_type else 0,
                            idx[1] if "Z 1D" not in map_type else idx[1], :] = spectrum_1d

                        if not np.all(np.isnan(spectrum_1d)):
                            # PeakNet은 항상 필터/배경 제거 전 원자료를 분석한다.
                            processed_1d = spectrum_1d.copy()
                            if self.params.get('use_ml',
                                               False): processed_1d = self.main_window.spectrum_view.ml_processor.reconstruct_spectrum(
                                x_axis, spectrum_1d, self.main_window.spectrum_view.is_calibrated)
                            if self.params.get('use_gaussian', False): processed_1d = apply_gaussian_1d(processed_1d,
                                                                                                        sigma=1.5)
                            if self.params.get('use_als', False): processed_1d = remove_als_baseline(processed_1d,
                                                                                                     lam=1e4, p=0.01,
                                                                                                     niter=5)

                            if "전체 강도" in self.map_layers: self.map_layers["전체 강도"][idx] = np.max(processed_1d)

                            for pair in active_pairs:
                                layer_name = f"온도 (Pair {pair.pair_id})"
                                if layer_name in self.map_layers:
                                    t = pair.update_temperature(x_axis, processed_1d, is_mapping=True)
                                    self.map_layers[layer_name][idx] = t if t is not None else np.nan

                            for ch in virtual_channels:
                                layer_name = f"채널: {ch.name}"
                                if layer_name in self.map_layers:
                                    val = ch.get_intensity(processed_1d, x_axis)
                                    self.map_layers[layer_name][idx] = val if val is not None else np.nan

                            for form in formulas:
                                layer_name = f"수식: {form.name}"
                                if layer_name in self.map_layers:
                                    ch_values = {ch.name: ch.get_intensity(processed_1d, x_axis) for ch in
                                                 virtual_channels}
                                    val = form.evaluate(ch_values)
                                    self.map_layers[layer_name][idx] = val if val is not None else np.nan

                        current_pt += 1
                        self.progress_signal.emit(current_pt)

                    if "XYZ" in map_type:
                        xy_scan_count += 1

                if "Z 1D" not in map_type:
                    # 한 개의 Y 행이 끝난 뒤 화면을 갱신
                    self.row_finished_signal.emit(si if "XYZ" in map_type else mi)

        finally:
            mapping_elapsed_s = time.monotonic() - mapping_started
            if current_pt:
                print(
                    f"[Mapping Timing] {current_pt} points, "
                    f"wall={mapping_elapsed_s / current_pt * 1000.0:.1f} ms/point, "
                    f"XY/Z move={stage_move_time_s / current_pt * 1000.0:.1f} ms/point, "
                    f"camera={camera_time_s / current_pt * 1000.0:.1f} ms/point"
                )
            if f_csv is not None: f_csv.close()

            if stage.is_connected:
                stage.set_speed(original_speed)
                if use_hw_trigger:
                    stage.set_trigger_out(axis=fast_ax, value='0')

            if use_hw_trigger and cam.is_connected:
                cam.stop_capture()
                cam.set_trigger_mode("INTERNAL")
            elif camera_started_for_mapping and cam.is_connected:
                cam.stop_capture(verbose=False)

            if stage.is_connected and self.is_running:
                print("[Mapping] 스캔 완료. 0점으로 복귀합니다.")
                stage.move_to_logical(0.0, 0.0, 0.0, wait_ack=True)
                time.sleep(0.5)

        self.finished_signal.emit()

    def stop(self):
        self.is_running = False


# -------------------------------------------------------------------
# 🚨 [안정화] 3D Homoepi 워커 (Continuous Fly-Scan 완벽 복구 버전)
# -------------------------------------------------------------------
class HomoepiWorker(QThread):
    progress = pyqtSignal(int)
    update_map = pyqtSignal(float, float, float, object)
    error = pyqtSignal(str)

    def __init__(self, main_window, x_start, x_end, x_step, y_start, y_end, y_step, z_center, z_radius, z_step,
                 crop_dist=1.5, ignore_dist=1.0, z_limits=None, session=None):
        super().__init__()
        self.main_window = main_window
        self.x_vals = np.arange(x_start, x_end + x_step / 2, x_step)
        self.y_vals = np.arange(y_start, y_end + y_step / 2, y_step)
        if z_radius <= 0 or z_step <= 0:
            raise ValueError("Z 측정 반경과 간격은 0보다 커야 합니다.")
        self.z_offsets = np.arange(-z_radius, z_radius, z_step)
        if not np.isclose(self.z_offsets[-1], z_radius):
            self.z_offsets = np.append(self.z_offsets, z_radius)
        self.z_step = float(z_step)
        self.last_valid_surface_z = float(z_center)
        self.crop_dist = crop_dist
        self.ignore_dist = ignore_dist
        self.z_limits = z_limits
        self.is_running = True
        self.session = session
        self.original_speed = float(session.config['speed'])
        self.waves = np.array(session.waves, copy=True)
        self.exposure_time = float(session.config['exposure'])
        self.outcome = 'paused'

    def _z_sweep_for(self, x, y):
        """마지막 정상 표면을 중심으로 한 절대 Z 스윕 배열을 돌려준다."""
        z_ref = self.last_valid_surface_z
        z_abs = self.z_offsets + z_ref
        if self.z_limits is not None:
            lo, hi = float(self.z_limits[0]), float(self.z_limits[1])
            if z_abs.min() < lo - 1e-9 or z_abs.max() > hi + 1e-9:
                raise ValueError(
                    f"X={x:.3f}, Y={y:.3f}의 Z 스윕 "
                    f"[{z_abs.min():.3f}, {z_abs.max():.3f}] um가 안전 범위 "
                    f"[{lo:.3f}, {hi:.3f}] um를 벗어납니다. "
                    "초기 Z 중심, 측정 반경 또는 안전 범위를 조정하세요.")
        return z_abs, z_ref

    def run(self):
        # finally 블록이 이 세 값을 쓴다. try 안에서 처음 예외가 나도
        # UnboundLocalError로 원래 오류가 가려지지 않도록 미리 잡아둔다.
        stage = self.main_window.stage
        cam = self.main_window.cam
        original_speed = self.original_speed
        camera_owned = False
        session_owned = False
        try:
            self.session.acquire()
            session_owned = True
            total_points = len(self.x_vals) * len(self.y_vals)
            current_point = len(self.session.records)
            if not cam.is_connected:
                raise RuntimeError('카메라가 연결되어 있지 않습니다.')
            stage.prepare_homoepi()
            # Resume uses the saved coordinate origin after UI confirmation.
            for axis, value in self.session.config['offsets'].items():
                setattr(stage, 'offset_' + axis, value)
            stage.read_position()
            stage.set_speed(original_speed)
            if cam.homoepi_geometry() != self.session.config['camera_geometry']:
                raise RuntimeError('카메라 ROI/binning이 저장된 설정과 다릅니다. 설정을 복원하세요.')
            camera_owned = True
            cam.stop_capture()
            if cam.set_exposure_time(self.exposure_time) is False:
                raise RuntimeError('카메라 노출 시간 설정 실패')
            software_trigger = cam.set_trigger_mode('SOFTWARE')
            if not software_trigger and not cam.set_trigger_mode('INTERNAL'):
                raise RuntimeError('카메라 소프트웨어/내부 취득 모드 설정 실패')
            cam.start_capture(buffer_count=8)
            acquisition_mode = 'SOFTWARE trigger' if software_trigger else 'INTERNAL fresh frames'
            self.session.status('running', acquisition_mode=acquisition_mode)
            print(f'[Homoepi] Z 도착조회 없음, {len(self.z_offsets)} Z/point, '
                  f'camera={"SOFTWARE" if software_trigger else "INTERNAL"}, '
                  f'saved={current_point}/{total_points}, folder={self.session.path}')

            mask_776 = (self.waves >= 760) & (self.waves <= 790)
            mask_intf = (self.waves >= 950) & (self.waves <= 1000)
            waves_intf = self.waves[mask_intf]
            z_forward = True
            if current_point:
                previous = self.session.records[-1]
                self.last_valid_surface_z = previous['next_center']
                z_forward = previous['next_forward']
            self.progress.emit(int(current_point / total_points * 100))

            for yi, y in enumerate(self.y_vals):
                current_x_vals = self.x_vals if yi % 2 == 0 else self.x_vals[::-1]

                for column, x in enumerate(current_x_vals):
                    if not self.is_running: break
                    if yi * len(self.x_vals) + column < current_point:
                        continue
                    point_started = time.monotonic()

                    z_sweep, z_ref = self._z_sweep_for(x, y)
                    current_z_vals = z_sweep if z_forward else z_sweep[::-1]
                    z_positions = []
                    spectra_list = []
                    stage.start_homoepi_point(x, y, current_z_vals[0])
                    for zi, z in enumerate(current_z_vals):
                        if not self.is_running: break
                        if zi:
                            stage.command_z_fast(z)
                        frame = cam.grab_homoepi_frame(
                            software_trigger, timeout_ms=max(1000, int(self.exposure_time * 3000)))
                        raw_spectrum = np.sum(frame, axis=0)
                        if len(raw_spectrum) != len(self.waves):
                            raise RuntimeError('카메라 스펙트럼 폭이 저장된 파수축과 다릅니다.')
                        z_positions.append(z)
                        spectra_list.append(raw_spectrum)
                    if not self.is_running:
                        break  # partial Z sweep is never committed; resume repeats it
                    z_forward = not z_forward

                    z_arr = np.array(z_positions);
                    spectra_arr = np.array(spectra_list)
                    sort_idx = np.argsort(z_arr)
                    z_arr = z_arr[sort_idx];
                    spectra_arr = spectra_arr[sort_idx]

                    valid_idx = z_arr >= (z_arr[0] + self.crop_dist)
                    z_fit = z_arr[valid_idx] if np.any(valid_idx) else z_arr
                    spec_fit = spectra_arr[valid_idx] if np.any(valid_idx) else spectra_arr

                    area_776 = np.sum(spec_fit[:, mask_776], axis=1)

                    spec_intf = spec_fit[:, mask_intf]
                    spec_intf_bg = spec_intf - np.min(spec_intf, axis=1, keepdims=True)
                    weighted_spec = spec_intf_bg ** 2
                    peak_weighted_com = np.sum(weighted_spec * waves_intf, axis=1) / (
                                np.sum(weighted_spec, axis=1) + 1e-9)

                    norm_area = (area_776 - np.min(area_776)) / (np.ptp(area_776) + 1e-9)
                    norm_peak = (peak_weighted_com - np.min(peak_weighted_com)) / (np.ptp(peak_weighted_com) + 1e-9)

                    z_surf = np.nan
                    z_intf = np.nan
                    thickness = 0.0
                    fit_error = ""
                    popt_s = None
                    popt_i = None
                    surface_found = False
                    interface_found = False
                    try:
                        bounds = ([0, 0.8, min(z_fit), 0.01], [0.2, 1.2, max(z_fit), 5.0])
                        popt_s, _ = curve_fit(sigmoid, z_fit, norm_area, p0=[0, 1, np.mean(z_fit), 0.5], bounds=bounds,
                                              maxfev=1000)
                        z_surf = popt_s[2]
                        surface_found = bool(np.isfinite(z_surf))

                        valid_mask = np.abs(z_fit - z_surf) >= self.ignore_dist
                        if np.sum(valid_mask) >= 3:
                            popt_i, _ = curve_fit(sigmoid, z_fit[valid_mask], norm_peak[valid_mask],
                                                  p0=[0, 1, np.mean(z_fit), 0.5], bounds=bounds, maxfev=1000)
                            z_intf = popt_i[2]
                            interface_found = bool(np.isfinite(z_intf))
                        else:
                            z_intf = z_surf
                        thickness = abs(z_intf - z_surf)
                    except Exception as exc:
                        thickness = 0.0
                        fit_error = str(exc)
                    if surface_found and interface_found:
                        self.last_valid_surface_z = float(z_surf)
                    else:
                        if not fit_error:
                            fit_error = "계면 fitting 결과 없음" if surface_found else "표면 fitting 결과 없음"
                        print(f"[Homoepi] X={x:.3f}, Y={y:.3f} {fit_error}; 다음 측정 중심 {self.last_valid_surface_z:.3f} um")

                    raw_data = {"z": z_arr, "spectra": spectra_arr, "waves": self.waves,
                                "z_ref": z_ref, "surface_z": z_surf if surface_found else np.nan,
                                "interface_z": z_intf if interface_found else np.nan,
                                "surface_fit": popt_s if surface_found else None,
                                "interface_fit": popt_i if interface_found else None,
                                "surface_found": surface_found, "interface_found": interface_found,
                                "acquisition_mode": acquisition_mode,
                                "fit_error": fit_error}
                    saved = self.session.commit(
                        x, y, thickness, raw_data, self.last_valid_surface_z, z_forward,
                        time.monotonic() - point_started)
                    saved['point_total_s'] = time.monotonic() - point_started
                    self.update_map.emit(x, y, thickness, saved)

                    current_point += 1
                    self.progress.emit(int(current_point / total_points * 100))

                if not self.is_running: break
            self.outcome = 'completed' if current_point == total_points else 'paused'
            self.session.status(self.outcome)

        except Exception as e:
            self.outcome = 'error'
            import traceback
            err_msg = traceback.format_exc()
            try:
                if session_owned:
                    self.session.status('error', err_msg)
            except Exception as save_error:
                print(f'[Homoepi] 상태 저장 실패: {save_error}; 완료된 point 파일은 유지됩니다.')
            self.error.emit(f"스캔 중 오류 발생:\n{str(e)}\n\n{err_msg}")

        finally:
            # MF 하이브리드 스테이지는 Precibeo와 달리 이동/속도 명령에서
            # 예외를 던진다. 정리 단계 하나가 실패해도 남은 정리와 finished
            # 신호가 날아가지 않도록 각각 따로 감싼다. 그렇지 않으면 버튼이
            # "3D 스캔 진행 중..."에서 영구히 멈춘다.
            def _cleanup(label, action):
                try:
                    action()
                except Exception as exc:
                    print(f"[Homoepi] 정리 실패({label}): {exc}")

            if session_owned and stage.is_connected:
                if self.outcome != 'completed':
                    _cleanup('이동 중지', stage.stop_motion)
                _cleanup("속도 복원", lambda: stage.set_speed(original_speed))

            if camera_owned and cam.is_connected:
                _cleanup("카메라 캡처 정지", cam.stop_capture)
                _cleanup("카메라 내부 트리거 복귀",
                         lambda: cam.set_trigger_mode("INTERNAL"))

            if session_owned:
                self.session.release()

    def stop(self):
        self.is_running = False
        event = getattr(self.main_window.stage, '_stop_event', None)
        if event is not None:
            event.set()


class TempLogViewWidget(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.start_time = 0.0
        self.is_logging = False

        self.time_data = []
        self.temp_data = {}
        self.curves = {}
        self.channel_data = {}
        self.channel_curves = {}

        layout = QVBoxLayout(self)

        ctrl_layout = QHBoxLayout()
        self.btn_toggle_log = QPushButton("▶ 로깅 시작")
        self.btn_toggle_log.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        self.btn_toggle_log.clicked.connect(self.toggle_logging)

        self.btn_clear = QPushButton("🗑️ 로그 초기화");
        self.btn_clear.clicked.connect(self.clear_log)
        self.btn_save = QPushButton("💾 CSV로 내보내기");
        self.btn_save.clicked.connect(self.save_csv);
        self.btn_save.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold;")

        ctrl_layout.addWidget(self.btn_toggle_log);
        ctrl_layout.addWidget(self.btn_clear);
        ctrl_layout.addWidget(self.btn_save);
        ctrl_layout.addStretch()
        layout.addLayout(ctrl_layout)

        pg.setConfigOption('background', '#121212');
        pg.setConfigOption('foreground', 'd')
        self.plot_widget = pg.PlotWidget()

        self.plot_widget.setLabel('left', 'Temperature (℃)', color='#00e5ff');
        self.plot_widget.setLabel('bottom', 'Time (s)')
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3);
        self.plot_widget.addLegend()

        self.plot_widget.showAxis('right')
        self.plot_widget.getAxis('right').setLabel('Channel Intensity', color='#ffff00')
        self.vb_right = pg.ViewBox()
        self.plot_widget.scene().addItem(self.vb_right)
        self.plot_widget.getAxis('right').linkToView(self.vb_right)

        self.vb_right.setXLink(self.plot_widget.plotItem.vb)
        self.vb_right.enableAutoRange(axis=pg.ViewBox.YAxis, enable=True)
        self.vb_right.disableAutoRange(axis=pg.ViewBox.XAxis)
        self.vb_right.setAutoVisible(x=False, y=True)
        self.plot_widget.plotItem.vb.enableAutoRange(enable=True)

        def updateViews():
            self.vb_right.setGeometry(self.plot_widget.plotItem.vb.sceneBoundingRect())
            self.vb_right.linkedViewChanged(self.plot_widget.plotItem.vb, self.vb_right.XAxis)

        updateViews()
        self.plot_widget.plotItem.vb.sigResized.connect(updateViews)
        self.dummy_curve = self.plot_widget.plot(pen=pg.mkPen(color=(0, 0, 0, 0)))
        layout.addWidget(self.plot_widget)

    def toggle_logging(self):
        if not self.is_logging:
            self.is_logging = True
            self.start_time = time.time()
            self.btn_toggle_log.setText("⏹ 로깅 중지");
            self.btn_toggle_log.setStyleSheet("background-color: #f44336; color: white; font-weight: bold;")
        else:
            self.is_logging = False
            self.btn_toggle_log.setText("▶ 로깅 시작");
            self.btn_toggle_log.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")

    def update_log(self, temp_dict, channel_dict=None):
        if not hasattr(self, 'is_logging') or not self.is_logging: return
        if channel_dict is None: channel_dict = {}

        current_time = time.time() - self.start_time
        self.time_data.append(current_time)

        max_points = 1000
        if len(self.time_data) > max_points: self.time_data.pop(0)

        if not temp_dict and not self.temp_data:
            dummy_y = [50.0] * len(self.time_data)
            self.dummy_curve.setData(self.time_data, dummy_y)
        else:
            self.dummy_curve.setData([], [])

        for pair_id, temp in temp_dict.items():
            if pair_id not in self.temp_data:
                self.temp_data[pair_id] = []
                curve_color = '#FFFFFF'
                if hasattr(self.main_window, 'control_panel'):
                    for pair in self.main_window.control_panel.active_pairs:
                        if str(pair.pair_id) == str(pair_id): curve_color = getattr(pair, 'color_hex', '#00e5ff'); break
                self.curves[pair_id] = self.plot_widget.plot(pen=pg.mkPen(color=curve_color, width=2),
                                                             name=f"Pair {pair_id} Temp")
            self.temp_data[pair_id].append(temp)
            if len(self.temp_data[pair_id]) > max_points: self.temp_data[pair_id].pop(0)
            plot_len = min(len(self.time_data), len(self.temp_data[pair_id]))
            self.curves[pair_id].setData(self.time_data[-plot_len:], self.temp_data[pair_id][-plot_len:])

        for ch_name, intensity in channel_dict.items():
            if ch_name not in self.channel_data:
                self.channel_data[ch_name] = []
                curve = pg.PlotDataItem(pen=pg.mkPen(color='#FFFF00', width=2, style=Qt.PenStyle.DashLine),
                                        name=f"Ch {ch_name}")
                self.channel_curves[ch_name] = curve
                self.vb_right.addItem(curve)
            self.channel_data[ch_name].append(intensity)
            if len(self.channel_data[ch_name]) > max_points: self.channel_data[ch_name].pop(0)
            plot_len = min(len(self.time_data), len(self.channel_data[ch_name]))
            self.channel_curves[ch_name].setData(self.time_data[-plot_len:], self.channel_data[ch_name][-plot_len:])

        auto_range_state = self.plot_widget.plotItem.vb.state.get('autoRange', [True, True])
        if auto_range_state[0]: self.vb_right.enableAutoRange(axis=pg.ViewBox.YAxis, enable=True)

    def clear_log(self):
        self.start_time = time.time();
        self.time_data.clear();
        self.dummy_curve.setData([], [])
        self.temp_data.clear();
        for curve in self.curves.values(): self.plot_widget.removeItem(curve)
        self.curves.clear()
        self.channel_data.clear()
        for curve in self.channel_curves.values(): self.vb_right.removeItem(curve)
        self.channel_curves.clear()

    def save_csv(self):
        if not self.time_data: return
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Multi-Log Data", "", "CSV Files (*.csv)")
        if file_path:
            with open(file_path, mode='w', newline='') as file:
                writer = csv.writer(file)
                headers = ["Time (s)"]
                headers += [f"Pair {pid} Temp(℃)" for pid in self.temp_data.keys()]
                headers += [f"Channel {c_name} Intensity" for c_name in self.channel_data.keys()]
                writer.writerow(headers)
                for i in range(len(self.time_data)):
                    row = [f"{self.time_data[i]:.2f}"]
                    for pid in self.temp_data.keys():
                        val = self.temp_data[pid][i] if i < len(self.temp_data[pid]) else ""
                        row.append(f"{val:.2f}" if isinstance(val, float) else val)
                    for c_name in self.channel_data.keys():
                        val = self.channel_data[c_name][i] if i < len(self.channel_data[c_name]) else ""
                        row.append(f"{val:.2f}" if isinstance(val, float) else val)
                    writer.writerow(row)


class LiveViewWidget(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.cam = main_window.cam
        self.current_frame = None

        layout = QVBoxLayout(self)

        top_layout = QHBoxLayout()
        self.btn_save = QPushButton("💾 2D Live 데이터 저장 (이미지/CSV)")
        self.btn_save.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        self.btn_save.clicked.connect(self.save_data)
        top_layout.addWidget(self.btn_save);
        top_layout.addStretch()
        layout.addLayout(top_layout)

        pg.setConfigOptions(imageAxisOrder='row-major')
        self.glw = pg.GraphicsLayoutWidget()
        self.plot = self.glw.addPlot(title="2D Camera Feed")
        self.img_item = pg.ImageItem()
        self.plot.addItem(self.img_item)
        self.plot.invertY(True)
        layout.addWidget(self.glw)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    def start_live(self):
        if self.cam.is_connected: self.cam.start_capture()
        self.timer.start(50)

    def stop_live(self):
        self.timer.stop()
        if self.cam.is_connected: self.cam.stop_capture()

    def update_frame(self):
        worker = getattr(getattr(self.main_window, 'homoepi_view', None), 'worker', None)
        if worker is not None and worker.isRunning():
            return
        frame = self.cam.grab_frame() if self.cam.is_connected else None
        if frame is None and not self.cam.is_connected:
            frame = np.random.randint(0, 40, (480, 640), dtype=np.uint8)
        if frame is not None:
            self.current_frame = frame
            self.img_item.setImage(frame, autoLevels=True)
            spectrum_1d = np.sum(frame, axis=0)
            self.main_window.spectrum_view.process_spectrum(spectrum_1d)

    def save_data(self):
        if self.current_frame is None: return
        file_path, _ = QFileDialog.getSaveFileName(self, "Save 2D Data", "", "CSV Files (*.csv);;PNG Image (*.png)")
        if file_path:
            if file_path.endswith('.csv'):
                np.savetxt(file_path, self.current_frame, delimiter=",", fmt='%d')
            else:
                exporter = pg.exporters.ImageExporter(self.plot.scene())
                exporter.export(file_path)


class SpectrumViewWidget(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.ml_processor = RamanPeakNetProcessor()
        self.rolling_buffer = []

        self.x_axis = np.arange(640)
        self.current_y_data = None
        self.is_calibrated = False
        self.calibration_func = None

        main_layout = QVBoxLayout(self)

        top_bar = QHBoxLayout()
        self.chk_filter = QCheckBox("Gaussian 필터")
        self.chk_ml = QCheckBox("ML PeakNet 재구성")
        self.chk_ml.setToolTip("보정된 라만 파수축과 필터 전 원자료로 production PeakNet 추론을 실행합니다.")
        self.lbl_ml_peaks = QLabel("PeakNet: OFF")
        self.lbl_ml_peaks.setStyleSheet("color: #9e9e9e; font-weight: bold;")
        self.chk_als = QCheckBox("ALS 베이스라인")
        self.btn_save = QPushButton("💾 1D 스펙트럼 저장")
        self.btn_save.setStyleSheet("background-color: #4CAF50; color: white;")
        self.btn_save.clicked.connect(self.save_data)
        top_bar.addWidget(self.btn_save)

        self.spin_accum = QSpinBox()
        self.spin_accum.setRange(1, 100);
        self.spin_accum.setValue(1)

        top_bar.addWidget(self.chk_filter);
        top_bar.addWidget(self.chk_ml);
        top_bar.addWidget(self.lbl_ml_peaks)
        top_bar.addWidget(self.chk_als)
        top_bar.addWidget(QLabel("Accumulation:"));
        top_bar.addWidget(self.spin_accum);
        top_bar.addStretch()

        self.lbl_click_info = QLabel("Double Click on Graph to Inspect")
        self.lbl_click_info.setStyleSheet("color: #00e5ff; font-weight: bold; font-size: 13px;")
        top_bar.addWidget(self.lbl_click_info)
        main_layout.addLayout(top_bar)

        self.pair_control_layout = QVBoxLayout()
        main_layout.addLayout(self.pair_control_layout)

        pg.setConfigOption('background', '#121212');
        pg.setConfigOption('foreground', 'd')
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setLabel('left', 'Intensity (a.u.)');
        self.plot_widget.setLabel('bottom', 'Pixels')
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.scene().sigMouseClicked.connect(self.on_plot_clicked)

        self.spectrum_line = self.plot_widget.plot(pen=pg.mkPen(color='#FFFFFF', width=2))
        self.peak_markers = pg.ScatterPlotItem(
            size=12,
            symbol='t',
            pen=pg.mkPen(color='#ffca28', width=2),
            brush=pg.mkBrush(255, 202, 40, 180),
            pxMode=True,
        )
        self.peak_markers.setZValue(20)
        self.plot_widget.addItem(self.peak_markers)
        self.chk_ml.toggled.connect(self._on_ml_toggled)
        main_layout.addWidget(self.plot_widget)

    def _clear_peak_markers(self, label="PeakNet: OFF"):
        self.peak_markers.setData([], [])
        self.lbl_ml_peaks.setText(label)
        self.lbl_ml_peaks.setToolTip("")
        self.lbl_ml_peaks.setStyleSheet("color: #9e9e9e; font-weight: bold;")

    def _on_ml_toggled(self, checked):
        if not checked:
            self._clear_peak_markers()
        elif not self.is_calibrated:
            self._clear_peak_markers("PeakNet: 파수축 보정 필요")
        else:
            self._clear_peak_markers("PeakNet: 추론 대기")

    def _update_peak_markers(self, result, displayed_spectrum):
        if not self.chk_ml.isChecked():
            self._clear_peak_markers()
            return
        if not self.is_calibrated:
            self._clear_peak_markers("PeakNet: 파수축 보정 필요")
            return
        if result is None:
            self._clear_peak_markers("PeakNet: 추론 실패")
            return

        x = np.asarray(self.x_axis, dtype=float)
        y = np.asarray(displayed_spectrum, dtype=float)
        finite_axis = np.isfinite(x) & np.isfinite(y)
        if np.count_nonzero(finite_axis) < 2:
            self._clear_peak_markers("PeakNet: 표시 불가")
            return

        x_valid = x[finite_axis]
        y_valid = y[finite_axis]
        order = np.argsort(x_valid, kind='stable')
        x_valid, y_valid = x_valid[order], y_valid[order]

        peaks = []
        for peak in result.get("peaks", []):
            center = float(peak.get("center", np.nan))
            if np.isfinite(center) and x_valid[0] <= center <= x_valid[-1]:
                peaks.append(peak)

        if not peaks:
            self.peak_markers.setData([], [])
            self.lbl_ml_peaks.setText("PeakNet: 0 peaks")
            self.lbl_ml_peaks.setToolTip("검출된 peak이 없습니다.")
            self.lbl_ml_peaks.setStyleSheet("color: #ffca28; font-weight: bold;")
            return

        centers = np.asarray([float(peak["center"]) for peak in peaks])
        marker_y = np.interp(centers, x_valid, y_valid)
        spots = [
            {
                'pos': (float(center), float(height)),
                'data': peak,
                'size': 10.0 + 4.0 * float(np.clip(peak.get("confidence", 1.0), 0.0, 1.0)),
            }
            for center, height, peak in zip(centers, marker_y, peaks)
        ]
        self.peak_markers.setData(spots=spots)

        preview = ", ".join(f"{center:.1f}" for center in centers[:5])
        if len(centers) > 5:
            preview += f", +{len(centers) - 5}"
        all_centers = ", ".join(f"{center:.2f} cm⁻¹" for center in centers)
        self.lbl_ml_peaks.setText(f"PeakNet: {len(centers)} peaks [{preview}]")
        self.lbl_ml_peaks.setToolTip(all_centers)
        self.lbl_ml_peaks.setStyleSheet("color: #ffca28; font-weight: bold;")

    def on_plot_clicked(self, ev):
        if ev.double():
            pos = ev.scenePos()
            if self.plot_widget.plotItem.vb.sceneBoundingRect().contains(pos):
                mousePoint = self.plot_widget.plotItem.vb.mapSceneToView(pos)
                x_clicked = mousePoint.x()
                if len(self.x_axis) > 0 and self.current_y_data is not None:
                    idx = np.argmin(np.abs(self.x_axis - x_clicked))
                    pixel_num = idx
                    raman_shift = self.x_axis[idx]
                    intensity = self.current_y_data[idx]
                    unit = "cm⁻¹" if self.is_calibrated else "px"
                    self.lbl_click_info.setText(
                        f"🎯 Pixel: {pixel_num} | Shift: {raman_shift:.1f} {unit} | Intensity: {intensity:.1f}")

    def apply_calibration_quadratic(self, pixels, wavelengths, laser_wl):
        try:
            coeffs, transform_func = calibrate_raman_axis_quadratic(pixels, wavelengths, laser_wl)
            self.calibration_func = transform_func

            data_len = len(self.current_y_data) if self.current_y_data is not None else 2304
            raw_pixels = np.arange(data_len)

            self.x_axis = self.calibration_func(raw_pixels)
            self.is_calibrated = True
            self.plot_widget.setLabel('bottom', 'Raman Shift (cm⁻¹)')
            return True
        except Exception as e:
            print(f"Calibration Error: {e}")
            raise RuntimeError(f"보정 계산 실패: {e}")

    def process_spectrum(self, raw_1d: np.ndarray):
        target_frames = self.spin_accum.value()
        self.rolling_buffer.append(raw_1d)

        while len(self.rolling_buffer) > target_frames: self.rolling_buffer.pop(0)

        raw_spectrum = np.mean(self.rolling_buffer, axis=0)

        if len(self.x_axis) != len(raw_spectrum):
            if self.is_calibrated and self.calibration_func is not None:
                self.x_axis = self.calibration_func(np.arange(len(raw_spectrum)))
            else:
                self.x_axis = np.arange(len(raw_spectrum))

        # PeakNet에는 필터/배경 제거를 하지 않은 원자료를 입력한다.
        processed = raw_spectrum.copy()
        ml_result = None
        if self.chk_ml.isChecked():
            processed, ml_result = self.ml_processor.reconstruct_spectrum(
                self.x_axis, raw_spectrum, self.is_calibrated, return_result=True)
        if self.chk_filter.isChecked(): processed = apply_gaussian_1d(processed, sigma=1.5)
        if self.chk_als.isChecked(): processed = remove_als_baseline(processed, lam=1e4, p=0.01, niter=5)

        self.current_y_data = processed
        self.spectrum_line.setData(self.x_axis, processed)
        self._update_peak_markers(ml_result, processed)

        temp_results = {}
        for pair in list(self.main_window.control_panel.active_pairs):
            try:
                temp = pair.update_temperature(self.x_axis, processed)
                if temp is not None: temp_results[pair.pair_id] = temp
            except:
                pass

        channel_results = {}
        if hasattr(self.main_window, 'mapping_view'):
            for ch in list(self.main_window.mapping_view.virtual_channels):
                try:
                    intensity = ch.get_intensity(processed, self.x_axis)
                    if intensity is not None and not np.isnan(intensity):
                        channel_results[ch.name] = intensity
                except:
                    pass

        if hasattr(self.main_window, 'temp_log_view') and (temp_results or channel_results):
            self.main_window.temp_log_view.update_log(temp_results, channel_results)

    def save_data(self):
        if self.current_y_data is None: return
        file_path, _ = QFileDialog.getSaveFileName(self, "Save 1D Spectrum", "", "CSV Files (*.csv);;PNG Image (*.png)")
        if file_path:
            if file_path.endswith('.csv'):
                with open(file_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(["Raman Shift / Pixel", "Intensity"])
                    for x, y in zip(self.x_axis, self.current_y_data): writer.writerow([x, y])
            else:
                exporter = pg.exporters.ImageExporter(self.plot_widget.scene())
                exporter.export(file_path)


class MappingViewWidget(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.virtual_channels = []
        self.formulas = []
        self.map_layers = {}

        layout = QHBoxLayout(self)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_panel.setFixedWidth(400)

        scan_group = QGroupBox("Mapping Type & Range (Relative to Zero, μm)")
        scan_layout = QGridLayout()
        self.combo_map_type = QComboBox()
        self.combo_map_type.addItems(["XY 2D 맵핑", "Z 1D 깊이 스캔", "XYZ 3D 맵핑"])
        self.combo_map_type.currentIndexChanged.connect(self.on_map_type_changed)

        scan_layout.addWidget(QLabel("Type:"), 0, 0);
        scan_layout.addWidget(self.combo_map_type, 0, 1, 1, 3)
        scan_layout.addWidget(QLabel("Axis"), 1, 0);
        scan_layout.addWidget(QLabel("Start"), 1, 1);
        scan_layout.addWidget(QLabel("End"), 1, 2);
        scan_layout.addWidget(QLabel("Step"), 1, 3)

        self.x_start = QDoubleSpinBox();
        self.x_start.setRange(-10000, 10000);
        self.x_start.setValue(0.0)
        self.x_end = QDoubleSpinBox();
        self.x_end.setRange(-10000, 10000);
        self.x_end.setValue(10.0)
        self.x_step = QDoubleSpinBox();
        self.x_step.setRange(0.01, 1000);
        self.x_step.setValue(1.0)

        self.y_start = QDoubleSpinBox();
        self.y_start.setRange(-10000, 10000);
        self.y_start.setValue(0.0)
        self.y_end = QDoubleSpinBox();
        self.y_end.setRange(-10000, 10000);
        self.y_end.setValue(10.0)
        self.y_step = QDoubleSpinBox();
        self.y_step.setRange(0.01, 1000);
        self.y_step.setValue(1.0)

        self.z_start = QDoubleSpinBox();
        self.z_start.setRange(-10000, 10000);
        self.z_start.setValue(0.0)
        self.z_end = QDoubleSpinBox();
        self.z_end.setRange(-10000, 10000);
        self.z_end.setValue(0.0)
        self.z_step = QDoubleSpinBox();
        self.z_step.setRange(0.01, 1000);
        self.z_step.setValue(1.0)

        scan_layout.addWidget(QLabel("X:"), 2, 0);
        scan_layout.addWidget(self.x_start, 2, 1);
        scan_layout.addWidget(self.x_end, 2, 2);
        scan_layout.addWidget(self.x_step, 2, 3)
        scan_layout.addWidget(QLabel("Y:"), 3, 0);
        scan_layout.addWidget(self.y_start, 3, 1);
        scan_layout.addWidget(self.y_end, 3, 2);
        scan_layout.addWidget(self.y_step, 3, 3)
        scan_layout.addWidget(QLabel("Z:"), 4, 0);
        scan_layout.addWidget(self.z_start, 4, 1);
        scan_layout.addWidget(self.z_end, 4, 2);
        scan_layout.addWidget(self.z_step, 4, 3)
        scan_group.setLayout(scan_layout)
        left_layout.addWidget(scan_group)

        builder_group = QGroupBox("Virtual Channel & Formula Builder")
        builder_layout = QVBoxLayout()
        self.list_channels = QListWidget();
        self.list_channels.setFixedHeight(80)
        builder_layout.addWidget(self.list_channels)

        self.btn_delete_item = QPushButton("🗑️ 선택 항목 삭제");
        self.btn_delete_item.clicked.connect(self.delete_selected_item)
        builder_layout.addWidget(self.btn_delete_item)

        add_ch_layout = QHBoxLayout()
        self.ch_name = QLineEdit("Ch1");
        self.ch_name.setFixedWidth(40)
        self.ch_mode = QComboBox();
        self.ch_mode.addItems(["적분", "최대값", "피크 위치", "무게중심"])
        self.ch_center = QLineEdit("520");
        self.ch_width = QLineEdit("15")
        btn_add_ch = QPushButton("+ 채널");
        btn_add_ch.clicked.connect(self.add_virtual_channel)

        add_ch_layout.addWidget(self.ch_name);
        add_ch_layout.addWidget(self.ch_mode)
        add_ch_layout.addWidget(QLabel("C:"));
        add_ch_layout.addWidget(self.ch_center)
        add_ch_layout.addWidget(QLabel("W:"));
        add_ch_layout.addWidget(self.ch_width)
        add_ch_layout.addWidget(btn_add_ch)
        builder_layout.addLayout(add_ch_layout)

        add_form_layout = QHBoxLayout()
        self.form_name = QLineEdit("Ratio");
        self.form_name.setFixedWidth(50)
        self.form_expr = QLineEdit("Ch1 / Ch2")
        btn_add_form = QPushButton("+ 수식");
        btn_add_form.clicked.connect(self.add_formula)

        add_form_layout.addWidget(self.form_name);
        add_form_layout.addWidget(self.form_expr);
        add_form_layout.addWidget(btn_add_form)
        builder_layout.addLayout(add_form_layout)
        builder_group.setLayout(builder_layout)
        left_layout.addWidget(builder_group)
        left_layout.addStretch()

        right_panel = QSplitter(Qt.Orientation.Vertical)

        map_widget = QWidget()
        map_layout = QVBoxLayout(map_widget)

        view_select_layout = QHBoxLayout()
        view_select_layout.addWidget(QLabel("<b>👁️ 시각화 대상 선택:</b>"))
        self.combo_display_target = QComboBox()
        self.combo_display_target.setStyleSheet("color: #00e5ff; font-weight: bold; background-color: #2b2b2b;")
        self.combo_display_target.currentIndexChanged.connect(self.refresh_mapping_display)
        view_select_layout.addWidget(self.combo_display_target, 1)
        map_layout.addLayout(view_select_layout)

        pg.setConfigOptions(imageAxisOrder='row-major')
        self.glw_map = pg.GraphicsLayoutWidget();
        self.plot_map = self.glw_map.addPlot()
        self.img_item = pg.ImageItem();
        self.plot_map.addItem(self.img_item)
        self.line_item = self.plot_map.plot(pen=pg.mkPen('y', width=2), symbol='o', symbolSize=5, symbolBrush='b');
        self.line_item.hide()
        self.hist = pg.HistogramLUTItem();
        self.hist.setImageItem(self.img_item);
        self.glw_map.addItem(self.hist)

        self.plot_map.hideAxis('left');
        self.plot_map.hideAxis('bottom')
        self.img_item.scene().sigMouseClicked.connect(self.on_map_clicked)
        map_layout.addWidget(self.glw_map)

        spectrum_widget = QWidget()
        spectrum_layout = QVBoxLayout(spectrum_widget)
        self.glw_spec = pg.GraphicsLayoutWidget();
        self.plot_spec = self.glw_spec.addPlot(title="Point Spectrum")
        self.plot_spec.setLabel('bottom', "Wavenumber", units="cm⁻¹");
        self.plot_spec.setLabel('left', "Intensity")
        self.spec_curve = self.plot_spec.plot(pen='c', name="Spectrum")
        spectrum_layout.addWidget(self.glw_spec)

        right_panel.addWidget(map_widget)
        right_panel.addWidget(spectrum_widget)
        right_panel.setSizes([600, 300])

        control_widget = QWidget()
        control_layout = QVBoxLayout(control_widget)

        self.lbl_scan_status = QLabel("스캔 상태: 대기 중")
        self.lbl_scan_status.setStyleSheet("font-weight: bold; color: #ff9800;")
        control_layout.addWidget(self.lbl_scan_status)

        self.progress_bar = QProgressBar();
        self.progress_bar.setValue(0)
        control_layout.addWidget(self.progress_bar)

        self.chk_save_full = QCheckBox("전체 스펙트럼 실시간 저장 (.csv)");
        self.chk_save_full.setStyleSheet("color: #4CAF50; font-weight: bold;");
        self.chk_save_full.setChecked(True)
        control_layout.addWidget(self.chk_save_full)

        btn_layout = QHBoxLayout()
        self.btn_save_map = QPushButton("💾 현재 표시된 데이터 저장 (이미지/CSV)")
        self.btn_save_map.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold;")
        self.btn_save_map.clicked.connect(self.save_data)

        self.btn_start_mapping = QPushButton("▶ 스캔 시작")
        self.btn_start_mapping.setStyleSheet(
            "background-color: #FF9800; color: white; font-weight: bold; height: 40px;")
        self.btn_start_mapping.clicked.connect(self.toggle_mapping)

        btn_layout.addWidget(self.btn_save_map);
        btn_layout.addWidget(self.btn_start_mapping)
        control_layout.addLayout(btn_layout)

        right_main_layout = QVBoxLayout()
        right_main_layout.addWidget(right_panel, stretch=1);
        right_main_layout.addWidget(control_widget)
        right_main_container = QWidget();
        right_main_container.setLayout(right_main_layout)

        layout.addWidget(left_panel);
        layout.addWidget(right_main_container, stretch=1)
        self.on_map_type_changed()

    def on_map_clicked(self, event):
        if event.button() != Qt.MouseButton.LeftButton: return
        pos = self.img_item.mapFromScene(event.scenePos())
        x_idx, y_idx = int(pos.x()), int(pos.y())

        if "RAW_SPECTRA" in self.map_layers:
            raw_data = self.map_layers["RAW_SPECTRA"]
            if 0 <= y_idx < raw_data.shape[0] and 0 <= x_idx < raw_data.shape[1]:
                spec = raw_data[y_idx, x_idx, :]
                if not np.all(np.isnan(spec)):
                    x_axis = self.main_window.spectrum_view.x_axis
                    self.spec_curve.setData(x=x_axis, y=spec)
                    self.plot_spec.setTitle(f"Point Spectrum (X: {x_idx}, Y: {y_idx})")
        else:
            self.plot_spec.setTitle("※ RAW 저장 체크 해제됨 (스펙트럼 정보 없음)")
            self.spec_curve.setData([], [])

    def on_map_type_changed(self):
        mode = self.combo_map_type.currentText()
        is_xy = "XY" in mode or "XYZ" in mode
        is_z = "Z 1D" in mode or "XYZ" in mode

        self.x_start.setEnabled(is_xy);
        self.x_end.setEnabled(is_xy);
        self.x_step.setEnabled(is_xy)
        self.y_start.setEnabled(is_xy);
        self.y_end.setEnabled(is_xy);
        self.y_step.setEnabled(is_xy)
        self.z_start.setEnabled(is_z);
        self.z_end.setEnabled(is_z);
        self.z_step.setEnabled(is_z)

    def add_virtual_channel(self):
        name = self.ch_name.text().strip()
        txt = self.ch_mode.currentText()
        if "적분" in txt:
            mode = "integrate"
        elif "최대값" in txt:
            mode = "max"
        elif "위치" in txt:
            mode = "position"
        elif "중심" in txt:
            mode = "com"
        else:
            mode = "integrate"

        center = float(self.ch_center.text());
        width = float(self.ch_width.text())
        self.virtual_channels.append(VirtualChannel(name, mode, center, width))
        self.list_channels.addItem(f"[채널: {name}] {txt} | C: {center}, W: {width}")
        if name.startswith("Ch") and name[2:].isdigit(): self.ch_name.setText(f"Ch{int(name[2:]) + 1}")

    def add_formula(self):
        name = self.form_name.text().strip();
        expr = self.form_expr.text().strip()
        self.formulas.append(CustomFormula(name, expr))
        self.list_channels.addItem(f"[수식: {name}] = {expr}")

    def delete_selected_item(self):
        current_item = self.list_channels.currentItem()
        if not current_item: return
        text = current_item.text()
        if text.startswith("[채널:"):
            ch_name = text.split("]")[0].replace("[채널: ", "").strip()
            self.virtual_channels = [ch for ch in self.virtual_channels if ch.name != ch_name]
        elif text.startswith("[수식:"):
            f_name = text.split("]")[0].replace("[수식: ", "").strip()
            self.formulas = [f for f in self.formulas if f.name != f_name]
        self.list_channels.takeItem(self.list_channels.row(current_item))

    def toggle_mapping(self):
        if not hasattr(self, 'mapping_worker') or not self.mapping_worker.isRunning():
            if hasattr(self.main_window, 'live_view'): self.main_window.live_view.timer.stop()
            if hasattr(self.main_window, 'pause_stage_position_polling'):
                self.main_window.pause_stage_position_polling()
            elif self.main_window.control_panel.chk_auto_update.isChecked():
                self.main_window.control_panel.update_timer.stop()

            map_type = self.combo_map_type.currentText()
            scan_params = {
                'map_type': map_type,
                'save_full': self.chk_save_full.isChecked(),
                'x_start': self.x_start.value(), 'x_end': self.x_end.value(), 'x_step': self.x_step.value(),
                'y_start': self.y_start.value(), 'y_end': self.y_end.value(), 'y_step': self.y_step.value(),
                'z_start': self.z_start.value(), 'z_end': self.z_end.value(), 'z_step': self.z_step.value(),
                'use_gaussian': self.main_window.spectrum_view.chk_filter.isChecked(),
                'use_ml': self.main_window.spectrum_view.chk_ml.isChecked(),
                'use_als': self.main_window.spectrum_view.chk_als.isChecked()
            }

            pts_x = max(1,
                        int(abs(scan_params['x_end'] - scan_params['x_start']) / max(0.01, scan_params['x_step'])) + 1)
            pts_y = max(1,
                        int(abs(scan_params['y_end'] - scan_params['y_start']) / max(0.01, scan_params['y_step'])) + 1)
            pts_z = max(1,
                        int(abs(scan_params['z_end'] - scan_params['z_start']) / max(0.01, scan_params['z_step'])) + 1)

            shape = (1, pts_z) if "Z 1D" in map_type else (pts_y, pts_x)
            self.sim_total_points = pts_z if "Z 1D" in map_type else pts_x * pts_y * (pts_z if "XYZ" in map_type else 1)

            self.map_layers = {"전체 강도": np.full(shape, np.nan)}
            for pair in self.main_window.control_panel.active_pairs: self.map_layers[
                f"온도 (Pair {pair.pair_id})"] = np.full(shape, np.nan)
            for ch in self.virtual_channels: self.map_layers[f"채널: {ch.name}"] = np.full(shape, np.nan)
            for form in self.formulas: self.map_layers[f"수식: {form.name}"] = np.full(shape, np.nan)

            self.combo_display_target.blockSignals(True)
            self.combo_display_target.clear()
            display_keys = [k for k in self.map_layers.keys() if k != "RAW_SPECTRA"]
            self.combo_display_target.addItems(display_keys)
            self.combo_display_target.blockSignals(False)

            self.progress_bar.setRange(0, self.sim_total_points)
            exposure_val = float(self.main_window.control_panel.exposure_input.text())

            self.mapping_worker = MappingWorker(self.main_window, scan_params, self.map_layers,
                                                exposure_time=exposure_val)
            self.mapping_worker.progress_signal.connect(self.update_mapping_progress)
            self.mapping_worker.row_finished_signal.connect(self.refresh_mapping_display)
            self.mapping_worker.finished_signal.connect(self.stop_simulation)
            self.mapping_worker.start()

            self.btn_start_mapping.setText("⏹ 스캔 중단")
            self.btn_start_mapping.setStyleSheet("background-color: #f44336; color: white; font-weight: bold;")

        else:
            self.stop_simulation()

    def refresh_mapping_display(self, dummy_arg=None):
        target_key = self.combo_display_target.currentText()
        if not target_key or target_key not in self.map_layers: return

        selected_data = self.map_layers[target_key]
        valid_data = selected_data[~np.isnan(selected_data)]

        if selected_data.shape[0] == 1:
            self.img_item.hide();
            self.line_item.show();
            self.plot_map.showAxis('bottom');
            self.plot_map.showAxis('left')
            z_start = self.z_start.value();
            z_step = self.z_step.value()
            z_axis = np.arange(selected_data.shape[1]) * z_step + z_start
            mask = ~np.isnan(selected_data[0, :])
            if np.any(mask): self.line_item.setData(x=z_axis[mask], y=selected_data[0, mask])
        else:
            self.line_item.hide();
            self.img_item.show();
            self.plot_map.hideAxis('bottom');
            self.plot_map.hideAxis('left')
            if len(valid_data) > 0:
                v_min, v_max = valid_data.min(), valid_data.max()
                if v_min == v_max: v_max += 0.1
                self.img_item.setImage(selected_data, autoLevels=False, levels=(v_min, v_max))
            else:
                self.img_item.setImage(selected_data, autoLevels=False, levels=(0, 1))

    def update_mapping_progress(self, current_pt):
        self.progress_bar.setValue(current_pt)
        self.lbl_scan_status.setText(f"스캔 중... {current_pt} / {self.sim_total_points}")

    def stop_simulation(self):
        if getattr(self.main_window, '_closing', False):
            return
        if hasattr(self, 'mapping_worker'):
            self.mapping_worker.stop()
            if defer_until_worker_finished(self, self.mapping_worker,
                                           self.stop_simulation, '_mapping_stop_timer'):
                self.btn_start_mapping.setText("?? ?? ??")
                return

        self.btn_start_mapping.setText("▶ 스캔 시작")
        self.btn_start_mapping.setStyleSheet(
            "background-color: #FF9800; color: white; font-weight: bold; height: 40px;")
        self.lbl_scan_status.setText("스캔 완료 / 대기 중")
        self.refresh_mapping_display()

        if getattr(self.main_window, 'is_measuring', False):
            self.main_window.live_view.timer.start(50)

        if self.main_window.control_panel.chk_auto_update.isChecked():
            self.main_window.control_panel.update_timer.start(100)

    def save_data(self):
        target_key = self.combo_display_target.currentText()
        if not target_key or target_key not in self.map_layers: return

        current_data = self.map_layers[target_key]

        file_path, _ = QFileDialog.getSaveFileName(self, f"Save [{target_key}] Result", "",
                                                   "CSV Files (*.csv);;PNG Image (*.png)")
        if file_path:
            if file_path.endswith('.csv'):
                if current_data.shape[0] == 1:
                    z_vals = np.arange(current_data.shape[1]) * self.z_step.value() + self.z_start.value()
                    pd.DataFrame({"Z (um)": z_vals, "Value": current_data[0, :]}).to_csv(file_path, index=False,
                                                                                         encoding='utf-8-sig')
                else:
                    x_vals = np.arange(self.x_start.value(), self.x_end.value() + self.x_step.value() / 2,
                                       self.x_step.value())
                    y_vals = np.arange(self.y_start.value(), self.y_end.value() + self.y_step.value() / 2,
                                       self.y_step.value())
                    min_y = min(len(y_vals), current_data.shape[0])
                    min_x = min(len(x_vals), current_data.shape[1])
                    df = pd.DataFrame(current_data[:min_y, :min_x], index=np.round(y_vals[:min_y], 3),
                                      columns=np.round(x_vals[:min_x], 3))
                    df.index.name = "Y \ X"
                    df.to_csv(file_path, encoding='utf-8-sig')
            else:
                pg.exporters.ImageExporter(self.plot_map.scene()).export(file_path)


class HomoepiViewWidget(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.depth_profiles = {}
        self.selected_x = None
        self.selected_y = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)

        scan_group = QGroupBox("3D 스캔 범위 및 스텝 설정")
        self.scan_group = scan_group
        scan_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        scan_layout = QGridLayout(scan_group)

        self.sp_x_start = QDoubleSpinBox();
        self.sp_x_start.setRange(-10000, 10000);
        self.sp_x_start.setValue(-10)
        self.sp_x_end = QDoubleSpinBox();
        self.sp_x_end.setRange(-10000, 10000);
        self.sp_x_end.setValue(10)
        self.sp_x_step = QDoubleSpinBox();
        self.sp_x_step.setRange(0.01, 1000);
        self.sp_x_step.setValue(2)
        scan_layout.addWidget(QLabel("X Start(µm):"), 0, 0);
        scan_layout.addWidget(self.sp_x_start, 0, 1)
        scan_layout.addWidget(QLabel("X End(µm):"), 0, 2);
        scan_layout.addWidget(self.sp_x_end, 0, 3)
        scan_layout.addWidget(QLabel("X Step(µm):"), 0, 4);
        scan_layout.addWidget(self.sp_x_step, 0, 5)

        self.sp_y_start = QDoubleSpinBox();
        self.sp_y_start.setRange(-10000, 10000);
        self.sp_y_start.setValue(-10)
        self.sp_y_end = QDoubleSpinBox();
        self.sp_y_end.setRange(-10000, 10000);
        self.sp_y_end.setValue(10)
        self.sp_y_step = QDoubleSpinBox();
        self.sp_y_step.setRange(0.01, 1000);
        self.sp_y_step.setValue(2)
        scan_layout.addWidget(QLabel("Y Start(µm):"), 1, 0);
        scan_layout.addWidget(self.sp_y_start, 1, 1)
        scan_layout.addWidget(QLabel("Y End(µm):"), 1, 2);
        scan_layout.addWidget(self.sp_y_end, 1, 3)
        scan_layout.addWidget(QLabel("Y Step(µm):"), 1, 4);
        scan_layout.addWidget(self.sp_y_step, 1, 5)

        self.sp_z_center = QDoubleSpinBox();
        self.sp_z_center.setRange(-10000, 10000);
        self.sp_z_center.setValue(5)
        self.sp_z_radius = QDoubleSpinBox();
        self.sp_z_radius.setRange(0.01, 10000);
        self.sp_z_radius.setValue(10)
        self.sp_z_step = QDoubleSpinBox();
        self.sp_z_step.setRange(0.01, 1000);
        self.sp_z_step.setValue(0.5)
        scan_layout.addWidget(QLabel("초기 Z 중심(µm):"), 2, 0);
        scan_layout.addWidget(self.sp_z_center, 2, 1)
        scan_layout.addWidget(QLabel("Z ±범위(µm):"), 2, 2);
        scan_layout.addWidget(self.sp_z_radius, 2, 3)
        scan_layout.addWidget(QLabel("Z Step(µm):"), 2, 4);
        scan_layout.addWidget(self.sp_z_step, 2, 5)

        layout.addWidget(scan_group)

        # 모든 지점은 직전 정상 표면을 중심으로 측정한다.
        surf_group = QGroupBox("Z 추적 및 안전 범위")
        self.surf_group = surf_group
        surf_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        surf_layout = QGridLayout(surf_group)

        surf_layout.addWidget(QLabel("Z 안전 최소(µm):"), 0, 0)
        self.sp_z_safe_min = QDoubleSpinBox();
        self.sp_z_safe_min.setRange(-10000, 10000);
        self.sp_z_safe_min.setValue(-50.0)
        surf_layout.addWidget(self.sp_z_safe_min, 0, 1)
        surf_layout.addWidget(QLabel("Z 안전 최대(µm):"), 0, 2)
        self.sp_z_safe_max = QDoubleSpinBox();
        self.sp_z_safe_max.setRange(-10000, 10000);
        self.sp_z_safe_max.setValue(50.0)
        surf_layout.addWidget(self.sp_z_safe_max, 0, 3)
        tracking_label = QLabel(
            "첫 지점은 초기 Z 중심을 사용합니다. 이후 표면과 계면이 모두 fitting된 지점의 표면 Z를 다음 중심으로 사용하며, 한쪽이라도 실패하면 마지막 정상 중심을 유지합니다.")
        tracking_label.setWordWrap(True)
        surf_layout.addWidget(tracking_label, 1, 0, 1, 4)

        layout.addWidget(surf_group)

        ctrl_layout = QHBoxLayout()
        self.btn_start = QPushButton("▶ Homoepi 3D 스캔 시작");
        self.btn_start.clicked.connect(self.start_scan)
        self.btn_resume = QPushButton('📂 저장 폴더에서 이어서 측정')
        self.btn_resume.clicked.connect(self.resume_scan)
        self.btn_stop = QPushButton("⏹ 스캔 정지");
        self.btn_stop.clicked.connect(self.stop_scan)
        self.btn_stop.setEnabled(False);
        self.btn_stop.setStyleSheet("background-color: #F44336; color: white; font-weight: bold;")

        self.spin_crop = QDoubleSpinBox();
        self.spin_crop.setRange(0, 10);
        self.spin_crop.setValue(1.5);
        self.spin_crop.setPrefix("허공 무시: ")
        self.spin_ignore = QDoubleSpinBox();
        self.spin_ignore.setRange(0, 10);
        self.spin_ignore.setValue(1.0);
        self.spin_ignore.setPrefix("표면 직후 무시: ")
        ctrl_layout.addWidget(self.btn_start);
        ctrl_layout.addWidget(self.btn_resume);
        ctrl_layout.addWidget(self.btn_stop);
        ctrl_layout.addWidget(self.spin_crop)
        ctrl_layout.addWidget(self.spin_ignore);
        ctrl_layout.addStretch()
        layout.addLayout(ctrl_layout)

        self.lbl_session = QLabel('고속 소프트웨어 스캔: Z 도착 조회 없음 · 매 XY 포인트 자동 저장 · 라이브 스펙트럼 정지')
        self.lbl_session.setWordWrap(True)
        self.lbl_session.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.lbl_session)

        save_layout = QHBoxLayout()
        self.btn_save_raw = QPushButton("💾 1. Raw 3D 스펙트럼 전체 저장");
        self.btn_save_raw.clicked.connect(self.save_raw_data)
        self.chk_stokes = QCheckBox("Stokes(0~1500cm⁻¹) 영역만");
        self.chk_stokes.setChecked(True)
        self.btn_save_map = QPushButton("🗺️ 2. 두께 Map 결과 저장 (CSV)");
        self.btn_save_map.setStyleSheet("background-color: #4CAF50; color: white;");
        self.btn_save_map.clicked.connect(self.save_map_csv)
        self.btn_save_prof = QPushButton("📉 3. 클릭된 픽셀 Profile 저장 (CSV)");
        self.btn_save_prof.setStyleSheet("background-color: #FF9800; color: white;");
        self.btn_save_prof.clicked.connect(self.save_profile_csv)
        self.btn_save_surface = QPushButton("🗺️ 표면 Z Map 저장 (CSV)")
        self.btn_save_surface.clicked.connect(self.save_surface_map_csv)

        save_layout.addWidget(self.btn_save_raw);
        save_layout.addWidget(self.chk_stokes);
        save_layout.addWidget(QLabel("  |  "))
        save_layout.addWidget(self.btn_save_map);
        save_layout.addWidget(self.btn_save_surface);
        save_layout.addWidget(self.btn_save_prof);
        save_layout.addStretch()
        layout.addLayout(save_layout)

        self.progress = QProgressBar()
        layout.addWidget(self.progress)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        map_widget = QWidget()
        map_layout = QVBoxLayout(map_widget)
        self.map_plot = pg.PlotWidget(title="Epi Thickness Map (µm)")
        self.hist = pg.HistogramLUTWidget();
        self.hist.gradient.loadPreset('thermal')

        map_content = QHBoxLayout()
        map_content.addWidget(self.map_plot);
        map_content.addWidget(self.hist)
        map_layout.addLayout(map_content)

        self.img_item = pg.ImageItem(axisOrder='row-major')
        self.map_plot.addItem(self.img_item)
        self.hist.setImageItem(self.img_item)
        self.map_plot.scene().sigMouseClicked.connect(self.on_map_click)
        splitter.addWidget(map_widget)

        self.surface_plot = pg.PlotWidget(title="Surface Z Map (µm)")
        self.surface_img_item = pg.ImageItem(axisOrder='row-major')
        self.surface_plot.addItem(self.surface_img_item)
        splitter.addWidget(self.surface_plot)

        self.prof_plot = pg.PlotWidget(title="Z-Depth Profile at Selected Point")
        splitter.addWidget(self.prof_plot)

        layout.addWidget(splitter, stretch=1)

    def _scan_config(self):
        config = {name: getattr(self, 'sp_' + name).value() for name in (
            'x_start', 'x_end', 'x_step', 'y_start', 'y_end', 'y_step',
            'z_center', 'z_radius', 'z_step', 'z_safe_min', 'z_safe_max')}
        config.update(crop_dist=self.spin_crop.value(), ignore_dist=self.spin_ignore.value(),
                      exposure=float(self.main_window.control_panel.exposure_input.text()),
                      speed=float(self.main_window.control_panel.spin_speed.value()))
        if config['x_start'] > config['x_end'] or config['y_start'] > config['y_end']:
            raise ValueError('XY Start는 End보다 클 수 없습니다.')
        if config['exposure'] <= 0 or not np.isfinite(config['exposure']):
            raise ValueError('노출 시간을 확인하세요.')
        lo, hi = config['z_safe_min'], config['z_safe_max']
        center, radius = config['z_center'], config['z_radius']
        if lo >= hi or center - radius < lo or center + radius > hi:
            raise ValueError('초기 Z 중심 ±범위가 안전 범위를 벗어납니다.')
        if 2 * radius < 3 * config['z_step']:
            raise ValueError('Z 측정 지점이 최소 4개 필요합니다.')
        for axis in ('x', 'y'):
            config['n' + axis] = len(np.arange(config[axis + '_start'],
                config[axis + '_end'] + config[axis + '_step'] / 2, config[axis + '_step']))
        stage = self.main_window.stage
        config['offsets'] = {axis: float(getattr(stage, 'offset_' + axis)) for axis in 'xyz'}
        config['stage_type'] = type(stage).__name__
        config['simulate_stage'] = bool(getattr(stage, 'simulate', False))
        config['camera_geometry'] = self.main_window.cam.homoepi_geometry()
        return config

    def _ready_to_start(self, waves=None):
        if hasattr(self, 'worker') and self.worker.isRunning():
            return False
        if not self.main_window.stage.is_connected or not self.main_window.cam.is_connected:
            raise ValueError('스테이지와 카메라를 먼저 연결하세요.')
        if waves is None:
            waves = self.main_window.spectrum_view.x_axis
        if waves is None or len(waves) == 0:
            raise ValueError('파수축을 먼저 설정하세요.')
        if not np.any((waves >= 760) & (waves <= 790)) or not np.any((waves >= 950) & (waves <= 1000)):
            raise ValueError('파수축에 표면/계면 분석 구간이 없습니다.')
        return True

    def start_scan(self):
        try:
            if not self._ready_to_start():
                return
            config = self._scan_config()
            parent = QFileDialog.getExistingDirectory(self, '자동 저장할 상위 폴더 선택')
            if not parent:
                return
            session = HomoepiSession.create(parent, config, self.main_window.spectrum_view.x_axis)
            self._launch_session(session)
        except Exception as exc:
            QMessageBox.critical(self, 'Homoepi 시작 실패', str(exc))

    def resume_scan(self):
        try:
            if hasattr(self, 'worker') and self.worker.isRunning():
                return
            folder = QFileDialog.getExistingDirectory(self, 'Homoepi_... 측정 폴더 선택')
            if not folder:
                return
            session = HomoepiSession(folder)
            c = session.config
            self._load_session_maps(session)
            if len(session.records) == c['nx'] * c['ny']:
                QMessageBox.information(self, '측정 완료', '모든 포인트가 저장되어 있습니다. 맵/CSV를 확인할 수 있습니다.')
                return
            # Saved data stays viewable/exportable even with hardware offline.
            # The worker uses session.waves; live-view calibration may have reset
            # after restarting the app and is irrelevant to this saved scan.
            if not self._ready_to_start(waves=session.waves):
                return
            stage = self.main_window.stage
            if c['stage_type'] != type(stage).__name__ or c['simulate_stage'] != bool(getattr(stage, 'simulate', False)):
                raise ValueError('저장된 스테이지 종류/시뮬레이션 모드가 현재와 다릅니다.')
            if c['camera_geometry'] != self.main_window.cam.homoepi_geometry():
                raise ValueError('카메라 ROI/binning을 원래 설정으로 복원하세요.')
            if QMessageBox.question(self, '저장된 좌표계로 이어서 측정',
                    f"저장 완료 {len(session.records)}/{c['nx'] * c['ny']} 포인트\n"
                    '시료 장착과 물리적 기준점이 유지되어 있습니까?\n'
                    '저장된 논리 영점과 측정 설정을 복원하고 미완료 XY 포인트부터 재측정합니다.\n'
                    '기준점을 잃었거나 시료를 움직였다면 취소하세요.',
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
                return
            self._launch_session(session)
        except Exception as exc:
            QMessageBox.critical(self, 'Homoepi 재개 실패', str(exc))

    def _load_session_maps(self, session):
        self.session = session
        c = session.config
        self.depth_profiles.clear()
        self.xs = np.arange(c['x_start'], c['x_end'] + c['x_step'] / 2, c['x_step']).tolist()
        self.ys = np.arange(c['y_start'], c['y_end'] + c['y_step'] / 2, c['y_step']).tolist()
        self._thickness_grid = np.full((len(self.ys), len(self.xs)), np.nan)
        self._surface_grid = np.full_like(self._thickness_grid, np.nan)
        self._loading_session = True
        for raw in session.records:
            self.handle_new_data(raw['x'], raw['y'], raw['thickness'], raw)
        self._loading_session = False
        self._recent_point_times = []
        self._draw_maps()
        self.selected_x = self.selected_y = None
        self.prof_plot.clear()
        self.lbl_session.setText(f'자동 저장: {session.path}')
        self.progress.setValue(int(len(session.records) / (c['nx'] * c['ny']) * 100))

    def _launch_session(self, session):
        c = session.config
        self._load_session_maps(session)
        for name in ('x_start', 'x_end', 'x_step', 'y_start', 'y_end', 'y_step',
                     'z_center', 'z_radius', 'z_step', 'z_safe_min', 'z_safe_max'):
            getattr(self, 'sp_' + name).setValue(c[name])
        self.spin_crop.setValue(c['crop_dist'])
        self.spin_ignore.setValue(c['ignore_dist'])
        panel = self.main_window.control_panel
        panel.exposure_input.setText(str(c['exposure']))
        panel.spin_speed.setValue(c['speed'])
        # Stop live acquisition BEFORE the worker owns the camera. No live spectra.
        self.main_window.live_view.timer.stop()
        cooler_timer = getattr(panel, 'cooler_timer', None)
        self._cooler_was_active = bool(cooler_timer is not None and cooler_timer.isActive())
        if cooler_timer is not None:
            cooler_timer.stop()
        self.main_window.is_measuring = False
        panel.btn_start_meas.setText('▶ 라이브 뷰/스펙트럼 모니터링 시작')
        panel.btn_start_meas.setStyleSheet('background-color: #4CAF50; color: white; font-weight: bold;')
        if hasattr(self.main_window, 'pause_stage_position_polling'):
            self.main_window.pause_stage_position_polling()
        else:
            panel.update_timer.stop()
        self.worker = HomoepiWorker(self.main_window,
            c['x_start'], c['x_end'], c['x_step'], c['y_start'], c['y_end'], c['y_step'],
            c['z_center'], c['z_radius'], c['z_step'], crop_dist=c['crop_dist'],
            ignore_dist=c['ignore_dist'], z_limits=(c['z_safe_min'], c['z_safe_max']), session=session)
        self.worker.error.connect(self._scan_error)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.update_map.connect(self.handle_new_data)
        self.worker.finished.connect(self.scan_finished)
        self._disabled_widgets = [(widget, widget.isEnabled()) for widget in
            (panel, self.scan_group, self.surf_group, self.spin_crop, self.spin_ignore,
             self.btn_start, self.btn_resume, self.btn_save_raw, self.btn_save_prof)]
        for widget, _ in self._disabled_widgets:
            widget.setEnabled(False)
        self._tab_states = [self.main_window.tabs.isTabEnabled(i)
                            for i in range(self.main_window.tabs.count())]
        for i in range(self.main_window.tabs.count()):
            if self.main_window.tabs.widget(i) is not self:
                self.main_window.tabs.setTabEnabled(i, False)
        self.btn_stop.setEnabled(True)
        self.btn_start.setText('고속 스캔 / 포인트 자동 저장 중')
        self.worker.start()

    def stop_scan(self):
        if hasattr(self, 'worker') and self.worker.isRunning():
            self.worker.stop()
            self.btn_stop.setEnabled(False)
            self.btn_start.setText('중지 중 — 현재 미완료 포인트는 재개 시 재측정')

    def _scan_error(self, message):
        QMessageBox.critical(self, 'Homoepi 중단 — 저장된 폴더에서 재개 가능',
                             f'{message}\n\n자동 저장 폴더: {self.session.path}')

    def scan_finished(self):
        if getattr(self.main_window, '_closing', False):
            return
        for widget, enabled in getattr(self, '_disabled_widgets', []):
            widget.setEnabled(enabled)
        for i, enabled in enumerate(getattr(self, '_tab_states', [])):
            self.main_window.tabs.setTabEnabled(i, enabled)
        self.btn_start.setText('▶ Homoepi 3D 스캔 시작')
        self.btn_stop.setEnabled(False)
        # Live camera/spectrum stays stopped; user can explicitly restart it.
        if self.main_window.control_panel.chk_auto_update.isChecked():
            self.main_window.control_panel.update_timer.start(100)
        if getattr(self, '_cooler_was_active', False):
            self.main_window.control_panel.cooler_timer.start(2000)
        self._draw_maps()

    def handle_new_data(self, x, y, thickness, raw_data):
        self.depth_profiles[(x, y)] = {'thickness': thickness, 'data': raw_data,
            'zs': raw_data.get('surface_z', np.nan), 'zi': raw_data.get('interface_z', np.nan)}
        ix, iy = int(np.searchsorted(self.xs, x)), int(np.searchsorted(self.ys, y))
        self._thickness_grid[iy, ix] = thickness
        self._surface_grid[iy, ix] = raw_data.get('surface_z', np.nan)
        if not getattr(self, '_loading_session', False):
            self._draw_maps()
            saved = len(self.depth_profiles)
            elapsed = raw_data.get('point_total_s', raw_data.get('elapsed_s', 0))
            self._recent_point_times.append(elapsed)
            self._recent_point_times = self._recent_point_times[-20:]
            remaining = len(self.xs) * len(self.ys) - saved
            eta_hours = remaining * np.mean(self._recent_point_times) / 3600
            self.lbl_session.setText(f'저장 완료 {saved} 포인트 | 최근 {elapsed:.2f} s/point | '
                                     f'예상 남은 시간 {eta_hours:.1f} h | {self.session.path}')

    def _draw_maps(self):
        for image, grid in ((self.img_item, self._thickness_grid),
                            (self.surface_img_item, self._surface_grid)):
            if np.isfinite(grid).any():
                image.setImage(grid)
            else:
                image.clear()

    def on_map_click(self, ev):
        if hasattr(self, 'worker') and self.worker.isRunning():
            return
        if not hasattr(self, 'xs') or not hasattr(self, 'ys') or not self.depth_profiles:
            return

        pos = self.img_item.mapFromScene(ev.scenePos())
        ix, iy = int(pos.x()), int(pos.y())

        if 0 <= ix < len(self.xs) and 0 <= iy < len(self.ys):
            self.selected_x = self.xs[ix]
            self.selected_y = self.ys[iy]
            x_val, y_val = self.selected_x, self.selected_y

            if (x_val, y_val) in self.depth_profiles:
                pt_data = self.depth_profiles[(x_val, y_val)]
                raw = pt_data["data"]

                z_arr = raw["z"]
                spectra_arr = raw["spectra"]
                waves = raw["waves"]

                mask_776 = (waves >= 760) & (waves <= 790)
                area_776 = np.sum(spectra_arr[:, mask_776], axis=1)

                mask_intf = (waves >= 950) & (waves <= 1000)
                waves_intf = waves[mask_intf]

                spec_intf = spectra_arr[:, mask_intf]
                spec_intf_bg = spec_intf - np.min(spec_intf, axis=1, keepdims=True)
                weighted_spec = spec_intf_bg ** 2
                peak_weighted_com = np.sum(weighted_spec * waves_intf, axis=1) / (np.sum(weighted_spec, axis=1) + 1e-9)

                norm_area = (area_776 - np.min(area_776)) / (np.ptp(area_776) + 1e-9)
                raw_peak = peak_weighted_com
                norm_peak = (raw_peak - np.min(raw_peak)) / (np.ptp(raw_peak) + 1e-9)

                self.prof_plot.clear()
                self.prof_plot.addLegend(offset=(10, 10))

                self.prof_plot.plot(z_arr, norm_area, pen=None, symbol='s', symbolSize=6, symbolBrush='b',
                                    name="Surface (776cm⁻¹)")

                popt_s = raw.get('surface_fit')
                popt_i = raw.get('interface_fit')
                if popt_s is not None:
                    self.prof_plot.plot(z_arr, sigmoid(z_arr, *popt_s),
                                        pen=pg.mkPen(color='b', width=2), name="Surface Fit")
                    self.prof_plot.addItem(
                        pg.InfiniteLine(pt_data['zs'], angle=90,
                                        pen=pg.mkPen('b', width=2, style=Qt.PenStyle.DashLine)))
                self.prof_plot.plot(z_arr, norm_peak, pen=None, symbol='o',
                                    symbolSize=6, symbolBrush='g', name="Interface Pos")
                if popt_i is not None:
                    self.prof_plot.plot(z_arr, sigmoid(z_arr, *popt_i),
                                        pen=pg.mkPen(color='r', width=2), name="Interface Fit")
                    self.prof_plot.addItem(
                        pg.InfiniteLine(pt_data['zi'], angle=90,
                                        pen=pg.mkPen('r', width=2, style=Qt.PenStyle.DashLine)))

                pt_data['popt_i'] = popt_i
                pt_data['norm_area'] = norm_area
                pt_data['peak'] = raw_peak
                if raw.get('fit_error'):
                    info_text = (f"📍 X: {x_val} µm, Y: {y_val} µm\n"
                                 f"{raw['fit_error']}\n다음 측정 중심: {raw['z_ref']:.3f} µm")
                else:
                    info_text = (f"📍 X: {x_val} µm, Y: {y_val} µm\n"
                                 f"🎯 Thickness: {pt_data['thickness']:.3f} µm\n"
                                 f"Surface Z: {pt_data['zs']:.3f} µm, Interface Z: {pt_data['zi']:.3f} µm")

                text_item = pg.TextItem(info_text, color='k', anchor=(0, 0))
                self.prof_plot.addItem(text_item)
                text_item.setPos(z_arr[0], 1.0)

    def save_raw_data(self):
        if not self.depth_profiles: return
        path, _ = QFileDialog.getSaveFileName(self, "Save Raw Data", "", "CSV (*.csv)")
        if not path: return

        sample_data = next(iter(self.depth_profiles.values()))["data"]
        waves = sample_data["waves"]

        if self.chk_stokes.isChecked():
            valid_wave_mask = (waves >= 0) & (waves <= 1500)
            waves_to_save = waves[valid_wave_mask]
        else:
            valid_wave_mask = np.ones(len(waves), dtype=bool)
            waves_to_save = waves

        headers = ["X(um)", "Y(um)", "Z(um)"] + [f"{w:.2f}" for w in waves_to_save]
        with open(path, 'w', newline='', encoding='utf-8-sig') as output:
            writer = csv.writer(output)
            writer.writerow(headers)
            for (x, y), val in self.depth_profiles.items():
                z_arr = val['data']['z']
                spectra_arr = val['data']['spectra']
                for i, z in enumerate(z_arr):
                    writer.writerow([x, y, z] + spectra_arr[i, valid_wave_mask].tolist())
        print(f"✅ Raw Data saved to {path}.")

    def save_map_csv(self):
        if not self.depth_profiles: return
        path, _ = QFileDialog.getSaveFileName(self, "Save Map CSV", "live_thickness_map.csv", "CSV Files (*.csv)")
        if not path: return

        export_data = []
        for (x, y), val in self.depth_profiles.items():
            export_data.append({
                'X (um)': x, 'Y (um)': y,
                'Thickness (um)': val.get('thickness', np.nan),
                'Surface Z (um)': val.get('zs', np.nan),
                'Interface Z (um)': val.get('zi', np.nan),
                'Sweep Center Z (um)': val.get('data', {}).get('z_ref', np.nan),
                'Surface Found': val.get('data', {}).get('surface_found', False),
                'Interface Found': val.get('data', {}).get('interface_found', False),
                'Fit Error': val.get('data', {}).get('fit_error', '')
            })
        pd.DataFrame(export_data).to_csv(path, index=False, encoding='utf-8-sig')
        print(f"✅ Map Saved: {path}")

    def save_surface_map_csv(self):
        if not self.depth_profiles:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Surface Z Map CSV", "live_surface_z_map.csv", "CSV Files (*.csv)")
        if not path:
            return
        rows = []
        for (x, y), val in self.depth_profiles.items():
            raw = val["data"]
            rows.append({
                'X (um)': x, 'Y (um)': y,
                'Surface Z (um)': val['zs'],
                'Sweep Center Z (um)': raw['z_ref'],
                'Fit Status': ('both' if raw.get('interface_found') else
                               'surface_only' if raw.get('surface_found') else 'no_surface'),
                'Fit Error': raw.get('fit_error', ''),
            })
        pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')
        print(f"✅ Surface Z Map Saved: {path}")

    def save_profile_csv(self):
        if self.selected_x is None or self.selected_y is None:
            print("먼저 맵에서 픽셀을 클릭하여 프로파일을 띄워주세요.")
            return

        data = self.depth_profiles.get((self.selected_x, self.selected_y))
        if not data: return
        path, _ = QFileDialog.getSaveFileName(self, "Save Profile CSV",
                                              f"live_profile_X{self.selected_x}_Y{self.selected_y}.csv",
                                              "CSV Files (*.csv)")
        if not path: return

        raw = data["data"]
        z_ref = float(raw.get('z_ref', 0.0) or 0.0)
        df_export = pd.DataFrame({
            'Z_Depth (um)': raw['z'],
            'Z_Rel_to_Sweep_Center (um)': np.asarray(raw['z'], dtype=float) - z_ref,
            'Norm_Area (0-1)': data.get('norm_area', np.nan),
            'Interface_Peak_Pos (cm-1)': data.get('peak', np.nan)
        })

        if data.get('popt_i') is not None and data.get('thickness', 0) > 0:
            df_export['Interface_Fit_Curve'] = sigmoid(raw['z'], *data['popt_i'])
        else:
            df_export['Interface_Fit_Curve'] = np.nan

        df_export.to_csv(path, index=False, encoding='utf-8-sig')
        print(f"✅ Profile Saved: {path}")


class LibrarySearchWidget(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.library_db = {}
        self.target_data = None

        self.init_ui()

    def init_ui(self):
        layout = QHBoxLayout(self)

        left_panel = QGroupBox("Library Search Control")
        left_layout = QVBoxLayout(left_panel)
        left_panel.setFixedWidth(350)

        self.btn_load_target = QPushButton("📁 분석할 스펙트럼 불러오기 (.csv)")
        self.btn_load_target.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold; height: 35px;")
        self.btn_load_target.clicked.connect(self.load_target_spectrum)

        self.btn_load_library = QPushButton("📚 라이브러리 폴더 지정하기")
        self.btn_load_library.clicked.connect(self.load_library_folder)

        self.lbl_lib_status = QLabel("현재 로드된 라이브러리: 0개")
        self.lbl_lib_status.setStyleSheet("color: #ff9800;")

        self.btn_run_search = QPushButton("🔍 자동 매칭 분석 시작")
        self.btn_run_search.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; height: 40px;")
        self.btn_run_search.clicked.connect(self.run_search)

        self.list_results = QListWidget()
        self.list_results.itemClicked.connect(self.on_result_clicked)

        left_layout.addWidget(self.btn_load_target)
        left_layout.addWidget(self.btn_load_library)
        left_layout.addWidget(self.lbl_lib_status)
        left_layout.addSpacing(20)
        left_layout.addWidget(self.btn_run_search)
        left_layout.addWidget(QLabel(
            "<b>매칭 결과 랭킹 (유사도 %):</b><br><span style='color:gray; font-size:11px;'>항목을 클릭하면 그래프에 겹쳐서 표시됩니다.</span>"))
        left_layout.addWidget(self.list_results)

        self.plot_compare = pg.PlotWidget(title="Spectrum Analysis & Comparison")
        self.plot_compare.setLabel('bottom', "Raman Shift", units="cm⁻¹")
        self.plot_compare.setLabel('left', "Normalized Intensity")
        self.plot_compare.addLegend()

        self.target_line = self.plot_compare.plot(pen=pg.mkPen('w', width=2), name="Target Spectrum")
        self.match_line = self.plot_compare.plot(pen=pg.mkPen('g', width=2, style=Qt.PenStyle.DashLine),
                                                 name="Library Match")

        layout.addWidget(left_panel)
        layout.addWidget(self.plot_compare, stretch=1)

    def _read_csv(self, file_path):
        try:
            data = []
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    parts = line.split(',')
                    if len(parts) < 2: parts = line.split('\t')
                    if len(parts) >= 2:
                        try:
                            x_val = float(parts[0])
                            y_val = float(parts[1])
                            data.append([x_val, y_val])
                        except ValueError:
                            pass

            if len(data) > 0:
                data = np.array(data)
                x, y = data[:, 0], data[:, 1]
                y_min = np.min(y)
                y_norm = y - y_min
                y_max = np.max(y_norm)
                if y_max > 0: y_norm = y_norm / y_max
                return x, y_norm
            else:
                print(f"[Library] 에러: 파일에 유효한 숫자 데이터가 없습니다. ({file_path})")
                return None, None
        except Exception as e:
            print(f"[Library] 파일 읽기 에러 ({file_path}): {e}")
            return None, None

    def load_target_spectrum(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Target Spectrum", "",
                                                   "CSV Files (*.csv);;Text Files (*.txt)")
        if file_path:
            x, y = self._read_csv(file_path)
            if x is not None:
                self.target_data = (x, y)
                self.target_line.setData(x, y)
                self.match_line.setData([], [])
                self.list_results.clear()
                self.plot_compare.setTitle(f"Target: {os.path.basename(file_path)}")

    def load_library_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Library Folder")
        if folder_path:
            self.library_db.clear()
            for file_name in os.listdir(folder_path):
                if file_name.endswith('.csv') or file_name.endswith('.txt'):
                    path = os.path.join(folder_path, file_name)
                    x, y = self._read_csv(path)
                    if x is not None:
                        mat_name = os.path.splitext(file_name)[0]
                        self.library_db[mat_name] = (x, y)

            self.lbl_lib_status.setText(f"현재 로드된 라이브러리: {len(self.library_db)}개")

    def run_search(self):
        if self.target_data is None:
            QMessageBox.warning(self, "알림", "먼저 분석할 타겟 스펙트럼을 불러오세요.")
            return
        if not self.library_db:
            QMessageBox.warning(self, "알림", "라이브러리 데이터가 없습니다. 폴더를 지정해주세요.")
            return

        tx, ty = self.target_data
        results = []

        for mat_name, (lx, ly) in self.library_db.items():
            sort_idx = np.argsort(lx)
            lx_sorted, ly_sorted = lx[sort_idx], ly[sort_idx]
            ly_interp = np.interp(tx, lx_sorted, ly_sorted)

            dot_product = np.dot(ty, ly_interp)
            norm_target = np.linalg.norm(ty)
            norm_lib = np.linalg.norm(ly_interp)

            similarity = 0.0
            if norm_target > 0 and norm_lib > 0:
                similarity = dot_product / (norm_target * norm_lib)

            results.append((mat_name, similarity * 100))

        results.sort(key=lambda item: item[1], reverse=True)
        self.list_results.clear()

        for i, (name, score) in enumerate(results):
            icon = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else "🔹"
            item = QListWidgetItem(f"{icon} {i + 1}위: {name} (일치율: {score:.1f}%)")
            item.setData(Qt.ItemDataRole.UserRole, name)
            self.list_results.addItem(item)
            if i == 0 and score > 80.0:
                item.setForeground(QBrush(QColor("#4CAF50")))

        if self.list_results.count() > 0:
            self.on_result_clicked(self.list_results.item(0))

    def on_result_clicked(self, item):
        mat_name = item.data(Qt.ItemDataRole.UserRole)
        if mat_name in self.library_db:
            lx, ly = self.library_db[mat_name]
            self.match_line.setData(lx, ly)
            self.plot_compare.setTitle(f"Target vs {mat_name}")


class ControlPanelWidget(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.setMinimumWidth(450)
        try:
            self.calibration_settings = load_settings()
        except (OSError, ValueError) as exc:
            self.calibration_settings = validate_settings(DEFAULT_SETTINGS)
            QMessageBox.warning(self, "Calibration Settings",
                                f"보정 설정을 불러오지 못해 기본값을 사용합니다.\n{SETTINGS_PATH}\n{exc}")

        self.active_pairs = []
        self.pair_counter = 1
        self.colors = ['#00BFFF', '#FF8C00', '#32CD32', '#FF1493']

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)

        # [1. Hardware Connection]
        conn_group = QGroupBox("Hardware Connection")
        conn_layout = QGridLayout()

        self.btn_cam_connect = QPushButton("카메라 연결")
        self.btn_stage_connect = QPushButton("스테이지 연결")

        self.combo_com_port = QComboBox()
        available_ports = [port.device for port in serial.tools.list_ports.comports()]
        if available_ports:
            self.combo_com_port.addItems(available_ports)
        else:
            self.combo_com_port.addItem("COM3")

        self.btn_find_index = QPushButton("Find Index (영점)")
        self.btn_find_index.setStyleSheet("background-color: #FFE082; font-weight: bold;")
        self.btn_find_index.clicked.connect(self.main_window.run_find_index)
        self.btn_find_index.setEnabled(False)

        conn_layout.addWidget(self.btn_cam_connect, 0, 0, 1, 3)
        conn_layout.addWidget(QLabel("Stage Port:"), 1, 0)
        conn_layout.addWidget(self.combo_com_port, 1, 1, 1, 2)
        conn_layout.addWidget(self.btn_stage_connect, 2, 0, 1, 2)
        conn_layout.addWidget(self.btn_find_index, 2, 2, 1, 1)

        self.btn_cam_connect.clicked.connect(self.main_window.toggle_camera)
        self.btn_stage_connect.clicked.connect(self.main_window.toggle_stage)
        conn_group.setLayout(conn_layout)
        scroll_layout.addWidget(conn_group)

        # [2. Camera Settings]
        cam_group = QGroupBox("Camera Settings")
        cam_layout = QFormLayout()

        self.chk_cooler = QCheckBox("Sensor Cooler (자동 켜기)")
        self.chk_cooler.setChecked(True)
        self.chk_cooler.stateChanged.connect(lambda state: self.main_window.cam.set_cooler(bool(state)))

        self.lbl_sensor_temp = QLabel("현재 온도: -- ℃")
        self.lbl_sensor_temp.setStyleSheet("color: #00e5ff; font-weight: bold; margin-left: 10px;")

        cooler_layout = QHBoxLayout()
        cooler_layout.addWidget(self.chk_cooler)
        cooler_layout.addWidget(self.lbl_sensor_temp)
        cooler_layout.addStretch()

        self.sensor_mode_combo = QComboBox()
        self.sensor_mode_combo.addItems(["AREA (1)", "PROGRESSIVE (12)", "PHOTON RESOLVING (18)"])
        self.exposure_input = QLineEdit("0.01")
        self.binning_combo = QComboBox()
        self.binning_combo.addItems(["1x1", "2x2", "4x4"])

        roi_layout = QHBoxLayout()
        self.roi_start = QLineEdit("1144");
        self.roi_height = QLineEdit("8")
        roi_layout.addWidget(QLabel("Y:"));
        roi_layout.addWidget(self.roi_start)
        roi_layout.addWidget(QLabel("H:"));
        roi_layout.addWidget(self.roi_height)

        cam_layout.addRow("센서 쿨러:", cooler_layout)
        cam_layout.addRow("센서 모드:", self.sensor_mode_combo)
        cam_layout.addRow("노출 시간(s):", self.exposure_input)
        cam_layout.addRow("비닝 (Binning):", self.binning_combo)
        cam_layout.addRow("ROI 범위:", roi_layout)

        self.btn_apply_cam = QPushButton("카메라 설정 적용")
        self.btn_apply_cam.clicked.connect(self.apply_camera_settings)
        cam_layout.addRow(self.btn_apply_cam)

        self.chk_hw_trigger = QCheckBox("⚡ 하드웨어 트리거 활성화 (초고속 맵핑)")
        self.chk_hw_trigger.setStyleSheet("color: #E040FB; font-weight: bold;")
        self.chk_hw_trigger.setChecked(False)

        self.btn_trigger_test = QPushButton("⚡ 트리거 통신 테스트")
        self.btn_trigger_test.setStyleSheet("background-color: #9C27B0; color: white; font-weight: bold;")
        self.btn_trigger_test.clicked.connect(self.run_hardware_trigger_test)

        trigger_layout = QHBoxLayout()
        trigger_layout.addWidget(self.chk_hw_trigger)
        trigger_layout.addWidget(self.btn_trigger_test)
        cam_layout.addRow("하드웨어 연동:", trigger_layout)

        cam_group.setLayout(cam_layout)
        scroll_layout.addWidget(cam_group)

        self.cooler_timer = QTimer()
        self.cooler_timer.timeout.connect(self.update_sensor_temperature)
        self.cooler_timer.start(2000)

        # [3. Calibration Settings]
        calib_group = QGroupBox("Calibration Settings")
        calib_layout = QGridLayout()
        self.btn_auto_si = QPushButton("Si 피크 자동 보정 (520 cm⁻¹)")
        self.btn_auto_si.setStyleSheet("background-color: #009688; color: white; font-weight: bold;")
        self.btn_auto_si.clicked.connect(self.apply_auto_si_calibration)
        calib_layout.addWidget(self.btn_auto_si, 0, 0, 1, 2)
        calib_layout.addWidget(QLabel("Excitation Laser (nm):"), 1, 0)
        self.spin_laser = QDoubleSpinBox();
        self.spin_laser.setRange(200, 1500);
        self.spin_laser.setValue(self.calibration_settings["laser_wavelength_nm"])
        calib_layout.addWidget(self.spin_laser, 1, 1)

        self.px1 = QDoubleSpinBox();
        self.px1.setRange(0, 4096);
        self.px1.setDecimals(1);
        self.px1.setValue(self.calibration_settings["pixels"][0])
        self.wl1 = QDoubleSpinBox();
        self.wl1.setRange(200, 1500);
        self.wl1.setDecimals(2);
        self.wl1.setValue(self.calibration_settings["wavelengths_nm"][0])
        calib_layout.addWidget(self.px1, 3, 0);
        calib_layout.addWidget(self.wl1, 3, 1)

        self.px2 = QDoubleSpinBox();
        self.px2.setRange(0, 4096);
        self.px2.setDecimals(1);
        self.px2.setValue(self.calibration_settings["pixels"][1])
        self.wl2 = QDoubleSpinBox();
        self.wl2.setRange(200, 1500);
        self.wl2.setDecimals(2);
        self.wl2.setValue(self.calibration_settings["wavelengths_nm"][1])
        calib_layout.addWidget(self.px2, 4, 0);
        calib_layout.addWidget(self.wl2, 4, 1)

        self.px3 = QDoubleSpinBox();
        self.px3.setRange(0, 4096);
        self.px3.setDecimals(1);
        self.px3.setValue(self.calibration_settings["pixels"][2])
        self.wl3 = QDoubleSpinBox();
        self.wl3.setRange(200, 1500);
        self.wl3.setDecimals(2);
        self.wl3.setValue(self.calibration_settings["wavelengths_nm"][2])
        calib_layout.addWidget(self.px3, 5, 0);
        calib_layout.addWidget(self.wl3, 5, 1)

        self.btn_apply_calib = QPushButton("3-Point 다항 보정 적용")
        self.btn_apply_calib.setToolTip(f"보정을 적용하고 설정을 저장합니다.\n{SETTINGS_PATH}")
        self.btn_apply_calib.setStyleSheet("background-color: #3F51B5; color: white;")
        self.btn_apply_calib.clicked.connect(self.apply_3pt_calibration)
        calib_layout.addWidget(self.btn_apply_calib, 6, 0, 1, 2)
        calib_group.setLayout(calib_layout)
        scroll_layout.addWidget(calib_group)

        # [4. Temperature Analysis Manager]
        peak_group = QGroupBox("Temperature Analysis Manager")
        self.peak_layout = QVBoxLayout()
        self.btn_add_pair = QPushButton("➕ 온도 측정 쌍 추가")
        self.btn_add_pair.clicked.connect(self.add_temp_pair)
        self.peak_layout.addWidget(self.btn_add_pair)
        self.cards_layout = QVBoxLayout()
        self.peak_layout.addLayout(self.cards_layout)
        peak_group.setLayout(self.peak_layout)
        scroll_layout.addWidget(peak_group)

        # [5. Piezo Stage Control]
        stage_master_group = QGroupBox("Piezo Stage Control")
        stage_master_layout = QVBoxLayout()

        pos_group = QGroupBox("Current Position & Zero")
        pos_layout = QGridLayout()

        self.chk_auto_update = QCheckBox("Auto Update (10Hz)")
        self.chk_auto_update.setChecked(True)
        self.chk_auto_update.stateChanged.connect(self.toggle_auto_update)

        self.btn_refresh = QPushButton("🔄 수동 업데이트")
        self.btn_refresh.setStyleSheet("background-color: #BBDEFB; font-weight: bold;")
        self.btn_refresh.clicked.connect(self.manual_update_indicator)

        self.chk_absolute = QCheckBox("Show Absolute (Hardware) Position")

        self.lbl_x = QLabel("X: 0.000 µm")
        self.lbl_y = QLabel("Y: 0.000 µm")
        self.lbl_z = QLabel("Z: 0.000 µm")
        font = self.lbl_x.font();
        font.setPointSize(12);
        font.setBold(True)
        self.lbl_x.setFont(font);
        self.lbl_y.setFont(font);
        self.lbl_z.setFont(font)

        self.btn_set_zero = QPushButton("SET ZERO (현재 위치를 상대 영점으로)")
        self.btn_set_zero.setStyleSheet("background-color: #C8E6C9;")
        self.btn_set_zero.clicked.connect(self.set_zero)

        pos_layout.addWidget(self.chk_auto_update, 0, 0)
        pos_layout.addWidget(self.btn_refresh, 0, 1)
        pos_layout.addWidget(self.chk_absolute, 1, 0, 1, 2)
        pos_layout.addWidget(self.lbl_x, 2, 0, 1, 2)
        pos_layout.addWidget(self.lbl_y, 3, 0, 1, 2)
        pos_layout.addWidget(self.lbl_z, 4, 0, 1, 2)
        pos_layout.addWidget(self.btn_set_zero, 5, 0, 1, 2)
        pos_group.setLayout(pos_layout)
        stage_master_layout.addWidget(pos_group)

        go_group = QGroupBox("Saved / Target Position (Go To)")
        go_layout = QGridLayout()

        self.radio_go_rel = QRadioButton("Relative")
        self.radio_go_abs = QRadioButton("Absolute")
        self.radio_go_abs.setChecked(True)

        self.input_go_x = QDoubleSpinBox();
        self.input_go_x.setRange(-25000, 25000);
        self.input_go_x.setDecimals(3)
        self.input_go_y = QDoubleSpinBox();
        self.input_go_y.setRange(-25000, 25000);
        self.input_go_y.setDecimals(3)
        self.input_go_z = QDoubleSpinBox();
        self.input_go_z.setRange(-25000, 25000);
        self.input_go_z.setDecimals(3)

        self.btn_go = QPushButton("GO")
        self.btn_go.setStyleSheet("background-color: #AED581; font-weight: bold; height: 30px;")
        self.btn_go.clicked.connect(self.go_target)

        go_layout.addWidget(self.radio_go_abs, 0, 0)
        go_layout.addWidget(self.radio_go_rel, 0, 1)
        go_layout.addWidget(QLabel("X:"), 1, 0);
        go_layout.addWidget(self.input_go_x, 1, 1)
        go_layout.addWidget(QLabel("Y:"), 2, 0);
        go_layout.addWidget(self.input_go_y, 2, 1)
        go_layout.addWidget(QLabel("Z:"), 3, 0);
        go_layout.addWidget(self.input_go_z, 3, 1)
        go_layout.addWidget(self.btn_go, 4, 0, 1, 2)
        go_group.setLayout(go_layout)
        stage_master_layout.addWidget(go_group)

        ctrl_group = QGroupBox("Motion Control (Speed & Mode)")
        ctrl_layout = QGridLayout()

        self.spin_speed = QDoubleSpinBox()
        self.spin_speed.setRange(0.1, 8000);
        self.spin_speed.setValue(1000);
        self.spin_speed.setSuffix(" µm/s")
        self.btn_apply_speed = QPushButton("Apply Speed")
        self.btn_apply_speed.clicked.connect(self.apply_speed)

        self.radio_jog_step = QRadioButton("Stepping")
        self.radio_jog_cont = QRadioButton("Continuous")
        self.radio_jog_step.setChecked(True)

        self.spin_step = QDoubleSpinBox()
        self.spin_step.setRange(0.001, 1000);
        self.spin_step.setValue(1.0);
        self.spin_step.setSuffix(" µm")

        ctrl_layout.addWidget(QLabel("Speed:"), 0, 0);
        ctrl_layout.addWidget(self.spin_speed, 0, 1);
        ctrl_layout.addWidget(self.btn_apply_speed, 0, 2)
        ctrl_layout.addWidget(self.radio_jog_step, 1, 0);
        ctrl_layout.addWidget(self.radio_jog_cont, 1, 1)
        ctrl_layout.addWidget(QLabel("Move Step:"), 2, 0);
        ctrl_layout.addWidget(self.spin_step, 2, 1)
        ctrl_group.setLayout(ctrl_layout)
        stage_master_layout.addWidget(ctrl_group)

        jog_group = QGroupBox("Relative Motion (Jog)")
        jog_layout = QGridLayout()

        self.btn_y_plus = QPushButton("∧\n+y");
        self.btn_y_minus = QPushButton("∨\n-y")
        self.btn_x_minus = QPushButton("<\n-x");
        self.btn_x_plus = QPushButton(">\n+x")
        self.btn_z_plus = QPushButton("∧\n(+z)");
        self.btn_z_minus = QPushButton("∨\n(-z)")
        self.btn_stop = QPushButton("STOP");
        self.btn_stop.setStyleSheet("background-color: #EF9A9A; font-weight: bold;")
        self.btn_stop.clicked.connect(lambda: self.main_window.stage.stop_motion())

        self.setup_jog_btn(self.btn_y_plus, 0, 1, 0);
        self.setup_jog_btn(self.btn_y_minus, 0, -1, 0)
        self.setup_jog_btn(self.btn_x_plus, 1, 0, 0);
        self.setup_jog_btn(self.btn_x_minus, -1, 0, 0)
        self.setup_jog_btn(self.btn_z_plus, 0, 0, 1);
        self.setup_jog_btn(self.btn_z_minus, 0, 0, -1)

        jog_layout.addWidget(self.btn_y_plus, 0, 1);
        jog_layout.addWidget(self.btn_x_minus, 1, 0)
        jog_layout.addWidget(self.btn_x_plus, 1, 2);
        jog_layout.addWidget(self.btn_y_minus, 2, 1)
        jog_layout.addWidget(self.btn_z_plus, 0, 3);
        jog_layout.addWidget(self.btn_z_minus, 2, 3)
        jog_layout.addWidget(self.btn_stop, 3, 0, 1, 4)
        jog_group.setLayout(jog_layout)
        stage_master_layout.addWidget(jog_group)

        stage_master_group.setLayout(stage_master_layout)
        scroll_layout.addWidget(stage_master_group)

        self.btn_start_meas = QPushButton("▶ 라이브 뷰/스펙트럼 모니터링 시작")
        self.btn_start_meas.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; height: 35px;")
        self.btn_start_meas.clicked.connect(self.main_window.toggle_measurement)
        scroll_layout.addWidget(self.btn_start_meas)

        scroll_layout.addStretch()
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll)

        self._is_updating = False
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.auto_update_indicator)
        self.update_timer.start(100)

    def run_hardware_trigger_test(self):
        if not self.main_window.stage.is_connected or not self.main_window.cam.is_connected:
            QMessageBox.warning(self, "경고", "스테이지와 카메라가 모두 연결되어 있어야 합니다.")
            return

        was_live_running = getattr(self.main_window, 'is_measuring', False)

        try:
            if was_live_running: self.main_window.toggle_measurement()
            self.main_window.cam.stop_capture()

            if not self.main_window.cam.set_trigger_mode("EXTERNAL"):
                QMessageBox.critical(self, "실패", "카메라가 외부 트리거 모드로 변경되지 않았습니다!")
                return

            self.main_window.cam.start_capture()
            print("[Trigger Test] 1단계: 카메라 대기 상태(노이즈) 검증 중 (1초)...")
            ghost_frame = self.main_window.cam.grab_frame()

            if ghost_frame is not None and not np.all(ghost_frame == 0):
                QMessageBox.critical(
                    self, "가짜 신호(노이즈) 감지!",
                    "스테이지가 펄스를 쏘지도 않았는데 카메라가 스스로 사진을 찍었습니다!\n케이블 연결 및 극성을 확인하세요."
                )
                return

            print("[Trigger Test] 1단계 통과: 카메라가 정상적으로 외부 신호를 기다립니다.")
            self.main_window.stage.set_trigger_out(axis='x', value='0.0')
            self.main_window.stage.send_command("MR x5.000", wait_for_ack=False)

            print("[Trigger Test] 2단계: 진짜 펄스 신호 대기 중...")
            frame = self.main_window.cam.grab_frame()

            if frame is not None and not np.all(frame == 0):
                QMessageBox.information(self, "성공 🎉", "스테이지의 펄스 신호를 정확한 타이밍에 받아 프레임을 캡처했습니다!")
            else:
                QMessageBox.critical(self, "실패",
                                     "카메라가 트리거 신호를 받지 못했습니다(타임아웃).\n케이블 핀(TO -> Trigger IN) 연결을 다시 확인해 주세요.")

        except Exception as e:
            QMessageBox.warning(self, "에러", f"테스트 중 오류 발생:\n{e}")

        finally:
            self.main_window.stage.set_trigger_out(axis='x', value='0')
            self.main_window.cam.stop_capture()
            self.main_window.cam.set_trigger_mode("INTERNAL")

            if was_live_running:
                self.main_window.toggle_measurement()
            elif hasattr(self, '_update_ui_labels'):
                self._update_ui_labels()

    def toggle_auto_update(self, state):
        if state == Qt.CheckState.Checked.value:
            self.update_timer.start(100)
        else:
            self.update_timer.stop()

    def auto_update_indicator(self):
        if getattr(self, '_is_updating', False): return
        self._is_updating = True
        try:
            self._update_ui_labels()
        except Exception:
            pass
        finally:
            self._is_updating = False

    def manual_update_indicator(self):
        if not self.main_window.stage.is_connected:
            QMessageBox.warning(self, "오류", "스테이지가 연결되어 있지 않습니다.")
            return
        self._update_ui_labels()
        print("[UI] 위치 수동 업데이트 완료")

    def _update_ui_labels(self):
        if self.main_window.stage.is_connected:
            log_x, log_y, log_z = self.main_window.stage.read_position()
            if self.chk_absolute.isChecked():
                self.lbl_x.setText(f"X: {self.main_window.stage.hard_x:.3f} µm (Abs)")
                self.lbl_y.setText(f"Y: {self.main_window.stage.hard_y:.3f} µm (Abs)")
                self.lbl_z.setText(f"Z: {self.main_window.stage.hard_z:.3f} µm (Abs)")
            else:
                self.lbl_x.setText(f"X: {log_x:.3f} µm")
                self.lbl_y.setText(f"Y: {log_y:.3f} µm")
                self.lbl_z.setText(f"Z: {log_z:.3f} µm")

    def set_zero(self):
        if self.main_window.stage.is_connected:
            timer_was_active = False
            if hasattr(self, 'update_timer') and self.update_timer.isActive():
                self.update_timer.stop()
                timer_was_active = True

            self.main_window.stage.set_zero()
            self._update_ui_labels()

            if timer_was_active:
                self.update_timer.start(100)

    def apply_speed(self):
        if self.main_window.stage.is_connected:
            self.main_window.stage.set_speed(self.spin_speed.value())

    def go_target(self):
        if not self.main_window.stage.is_connected: return
        x = self.input_go_x.value();
        y = self.input_go_y.value();
        z = self.input_go_z.value()
        if self.radio_go_abs.isChecked():
            self.main_window.stage.move_absolute(x, y, z)
        else:
            self.main_window.stage.move_relative(x, y, z)
        QTimer.singleShot(100, self._update_ui_labels)

    def setup_jog_btn(self, btn, dx, dy, dz):
        btn.pressed.connect(lambda: self.jog_start(dx, dy, dz))
        btn.released.connect(self.jog_stop)

    def jog_start(self, dx, dy, dz):
        if not self.main_window.stage.is_connected: return
        if self.radio_jog_step.isChecked():
            step = self.spin_step.value()
            self.main_window.stage.move_relative(dx * step, dy * step, dz * step)
            QTimer.singleShot(100, self._update_ui_labels)
        else:
            large_step = 10000.0
            self.main_window.stage.move_relative(dx * large_step, dy * large_step, dz * large_step)

    def jog_stop(self):
        if not self.main_window.stage.is_connected: return
        if self.radio_jog_cont.isChecked():
            self.main_window.stage.stop_motion()
            QTimer.singleShot(200, self._update_ui_labels)

    def apply_camera_settings(self):
        cam = self.main_window.cam
        if not cam.is_connected: return
        try:
            cam.set_exposure_time(float(self.exposure_input.text()))
            cam.set_binning(int(self.binning_combo.currentText()[0]))
            cam.set_roi(int(self.roi_start.text()), int(self.roi_height.text()))
        except:
            pass

    def apply_auto_si_calibration(self):
        from scipy.signal import find_peaks
        try:
            spectrum = getattr(self.main_window.spectrum_view, 'current_y_data', None)
            if spectrum is None or len(spectrum) == 0: return
            mid_idx = len(spectrum) // 2
            margin = 50
            left_region = spectrum[:mid_idx - margin]
            right_region = spectrum[mid_idx + margin:]
            prom_left = np.max(left_region) * 0.05
            peaks_left, _ = find_peaks(left_region, prominence=prom_left)
            prom_right = np.max(right_region) * 0.05
            peaks_right, _ = find_peaks(right_region, prominence=prom_right)
            if len(peaks_left) == 0 or len(peaks_right) == 0: return

            px_left_si = peaks_left[-1]
            px_right_si = peaks_right[0] + mid_idx + margin

            if spectrum[px_left_si] > spectrum[px_right_si]:
                px_stokes, px_anti_stokes = px_left_si, px_right_si
            else:
                px_stokes, px_anti_stokes = px_right_si, px_left_si

            shift_diff = 520.45 - (-520.45)
            px_diff = px_stokes - px_anti_stokes
            if px_diff == 0: return
            slope = shift_diff / px_diff
            intercept = 520.45 - (slope * px_stokes)

            new_x_axis = np.arange(len(spectrum)) * slope + intercept
            self.main_window.spectrum_view.x_axis = new_x_axis
            self.main_window.spectrum_view.is_calibrated = True
            self.main_window.spectrum_view.calibration_func = lambda px: px * slope + intercept
        except Exception as e:
            print(f"Auto Calib Error: {e}")

    def apply_3pt_calibration(self):
        laser_wl = self.spin_laser.value()
        pixels = [self.px1.value(), self.px2.value(), self.px3.value()]
        wavelengths = [self.wl1.value(), self.wl2.value(), self.wl3.value()]
        try:
            settings = validate_settings({"laser_wavelength_nm": laser_wl,
                                          "pixels": pixels, "wavelengths_nm": wavelengths})
            self.main_window.spectrum_view.apply_calibration_quadratic(pixels, wavelengths, laser_wl)
        except Exception as e:
            QMessageBox.critical(self, "Calibration Error", f"캘리브레이션 실패:\n{str(e)}")
            return
        try:
            save_settings(settings)
            self.calibration_settings = settings
            self.main_window.statusBar().showMessage("3-Point 캘리브레이션 적용 및 설정 저장 완료!")
        except OSError as e:
            QMessageBox.warning(self, "Calibration Settings",
                                f"보정은 적용되었지만 설정 저장에 실패했습니다.\n{SETTINGS_PATH}\n{e}")

    def add_temp_pair(self):
        colors = ['#00e5ff', '#ff9800', '#00e676', '#e040fb', '#ffeb3b']
        new_id = len(self.active_pairs) + 1
        assigned_color = colors[(new_id - 1) % len(colors)]
        target_layout = self.main_window.spectrum_view.pair_control_layout
        pair = TempPair(new_id, self.main_window, target_layout, color_hex=assigned_color)
        self.active_pairs.append(pair)
        self.cards_layout.addWidget(pair.lbl_temp)

    def remove_temp_pair(self, pair):
        self.active_pairs.remove(pair)
        pair.remove_from_plot()

    def update_sensor_temperature(self):
        # Scan workers own the camera: avoid concurrent DCAM property reads
        # from this GUI timer, including during scan setup and cleanup.
        for view_name, worker_names in (
            ('mapping_view', ('mapping_worker',)),
            ('homoepi_view', ('worker',)),
            ('zcorr_mapping_view', ('map_worker', 'focus_worker', 'point_spec_worker')),
        ):
            view = getattr(self.main_window, view_name, None)
            for worker_name in worker_names:
                worker = getattr(view, worker_name, None)
                if worker is not None and worker.isRunning():
                    self.lbl_sensor_temp.setText("현재 온도: 조회 일시 중지 (스캔 중)")
                    return
        if self.main_window.cam.is_connected:
            temp = self.main_window.cam.get_temperature()
            if temp is not None:
                color = "#00e5ff" if temp < 0 else "#ff9800"
                self.lbl_sensor_temp.setStyleSheet(f"color: {color}; font-weight: bold; margin-left: 10px;")
                self.lbl_sensor_temp.setText(f"현재 온도: {temp:.1f} ℃")
            else:
                self.lbl_sensor_temp.setText("현재 온도: 읽기 오류")
        else:
            self.lbl_sensor_temp.setStyleSheet("color: #888888; margin-left: 10px;")
            self.lbl_sensor_temp.setText("현재 온도: -- ℃ (연결 안 됨)")


# ===================================================================================
# 🎯 [ADD-ON] Z 자동 보정 맵핑 (Z-Corrected Mapping)
#   - 기능은 기존 "Mapping & Scan"의 XY 2D 맵핑과 동일.
#   - 차이점: 스캔 범위 안 5×5 격자 25개 기준점에서 Z 초점을 자동으로 찾아 표면(bowing/tilt)을 모델링하고,
#             맵핑 중 각 (X, Y)마다 Z를 실시간으로 보정하여 초점을 유지한다.
#   - 기존 클래스/함수는 전혀 수정하지 않는 독립 모듈이다.
# ===================================================================================

ZC_MODEL_PLANE = 'plane'
ZC_MODEL_BOWING = 'bowing'
ZC_MODEL_QUAD = 'quad'

# Z 보정 맵핑에서는 보정면의 연속 Z를 이 절대 격자에 맞춰 명령한다.
# 단위는 um이며, 0.1 um = 100 nm이다. 고정된 0점 기준으로 반올림하므로
# 동일한 XY 좌표는 스캔 방향이나 이전 이동 이력과 관계없이 동일한 Z를 사용한다.
ZC_Z_COMMAND_QUANTUM_UM = 0.1

# 모델별 필요한 최소 기준점 수 (= 계수 개수)
ZC_MODEL_NPARAM = {ZC_MODEL_PLANE: 3, ZC_MODEL_BOWING: 5, ZC_MODEL_QUAD: 6}
# 계수가 부족하거나 배치가 특이할 때 강등되는 순서
ZC_MODEL_FALLBACK = {ZC_MODEL_QUAD: ZC_MODEL_BOWING,
                     ZC_MODEL_BOWING: ZC_MODEL_PLANE,
                     ZC_MODEL_PLANE: None}


class ZSurfaceModel:
    """기준점들의 (X, Y, Z_focus)로 표면 형상을 피팅한다.

    plane  : z = a0 + a1x + a2y                              (기울기만, 최소 3점)
    bowing : z = a0 + a1x + a2y + a3xy + a4(x²+y²)           (등방 보윙, 최소 5점)
    quad   : z = a0 + a1x + a2y + a3xy + a4x² + a5y²         (완전 2차, 최소 6점)
             → 25점(5×5)에서 과결정 최소자승이 되어 초점 노이즈가 평균화되고
               X/Y 방향 곡률을 각각 독립적으로 잡아낸다.
    """

    def __init__(self, model=ZC_MODEL_QUAD):
        self.model = model
        self.coeffs = None
        self.x0 = 0.0
        self.y0 = 0.0
        self.rms = float('nan')
        self.residuals = None
        self.n_points = 0

    @staticmethod
    def _design(model, x, y):
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        ones = np.ones_like(x)
        if model == ZC_MODEL_PLANE:
            return np.column_stack([ones, x, y])
        if model == ZC_MODEL_QUAD:
            return np.column_stack([ones, x, y, x * y, x * x, y * y])
        return np.column_stack([ones, x, y, x * y, x * x + y * y])

    def fit(self, xs, ys, zs):
        xs = np.asarray(xs, dtype=float).ravel()
        ys = np.asarray(ys, dtype=float).ravel()
        zs = np.asarray(zs, dtype=float).ravel()

        valid = ~(np.isnan(xs) | np.isnan(ys) | np.isnan(zs))
        xs, ys, zs = xs[valid], ys[valid], zs[valid]
        if len(zs) < 3:
            raise ValueError("보정면 계산에는 최소 3개의 유효한 기준점이 필요합니다.")

        self.x0 = float(np.mean(xs))
        self.y0 = float(np.mean(ys))

        # 점 개수가 모자라면 한 단계씩 자동 강등
        model = self.model
        while model is not None and len(zs) < ZC_MODEL_NPARAM[model]:
            model = ZC_MODEL_FALLBACK[model]
        if model is None:
            raise ValueError("보정면 계산에는 최소 3개의 유효한 기준점이 필요합니다.")

        # 배치가 특이(일직선·격자 퇴화 등)해서 rank가 모자라도 자동 강등
        while True:
            A = self._design(model, xs - self.x0, ys - self.y0)
            coeffs, _res, rank, _sv = np.linalg.lstsq(A, zs, rcond=None)
            if rank >= A.shape[1] or ZC_MODEL_FALLBACK[model] is None:
                break
            model = ZC_MODEL_FALLBACK[model]

        self.model = model
        self.coeffs = coeffs
        self.n_points = int(len(zs))
        fit_z = A @ coeffs
        self.residuals = zs - fit_z
        self.rms = float(np.sqrt(np.mean(self.residuals ** 2)))
        return self

    def is_ready(self):
        return self.coeffs is not None

    def evaluate(self, x, y):
        if self.coeffs is None:
            return np.zeros_like(np.atleast_1d(np.asarray(x, dtype=float)))
        A = self._design(self.model,
                         np.atleast_1d(np.asarray(x, dtype=float)) - self.x0,
                         np.atleast_1d(np.asarray(y, dtype=float)) - self.y0)
        return A @ self.coeffs

    def evaluate_scalar(self, x, y):
        if self.coeffs is None:
            return 0.0
        return float(np.atleast_1d(self.evaluate(x, y))[0])

    def describe(self):
        if self.coeffs is None:
            return "보정면 미계산"
        c = self.coeffs
        if self.model == ZC_MODEL_PLANE:
            body = (f"Z = {c[0]:+.4f} {c[1]:+.5f}·x' {c[2]:+.5f}·y'")
            name = "Plane (기울기)"
        elif self.model == ZC_MODEL_QUAD:
            body = (f"Z = {c[0]:+.4f} {c[1]:+.5f}·x' {c[2]:+.5f}·y' "
                    f"{c[3]:+.6f}·x'y' {c[4]:+.6f}·x'² {c[5]:+.6f}·y'²")
            name = "Quadratic (완전 2차)"
        else:
            body = (f"Z = {c[0]:+.4f} {c[1]:+.5f}·x' {c[2]:+.5f}·y' "
                    f"{c[3]:+.6f}·x'y' {c[4]:+.6f}·(x'²+y'²)")
            name = "Bowing (등방 보윙)"
        dof = max(0, self.n_points - ZC_MODEL_NPARAM[self.model])
        dof_txt = f", 자유도 {dof}" if dof > 0 else ", 정확보간(잔차=0)"
        return (f"[{name}] 기준점 {self.n_points}개{dof_txt} | RMS 잔차 {self.rms:.4f} μm\n"
                f"{body}\n(x' = x−{self.x0:.2f}, y' = y−{self.y0:.2f})")


    # ------------------------- 보정면 파일 입출력 -------------------------
    def to_dict(self):
        """계수만으로 보정면을 재현할 수 있는 직렬화 형태를 만든다."""
        if self.coeffs is None:
            raise ValueError("보정면이 아직 계산되지 않았습니다.")
        return {
            'tag': ZC_SURFACE_FILE_TAG,
            'version': ZC_SURFACE_FILE_VERSION,
            'model': self.model,
            'coeffs': [float(c) for c in np.asarray(self.coeffs, dtype=float).ravel()],
            'x0': float(self.x0),
            'y0': float(self.y0),
            'rms': (float(self.rms) if np.isfinite(self.rms) else None),
            'n_points': int(self.n_points),
            'describe': self.describe(),
        }

    @classmethod
    def from_dict(cls, payload):
        """to_dict() 결과에서 보정면을 복원한다. 기준점은 필요하지 않다."""
        if not isinstance(payload, dict):
            raise ValueError("보정면 파일 형식이 올바르지 않습니다.")
        tag = str(payload.get('tag', '')).strip()
        if tag and tag != ZC_SURFACE_FILE_TAG:
            raise ValueError(f"보정면 파일이 아닙니다 (tag={tag!r}).")
        model = str(payload.get('model', ZC_MODEL_QUAD)).strip().lower()
        if model not in ZC_MODEL_NPARAM:
            raise ValueError(f"알 수 없는 보정면 모델입니다: {model!r}")
        coeffs = np.asarray(payload.get('coeffs', []), dtype=float).ravel()
        expected = ZC_MODEL_NPARAM[model]
        if coeffs.size != expected:
            raise ValueError(
                f"{model} 모델은 계수 {expected}개가 필요하지만 "
                f"{coeffs.size}개가 들어 있습니다.")
        if not np.all(np.isfinite(coeffs)):
            raise ValueError("보정면 계수에 유한하지 않은 값이 있습니다.")
        obj = cls(model)
        obj.coeffs = coeffs
        obj.x0 = float(payload.get('x0', 0.0))
        obj.y0 = float(payload.get('y0', 0.0))
        rms = payload.get('rms', None)
        obj.rms = float(rms) if rms is not None else float('nan')
        obj.n_points = int(payload.get('n_points', expected))
        obj.residuals = None
        return obj


# 보정면 단독 파일(.json)의 식별자. 기준점 CSV와 달리 계수만 담고 있어
# Homoepi 같은 다른 스캔 탭에서 기준점을 다시 측정하지 않고 바로 불러쓸 수 있다.
ZC_SURFACE_FILE_TAG = 'raman-z-surface'
ZC_SURFACE_FILE_VERSION = 1


def zc_save_surface_plane(path, surface, meta=None):
    """보정면 계수를 .json 한 개로 저장한다."""
    payload = surface.to_dict()
    if meta:
        payload['meta'] = dict(meta)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def _zc_refit_surface_from_csv(path):
    """기준점 CSV(save_surface_info 출력)에서 보정면을 다시 피팅한다."""
    header_comment = ''
    skip = 0
    with open(path, 'r', encoding='utf-8-sig') as f:
        for line in f:
            if line.lstrip().startswith('#'):
                header_comment += ' ' + line.strip().lstrip('#').strip()
                skip += 1
            else:
                break
    df = pd.read_csv(path, skiprows=skip, encoding='utf-8-sig')
    cols = {str(c).strip(): c for c in df.columns}

    def _col(*names):
        for name in names:
            if name in cols:
                return cols[name]
        raise ValueError(
            f"보정면 CSV에 '{names[0]}' 열이 없습니다. "
            "Z 보정 스캔 탭의 '기준점/보정면 저장' 파일을 사용하세요.")

    cx, cy, cz = _col('X(um)'), _col('Y(um)'), _col('Z_focus(um)')

    mask = None
    for flag in ('InFit', 'Used'):
        if flag in cols:
            mask = df[cols[flag]].astype(str).str.strip().str.lower().isin(
                ('true', '1', 'yes', 'y', 't'))
            break
    sub = df if mask is None else df[mask]

    low = header_comment.lower()
    if 'plane' in low:
        model = ZC_MODEL_PLANE
    elif 'bowing' in low:
        model = ZC_MODEL_BOWING
    else:
        model = ZC_MODEL_QUAD

    surface = ZSurfaceModel(model).fit(
        pd.to_numeric(sub[cx], errors='coerce'),
        pd.to_numeric(sub[cy], errors='coerce'),
        pd.to_numeric(sub[cz], errors='coerce'))
    return surface, {'source': 'csv', 'header': header_comment.strip()}


def zc_load_surface_plane(path):
    """보정면 파일을 읽어 (ZSurfaceModel, payload)를 돌려준다.

    .json : 계수를 그대로 복원한다 (권장).
    .csv  : 기준점 표에서 보정면을 다시 피팅한다 (하위 호환).
    """
    ext = os.path.splitext(str(path))[1].lower()
    if ext == '.csv':
        return _zc_refit_surface_from_csv(path)
    with open(path, 'r', encoding='utf-8-sig') as f:
        payload = json.load(f)
    return ZSurfaceModel.from_dict(payload), payload


def _zc_simulate_spectrum(x_axis, sim_pos):
    """카메라 미연결 시, Z 보정 기능을 검증할 수 있는 가상 스펙트럼.
    가상의 휜(bowed) 표면을 두고 Z가 표면에 가까울수록 신호가 강해진다."""
    x_axis = np.asarray(x_axis, dtype=float)
    n = len(x_axis)
    if sim_pos is None:
        return np.random.normal(20.0, 3.0, n)
    sx, sy, sz = sim_pos
    z_surf = 1.5 + 0.02 * sx - 0.015 * sy + 0.0015 * (sx ** 2 + sy ** 2)
    focus = 1.0 / (1.0 + ((sz - z_surf) / 1.5) ** 2)
    center = float(np.mean(x_axis)) if n else 520.0
    peak = 3000.0 * focus / (1.0 + ((x_axis - center) / 4.0) ** 2)
    return peak + np.random.normal(20.0, 3.0, n)


def _zc_acquire_spectrum(cam, x_axis, exposure_time, sim_pos=None, n_avg=1):
    """소프트웨어 스텝 방식으로 스펙트럼 1개(또는 n_avg 평균)를 취득한다."""
    n_avg = max(1, int(n_avg))
    acc = None
    ok = 0
    for _ in range(n_avg):
        spec = None
        if cam.is_connected:
            frame = None
            max_retries = max(1, int((exposure_time + 2.0) / 0.015))
            for _r in range(max_retries):
                temp_frame = cam.grab_frame()
                if temp_frame is not None and hasattr(temp_frame, 'ndim'):
                    frame = temp_frame
                    break
                time.sleep(0.01)
            if frame is not None:
                raw_1d = np.sum(frame, axis=0) if frame.ndim == 2 else frame
                spec = np.full(len(x_axis), np.nan)
                m = min(len(raw_1d), len(x_axis))
                spec[:m] = raw_1d[:m]
        else:
            time.sleep(min(max(exposure_time, 0.001), 0.05))
            spec = _zc_simulate_spectrum(x_axis, sim_pos)

        if spec is not None:
            acc = spec if acc is None else acc + spec
            ok += 1

    if acc is None or ok == 0:
        return np.full(len(x_axis), np.nan)
    return acc / ok


def _zc_focus_metric(spectrum, x_axis, mode, center, width):
    """Z 초점 판정용 스칼라 지표."""
    if spectrum is None:
        return np.nan
    s = np.asarray(spectrum, dtype=float)
    if s.size == 0 or np.all(np.isnan(s)):
        return np.nan

    if mode == 'band':
        mask = (x_axis >= center - width / 2.0) & (x_axis <= center + width / 2.0)
        if not np.any(mask):
            return np.nan
        seg = s[mask]
        seg = seg[~np.isnan(seg)]
        if seg.size == 0:
            return np.nan
        return float(np.sum(seg - np.min(seg)))  # 밴드 내 배경 제거 면적
    if mode == 'max':
        return float(np.nanmax(s))
    return float(np.nansum(s))


def _zc_refine_peak(z_vals, metrics):
    """등간격 Z 스윕 결과에서 최대점을 포물선 보간으로 서브스텝 정밀화."""
    z = np.asarray(z_vals, dtype=float)
    m = np.asarray(metrics, dtype=float)
    valid = ~np.isnan(m)
    if not np.any(valid):
        return float('nan')
    z, m = z[valid], m[valid]
    k = int(np.argmax(m))
    if 0 < k < len(m) - 1:
        y0, y1, y2 = m[k - 1], m[k], m[k + 1]
        denom = (y0 - 2.0 * y1 + y2)
        if denom != 0:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) <= 1.0:
                dz = z[k + 1] - z[k]
                return float(z[k] + delta * dz)
    return float(z[k])


def _zc_process_spectrum(main_window, x_axis, spectrum_1d, params):
    processed = spectrum_1d.copy()
    if params.get('use_ml', False):
        processed = main_window.spectrum_view.ml_processor.reconstruct_spectrum(
            x_axis, spectrum_1d, main_window.spectrum_view.is_calibrated)
    if params.get('use_gaussian', False):
        processed = apply_gaussian_1d(processed, sigma=1.5)
    if params.get('use_als', False):
        processed = remove_als_baseline(processed, lam=1e4, p=0.01, niter=5)
    return processed


class ZFocusWorker(QThread):
    """활성화된 기준점을 순회하며 각 지점의 최적 Z(초점)를 자동 탐색."""
    REFERENCE_ARRIVAL_WAIT_S = 5.0
    status_signal = pyqtSignal(str)
    curve_signal = pyqtSignal(int, object, object)   # idx, z array, metric array
    # idx, best z, 초점 대비도, 초점 지표 최대값, 창끝 여부
    point_signal = pyqtSignal(int, float, float, float, bool)
    spectrum_signal = pyqtSignal(int, object, float)  # idx, 최적 초점 스펙트럼, best z
    finished_signal = pyqtSignal(bool)

    def __init__(self, main_window, points, z_center, z_range, z_step,
                 metric_mode, band_center, band_width, exposure_time,
                 n_avg=1, settle=0.05, use_fine=True, track_previous=True,
                 z_min=-100.0, z_max=100.0):
        super().__init__()
        self.main_window = main_window
        self.points = points                 # [(idx, x, y), ...]
        self.z_center = z_center
        self.z_range = abs(z_range)
        self.z_step = max(0.01, abs(z_step))
        self.metric_mode = metric_mode
        self.band_center = band_center
        self.band_width = band_width
        self.exposure_time = exposure_time
        self.n_avg = n_avg
        self.settle = settle
        self.use_fine = use_fine
        self.track_previous = track_previous
        self.z_min = z_min
        self.z_max = z_max
        self.is_running = True

    def _wait_interruptibly(self, seconds):
        """고정 대기 중에도 사용자의 중단 요청에 빠르게 반응한다."""
        deadline = time.monotonic() + max(0.0, float(seconds))
        while self.is_running:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return True
            time.sleep(min(0.1, remaining))
        return False

    def _sweep(self, px, py, z_list, x_axis, cam, stage):
        metrics = np.full(len(z_list), np.nan)
        for i, zv in enumerate(z_list):
            if not self.is_running:
                break
            zv = float(np.clip(zv, self.z_min, self.z_max))
            if stage.is_connected:
                stage.move_to_logical(px, py, zv, wait_ack=True)
            time.sleep(self.settle)
            spec = _zc_acquire_spectrum(cam, x_axis, self.exposure_time,
                                        sim_pos=(px, py, zv), n_avg=self.n_avg)
            metrics[i] = _zc_focus_metric(spec, x_axis, self.metric_mode,
                                          self.band_center, self.band_width)
        return metrics

    def run(self):
        cam = self.main_window.cam
        stage = self.main_window.stage
        x_axis = self.main_window.spectrum_view.x_axis

        completed = False
        try:
            center_track = self.z_center
            for n, (idx, px, py) in enumerate(self.points):
                if not self.is_running:
                    break

                self.status_signal.emit(
                    f"Z 자동 탐색 {n + 1}/{len(self.points)} — P{idx + 1} (X={px:.2f}, Y={py:.2f})")

                z_lo = center_track - self.z_range
                z_hi = center_track + self.z_range
                z_list = np.arange(z_lo, z_hi + self.z_step / 2.0, self.z_step)

                # 새 기준점에서는 Z sweep을 시작하기 전에 XY와 첫 Z 위치로
                # 먼저 이동한 뒤 5초를 대기한다. 이 대기는 기준점당 한 번만
                # 적용되며, 각 Z 스텝의 settle 대기와는 별개이다.
                if stage.is_connected and len(z_list) > 0:
                    first_z = float(np.clip(z_list[0], self.z_min, self.z_max))
                    self.status_signal.emit(
                        f"기준점 이동 {n + 1}/{len(self.points)} — P{idx + 1} "
                        f"(X={px:.2f}, Y={py:.2f}), 도착 대기 "
                        f"{self.REFERENCE_ARRIVAL_WAIT_S:.1f}초")
                    stage.move_to_logical(px, py, first_z, wait_ack=True)
                    if not self._wait_interruptibly(self.REFERENCE_ARRIVAL_WAIT_S):
                        break

                self.status_signal.emit(
                    f"Z 자동 탐색 {n + 1}/{len(self.points)} — P{idx + 1} (X={px:.2f}, Y={py:.2f})")
                metrics = self._sweep(px, py, z_list, x_axis, cam, stage)
                if not self.is_running:
                    break

                best = _zc_refine_peak(z_list, metrics)
                plot_z, plot_m = z_list, metrics

                if self.use_fine and np.isfinite(best):
                    fine_step = self.z_step / 4.0
                    fz = np.arange(best - 2.0 * self.z_step,
                                   best + 2.0 * self.z_step + fine_step / 2.0, fine_step)
                    fm = self._sweep(px, py, fz, x_axis, cam, stage)
                    if not self.is_running:
                        break
                    if np.any(~np.isnan(fm)):
                        best = _zc_refine_peak(fz, fm)
                        order = np.argsort(np.concatenate([z_list, fz]))
                        plot_z = np.concatenate([z_list, fz])[order]
                        plot_m = np.concatenate([metrics, fm])[order]

                best = float(np.clip(best, self.z_min, self.z_max))

                # 초점 품질 진단 (표면 잔차와 무관한 물리적 지표)
                #  contrast : 초점 곡선의 봉우리가 얼마나 뚜렷한가 (0~1)
                #  edge     : 최적 Z가 탐색창 끝에 몰려 있는가 (= 진짜 초점이 창 밖)
                mm = np.asarray(plot_m, dtype=float)
                mm = mm[~np.isnan(mm)]
                contrast = 0.0
                peak = 0.0
                if mm.size:
                    peak = float(mm.max())
                    if peak > 0:
                        contrast = float((peak - np.median(mm)) / peak)
                span = float(z_list[-1] - z_list[0]) if len(z_list) > 1 else 0.0
                edge = bool(span > 0 and ((best - z_list[0]) < 0.15 * span or
                                          (z_list[-1] - best) < 0.15 * span))

                self.curve_signal.emit(idx, plot_z, plot_m)
                self.point_signal.emit(idx, best, contrast, peak, edge)

                # 찾은 초점 위치로 이동해 확인용 라만 스펙트럼을 1회 취득
                if np.isfinite(best):
                    if stage.is_connected:
                        stage.move_to_logical(px, py, best, wait_ack=True)
                    time.sleep(max(self.settle, 0.02))
                    focus_spec = _zc_acquire_spectrum(cam, x_axis, self.exposure_time,
                                                      sim_pos=(px, py, best),
                                                      n_avg=self.n_avg)
                    self.spectrum_signal.emit(idx, focus_spec, best)

                if self.track_previous and np.isfinite(best):
                    center_track = best
            else:
                completed = self.is_running
        finally:
            self.status_signal.emit("Z 자동 탐색 종료")

        self.finished_signal.emit(completed)

    def stop(self):
        self.is_running = False


class ZPointSpectrumWorker(QThread):
    """기준점 1개 또는 여러 개로 이동해 라만 스펙트럼을 취득한다 (확인용)."""
    spectrum_signal = pyqtSignal(int, object, float)
    status_signal = pyqtSignal(str)
    finished_signal = pyqtSignal()

    def __init__(self, main_window, idx, x, y, z, exposure_time=0.01,
                 n_avg=1, settle=0.05, batch=None):
        super().__init__()
        self.main_window = main_window
        # batch: [(idx, x, y, z), ...] 가 주어지면 전체 순회 모드
        self.targets = batch if batch else [(idx, x, y, z)]
        self.exposure_time = exposure_time
        self.n_avg = n_avg
        self.settle = settle
        self.is_running = True

    def run(self):
        cam = self.main_window.cam
        stage = self.main_window.stage
        x_axis = self.main_window.spectrum_view.x_axis
        try:
            for n, (idx, px, py, pz) in enumerate(self.targets):
                if not self.is_running:
                    break
                if len(self.targets) > 1:
                    self.status_signal.emit(
                        f"기준점 스펙트럼 측정 {n + 1}/{len(self.targets)} — P{idx + 1}")
                if stage.is_connected:
                    stage.move_to_logical(float(px), float(py), float(pz), wait_ack=True)
                time.sleep(max(self.settle, 0.02))
                spec = _zc_acquire_spectrum(cam, x_axis, self.exposure_time,
                                            sim_pos=(px, py, pz), n_avg=self.n_avg)
                self.spectrum_signal.emit(int(idx), spec, float(pz))
        finally:
            self.finished_signal.emit()

    def stop(self):
        self.is_running = False


class ZCorrectedMappingWorker(QThread):
    """Z 보정 XY 맵핑. 소프트웨어 스텝은 ㄹ자, HW 트리거는 +X fly scan이다."""
    progress_signal = pyqtSignal(int)
    row_finished_signal = pyqtSignal(int)
    finished_signal = pyqtSignal()
    status_signal = pyqtSignal(str)

    # MappingWorker와 같은 의미다. 기본값은 기존 동작(X가 빠른 축, ㄹ자).
    FAST_AXIS = 'x'
    UNIDIRECTIONAL = False

    def __init__(self, main_window, params, map_layers_ref, surface, exposure_time=0.01):
        super().__init__()
        self.main_window = main_window
        self.params = params
        self.map_layers = map_layers_ref
        self.surface = surface
        self.exposure_time = exposure_time
        self.is_running = True
        self.failed = False
        self.error_message = ""

    def _wait_interruptible(self, duration):
        end_time = time.monotonic() + max(0.0, float(duration))
        while self.is_running:
            remaining = end_time - time.monotonic()
            if remaining <= 0:
                return True
            time.sleep(min(0.05, remaining))
        return False

    def _wait_for_stage_target(self, stage, target_x, target_y, target_z,
                               timeout, xy_tolerance, z_tolerance):
        """RP 응답으로 실제 복귀 좌표를 확인한다. 반환값은 (도달 여부, 마지막 좌표)."""
        if not hasattr(stage, 'read_position'):
            return self._wait_interruptible(timeout), stage.get_position()

        deadline = time.monotonic() + max(1.0, float(timeout))
        last_position = None
        while self.is_running and time.monotonic() < deadline:
            try:
                position = stage.read_position()
                if position is not None and len(position) == 3:
                    px, py, pz = map(float, position)
                    if np.all(np.isfinite([px, py, pz])):
                        last_position = (px, py, pz)
                        if (abs(px - target_x) <= xy_tolerance
                                and abs(py - target_y) <= xy_tolerance
                                and abs(pz - target_z) <= z_tolerance):
                            return True, last_position
            except Exception as exc:
                print(f"[Z-Corr Fly] 위치 조회 실패: {exc}")
            if not self._wait_interruptible(0.05):
                break
        return False, last_position

    def _correct_axis_residual(self, stage, axis, target, tolerance):
        """스테이지가 상대 스텝 보정을 지원하면 남은 잔차를 메운다.

        절대 목표를 다시 보내는 방식은 컨트롤러가 이미 '도달'로 판단한 뒤에는
        아무 것도 움직이지 않으므로 잔차를 없앨 수 없다. MF XY는 현재 위치
        기준 상대 스텝(MOVE:JOG)을 제공하므로 그것을 쓴다.
        """
        corrector = getattr(stage, 'correct_axis_residual', None)
        if corrector is None or str(axis).lower() not in ('x', 'y'):
            return False, None
        try:
            return corrector(axis, float(target), float(tolerance))
        except Exception as exc:
            print(f"[Z-Corr Axis] axis={axis} 잔차 보정 실패: {exc}")
            return False, None

    # 백오프 재진입 거리. 컨트롤러의 거친 스텝 하나보다 확실히 커야 한다.
    AXIS_REAPPROACH_BACKOFF_UM = 20.0

    def _reapproach_axis(self, stage, axis, target, tolerance):
        """목표에서 물러났다가 같은 방향으로 재진입해 잔차를 없앤다.

        반환값은 ``(도달 여부, 마지막 실측 위치)``.
        """
        axis_name = str(axis).lower()
        if axis_name not in ('x', 'y'):
            return False, None
        mover = getattr(stage, 'move_axis_to_logical', None)
        if mover is None:
            return False, None

        backoff = float(self.AXIS_REAPPROACH_BACKOFF_UM)
        try:
            for direction in (-1.0, 1.0):
                staging_point = float(target) + direction * backoff
                mover(axis_name, staging_point, timeout=0.5)
                if not self._wait_interruptible(0.25):
                    return False, None
                mover(axis_name, float(target), timeout=0.5)
                if not self._wait_interruptible(0.25):
                    return False, None
                corrected, position = self._correct_axis_residual(
                    stage, axis_name, target, tolerance)
                if position is None:
                    position, _raw = stage.query_axis_position(
                        axis_name, timeout=0.75)
                print(f"[Z-Corr Axis] axis={axis_name} 백오프 재진입 "
                      f"{staging_point:.3f} → {float(target):.3f}: "
                      f"actual={position}")
                if position is None:
                    continue
                if abs(float(position) - float(target)) <= float(tolerance):
                    return True, float(position)
                if corrected:
                    return True, float(position)
        except Exception as exc:
            print(f"[Z-Corr Axis] axis={axis_name} 백오프 재진입 실패: {exc}")
            return False, None
        return False, None

    def _move_axis_with_retry(self, stage, axis, target, timeout, tolerance,
                              retries=1):
        """Move one axis and require a fresh, parseable RP response."""
        last_position = None
        last_raw = ""
        # 축이 멈췄는지 판정할 위치 변화 하한. 실제 이동 중에는 50 ms 사이에
        # 이보다 훨씬 크게 움직인다.
        settle_epsilon = float(getattr(stage, 'JOG_MIN_STEP_UM', 0.01))
        for attempt in range(1, max(1, int(retries)) + 1):
            ack = stage.move_axis_to_logical(axis, float(target), timeout=0.5)
            deadline = time.monotonic() + max(1.0, float(timeout))
            previous_position = None
            stable_reads = 0
            while self.is_running and time.monotonic() < deadline:
                try:
                    position, raw = stage.query_axis_position(axis, timeout=0.5)
                except Exception as exc:
                    # 일시적인 직렬 타임아웃 하나로 맵핑 전체를 중단시키지
                    # 않는다. 다음 반복에서 다시 물어본다.
                    position, raw = None, f"query error: {exc}"
                    stable_reads = 0
                last_raw = raw
                if position is not None:
                    last_position = float(position)
                    if abs(last_position - float(target)) <= float(tolerance):
                        print(f"[Z-Corr Axis] axis={axis}, attempt={attempt}, "
                              f"target={target:.3f}, actual={last_position:.3f}, "
                              f"ack={ack!r}, rp={raw!r}, arrived=True")
                        return True, last_position, last_raw
                    # 목표 밖인데 위치가 더 이상 변하지 않으면 축은 이미 멈춘
                    # 것이다. 남은 타임아웃을 다 기다릴 이유가 없으므로 바로
                    # 잔차 보정으로 넘어간다. (행마다 수 초를 아낀다.)
                    if (previous_position is not None
                            and abs(last_position - previous_position)
                            < settle_epsilon):
                        stable_reads += 1
                        if stable_reads >= 3:
                            break
                    else:
                        stable_reads = 0
                    previous_position = last_position
                if not self._wait_interruptible(0.05):
                    break

            # 거친 스텝이 목표를 살짝 지나쳐 멈춘 경우가 여기에 해당한다.
            corrected, corrected_position = self._correct_axis_residual(
                stage, axis, target, tolerance)
            if corrected_position is not None:
                last_position = corrected_position
            if corrected:
                print(f"[Z-Corr Axis] axis={axis}, attempt={attempt}, "
                      f"target={target:.3f}, actual={last_position:.3f}, "
                      f"arrived=True (상대 스텝 보정)")
                return True, last_position, last_raw

            # 스틱슬립 축은 목표에 이미 도달했다고 판단하면 같은 절대 목표를
            # 다시 받아도 움직이지 않는다. 목표 앞쪽으로 충분히 물러났다가 항상
            # 같은 방향으로 다시 진입시키면 새 궤적이 생성되어 잔차가 사라진다.
            approached, approached_position = self._reapproach_axis(
                stage, axis, target, tolerance)
            if approached_position is not None:
                last_position = approached_position
            if approached:
                print(f"[Z-Corr Axis] axis={axis}, attempt={attempt}, "
                      f"target={target:.3f}, actual={last_position:.3f}, "
                      f"arrived=True (백오프 재진입)")
                return True, last_position, last_raw

            print(f"[Z-Corr Axis] axis={axis}, attempt={attempt}, "
                  f"target={target:.3f}, actual={last_position}, "
                  f"ack={ack!r}, last_rp={last_raw!r}, arrived=False")
            if attempt < retries and not self._wait_interruptible(0.2):
                break
        return False, last_position, last_raw

    def _move_point_with_retry(self, stage, x_val, y_val, z_val, retries=2):
        """맵핑 지점 이동. 일시적 직렬 오류 한 번은 재전송으로 흡수한다."""
        last_error = None
        for attempt in range(1, max(1, int(retries)) + 1):
            try:
                stage.move_to_logical(float(x_val), float(y_val), float(z_val),
                                      wait_ack=False)
                return
            except Exception as exc:
                last_error = exc
                print(f"[Z-Corr Mapping] 지점 이동 {attempt}차 실패 "
                      f"({x_val:.3f}, {y_val:.3f}, {z_val:.3f}): {exc}")
                if attempt >= retries:
                    break
                if not stage.is_connected:
                    reconnect = getattr(stage, 'reconnect', None)
                    if reconnect is None or not reconnect("맵핑 지점 이동"):
                        break
                if not self._wait_interruptible(0.1):
                    break
        raise RuntimeError(f"지점 이동 실패: {last_error}") from last_error

    def _diagnose_axis_readback(self, stage, axis, samples=3):
        """Pause, then record uncached raw RP responses after a move failure."""
        self._wait_interruptible(1.0)
        results = []
        for sample in range(1, max(1, int(samples)) + 1):
            value, raw = stage.query_axis_position(axis, timeout=1.0)
            results.append((value, raw))
            print(f"[Z-Corr Diagnose] axis={axis}, sample={sample}, "
                  f"value={value}, raw={raw!r}")
            if sample < samples:
                self._wait_interruptible(0.2)
        return results

    def _calibrate_fly_speed(self, stage, x_start, x_end, y_value, z_value,
                             desired_speed, return_speed, settle, trigger_step):
        """RP 도달시간으로 SP 명령값을 보정하고 (명령값, 실제속도)를 반환한다."""
        line_span = abs(float(x_end) - float(x_start))
        if line_span < max(200.0, trigger_step * 3.0):
            return desired_speed, None

        calibration_distance = min(
            line_span,
            max(trigger_step * 10.0, min(5000.0, line_span * 0.5)))
        test_x = float(x_start) + calibration_distance
        command_speed = max(0.001, float(desired_speed))
        measured_speed = None

        # The controller can saturate at high SP values, so its command-to-speed
        # response is not reliably linear. Allow enough iterations to reach the
        # low command range instead of aborting after only two measurements.
        max_attempts = 6
        last_safe = None
        previous_measurement = None
        for attempt in range(max_attempts):
            stage.set_speed(command_speed)
            started = time.monotonic()
            stage.move_to_logical(test_x, float(y_value), float(z_value), wait_ack=False)
            expected_time = calibration_distance / max(desired_speed, 0.001)
            arrived, actual = self._wait_for_stage_target(
                stage, test_x, float(y_value), float(z_value),
                max(10.0, min(120.0, expected_time * 5.0 + 5.0)),
                max(0.2, min(1.0, trigger_step * 0.01)), 0.1)
            elapsed = time.monotonic() - started
            if arrived and elapsed > 0:
                measured_speed = calibration_distance / elapsed
            print(f"[Z-Corr Fly] speed calibration {attempt + 1}: "
                  f"SP={command_speed:.6f}, distance={calibration_distance:.1f} μm, "
                  f"elapsed={elapsed:.3f}s, measured={measured_speed}, actual={actual}")

            # 실제 측정은 항상 동일한 x_start에서 시작해야 한다.
            stage.set_speed(return_speed)
            stage.move_to_logical(float(x_start), float(y_value), float(z_value),
                                  wait_ack=True)
            return_time = calibration_distance / max(return_speed, 0.001)
            returned, return_actual = self._wait_for_stage_target(
                stage, float(x_start), float(y_value), float(z_value),
                max(15.0, min(180.0, return_time * 5.0 + 10.0)),
                max(0.2, min(1.0, trigger_step * 0.01)), 0.1)
            if not returned:
                raise RuntimeError(
                    f"속도 보정 후 시작점 복귀 실패: target X={x_start:.3f}, "
                    f"actual={return_actual}")
            if not self._wait_interruptible(max(settle, 0.02)):
                return None, measured_speed

            if measured_speed is None or measured_speed <= 0:
                break
            speed_ratio = measured_speed / max(desired_speed, 0.001)

            # If a command reduction of at least 5x does not reduce the actual
            # speed, SP is not controlling this motion mode. Stop wasting travel
            # on calibration and let the caller use the safe triggered-step path.
            if previous_measurement is not None:
                previous_command, previous_speed = previous_measurement
                if (command_speed <= previous_command * 0.2
                        and measured_speed >= previous_speed * 0.8):
                    print("[Z-Corr Fly] SP command has no effective speed control; "
                          "using hardware-triggered step fallback")
                    return None, measured_speed
            previous_measurement = (command_speed, measured_speed)

            # A slower line only costs time. A faster line can overrun the
            # camera's external-trigger interval, so keep the upper bound tight.
            if measured_speed <= desired_speed * 1.05:
                last_safe = (command_speed, measured_speed)
            if 0.5 <= speed_ratio <= 1.05:
                return command_speed, measured_speed

            correction = max(0.02, min(4.0, 1.0 / speed_ratio))
            command_speed = max(0.001, min(8000.0, command_speed * correction))

        if last_safe is not None:
            return last_safe
        return None, measured_speed

    def _z_row(self, x_points, y_val, use_corr, z_off, z_min, z_max):
        return self._z_line(
            x_points, [y_val] * len(x_points), use_corr, z_off, z_min, z_max)

    def _z_line(self, x_values, y_values, use_corr, z_off, z_min, z_max):
        """Z 보정값을 임의의 XY 경로 위에서 계산한다.

        빠른 축이 X일 수도 Y일 수도 있으므로 한 좌표를 고정하는 대신 두 좌표
        수열을 함께 받는다.
        """
        values = []
        clamped = 0
        for x_val, y_val in zip(x_values, y_values):
            raw_z = (self.surface.evaluate_scalar(x_val, y_val) + z_off
                     if use_corr else z_off)
            bounded_z = float(np.clip(raw_z, z_min, z_max))
            if abs(bounded_z - raw_z) > 1e-9:
                clamped += 1
            if use_corr:
                quantized_z = (round(bounded_z / ZC_Z_COMMAND_QUANTUM_UM)
                               * ZC_Z_COMMAND_QUANTUM_UM)
                bounded_z = float(np.clip(quantized_z, z_min, z_max))
            values.append(bounded_z)
        return np.asarray(values, dtype=float), clamped

    @staticmethod
    def _frame_to_spectrum(frame, x_axis):
        spectrum = np.full(len(x_axis), np.nan)
        if frame is None or not hasattr(frame, 'ndim'):
            return spectrum
        raw_1d = np.sum(frame, axis=0) if frame.ndim == 2 else frame
        count = min(len(raw_1d), len(x_axis))
        spectrum[:count] = raw_1d[:count]
        return spectrum

    def _record_point(self, yi, xi, x_val, y_val, z_val, spectrum_1d,
                      x_axis, active_pairs, virtual_channels, formulas,
                      writer, save_full, shape, params):
        if writer is not None:
            writer.writerow([float(x_val), float(y_val), float(z_val)] + list(spectrum_1d))

        idx = (yi, xi)
        if "적용 Z (μm)" in self.map_layers:
            self.map_layers["적용 Z (μm)"][idx] = z_val

        if save_full:
            if "RAW_SPECTRA" not in self.map_layers:
                self.map_layers["RAW_SPECTRA"] = np.full(
                    (shape[0], shape[1], len(x_axis)), np.nan)
            self.map_layers["RAW_SPECTRA"][yi, xi, :] = spectrum_1d

        if np.all(np.isnan(spectrum_1d)):
            return

        processed_1d = _zc_process_spectrum(self.main_window, x_axis, spectrum_1d, params)
        if "전체 강도" in self.map_layers:
            self.map_layers["전체 강도"][idx] = np.nanmax(processed_1d)

        for pair in active_pairs:
            layer_name = f"온도 (Pair {pair.pair_id})"
            if layer_name in self.map_layers:
                value = pair.update_temperature(x_axis, processed_1d, is_mapping=True)
                self.map_layers[layer_name][idx] = value if value is not None else np.nan

        channel_values = {}
        for channel in virtual_channels:
            value = channel.get_intensity(processed_1d, x_axis)
            channel_values[channel.name] = value
            layer_name = f"채널: {channel.name}"
            if layer_name in self.map_layers:
                self.map_layers[layer_name][idx] = value if value is not None else np.nan

        for formula in formulas:
            layer_name = f"수식: {formula.name}"
            if layer_name in self.map_layers:
                value = formula.evaluate(channel_values)
                self.map_layers[layer_name][idx] = value if value is not None else np.nan

    def run(self):
        cam = self.main_window.cam
        stage = self.main_window.stage
        x_axis = self.main_window.spectrum_view.x_axis
        active_pairs = self.main_window.control_panel.active_pairs
        virtual_channels = self.params['virtual_channels']
        formulas = self.params['formulas']

        p = self.params
        x_points = np.arange(p['x_start'], p['x_end'] + p['x_step'] / 2.0, p['x_step'])
        y_points = np.arange(p['y_start'], p['y_end'] + p['y_step'] / 2.0, p['y_step'])

        use_corr = p['use_correction'] and self.surface is not None and self.surface.is_ready()
        z_off = p['z_offset']
        z_min, z_max = p['z_min'], p['z_max']
        settle = p['settle']
        n_avg = p['n_avg']
        # Fly scan은 X축 위치 트리거에 묶여 있다. 빠른 축이 Y이면 그 경로를
        # 쓸 수 없으므로 스텝 맵핑으로 내려간다.
        use_fly = (bool(p.get('use_hw_trigger', False)) and cam.is_connected
                   and stage.is_connected and len(x_points) > 1
                   and self.FAST_AXIS == 'x')
        original_speed = max(0.1, float(p.get('stage_speed', 1000.0)))

        save_full = p.get('save_full', False)
        f_csv = None
        writer = None
        if save_full:
            f_csv = open(f"ZCorr_Hyperspectral_Data_{time.strftime('%Y%m%d_%H%M%S')}.csv",
                         'w', newline='')
            writer = csv.writer(f_csv)
            writer.writerow(['X(um)', 'Y(um)', 'Z_applied(um)'] + list(x_axis))

        current_pt = 0
        clamped = 0
        failed_rows = []
        camera_external = False
        camera_capture_active = False
        try:
            if use_fly:
                if n_avg != 1:
                    self.status_signal.emit("⚠ Fly scan에서는 측정 평균을 1회로 사용합니다.")

                cam.stop_capture()
                camera_external = True
                if not cam.set_trigger_mode("EXTERNAL"):
                    raise RuntimeError("카메라를 외부 트리거 모드로 전환하지 못했습니다.")

                buffer_count = len(x_points) + 8
                # 캡처는 측정하는 +X 구간에서만 행별로 arm한다. 복귀/준비 중
                # 발생한 펄스는 카메라 버퍼에 들어오지 않는다.
                camera_min = cam.get_min_trigger_interval()
                trigger_period = self.exposure_time + max(settle, 0.02) + 0.02
                if camera_min is not None:
                    trigger_period = max(trigger_period, camera_min + max(settle, 0.02) + 0.01)
                fly_speed = abs(float(p['x_step'])) / trigger_period
                fly_speed_command = fly_speed
                frame_timeout_ms = int(max(1000, (trigger_period + 1.0) * 1000))
                self.status_signal.emit(
                    f"단방향 +X Fly scan: {fly_speed:.1f} μm/s, "
                    f"트리거 간격 {trigger_period:.3f}s")

                for yi, y_val in enumerate(y_points):
                    if not self.is_running:
                        break

                    z_values, row_clamped = self._z_row(
                        x_points, y_val, use_corr, z_off, z_min, z_max)
                    clamped += row_clamped
                    x_start = float(x_points[0])
                    x_end = float(x_points[-1])
                    trigger_step = abs(float(p['x_step']))
                    x_prep = x_start - trigger_step

                    # 복귀와 Y 이동 중에는 위치 트리거를 끈다. 모든 측정 행은 +X이다.
                    # 두 번째 행부터는 먼저 -X로 한 step 실제 이동하여 기존 ㄹ자
                    # 스캔과 동일하게 반대 방향 펄스를 한 번 발생시킨다. 이 더미
                    # 펄스는 아래 base_count 이전이므로 측정 데이터에는 포함되지 않는다.
                    if yi > 0:
                        kick_x, kick_y, kick_z = stage.get_position()
                        stage.set_trigger_out(axis='x', value=f"{-trigger_step:.3f}")
                        stage.set_speed(original_speed)
                        stage.move_to_logical(x_end - trigger_step, kick_y, kick_z,
                                              wait_ack=True)
                        if not self._wait_interruptible(
                                trigger_step / original_speed + max(settle, 0.05)):
                            break
                    stage.set_trigger_out(axis='x', value='0')
                    from_x, from_y, from_z = stage.get_position()
                    stage.set_speed(original_speed)
                    stage.move_to_logical(x_prep, float(y_val), float(z_values[0]),
                                          wait_ack=True)
                    travel = max(abs(x_prep - from_x), abs(float(y_val) - from_y),
                                 abs(float(z_values[0]) - from_z)) / original_speed
                    position_timeout = max(15.0, min(180.0, travel * 5.0 + 10.0))
                    xy_tolerance = float(getattr(
                        stage, 'XY_TOLERANCE_UM',
                        max(0.2, min(1.0, trigger_step * 0.01))))
                    arrived, actual_position = self._wait_for_stage_target(
                        stage, x_prep, float(y_val), float(z_values[0]),
                        position_timeout, xy_tolerance, 0.1)
                    print(f"[Z-Corr Fly] row={yi + 1} prep target="
                          f"({x_prep:.3f}, {float(y_val):.3f}, {float(z_values[0]):.3f}), "
                          f"actual={actual_position}, arrived={arrived}")
                    if not arrived:
                        raise RuntimeError(
                            f"{yi + 1}행 시작점 미도달: target X={x_prep:.3f}, "
                            f"actual={actual_position}")
                    if not self._wait_interruptible(max(settle, 0.02)):
                        break

                    if yi == 0:
                        fly_speed_command, measured_speed = self._calibrate_fly_speed(
                            stage, x_prep, x_end, float(y_val), float(z_values[0]),
                            fly_speed, original_speed, settle, trigger_step)
                        if fly_speed_command is None:
                            self.status_signal.emit(
                                "⚠ SP 속도 제어 미동작: 하드웨어 트리거 스텝 방식으로 전환")
                            print(f"[Z-Corr Fly] speed control unavailable: "
                                  f"target={fly_speed:.3f} μm/s, measured={measured_speed}; "
                                  "fallback=hardware-triggered-step")
                        else:
                            print(f"[Z-Corr Fly] target speed={fly_speed:.3f} μm/s, "
                                  f"SP command={fly_speed_command:.6f}, "
                                  f"verified speed={measured_speed}")

                    # 행 시작 시점의 프레임 수를 기준으로 이번 행을 분리한다.
                    # 기존 ㄹ자 스캔은 +step/-step이 매 행 교대되어 위치 트리거가
                    # 자연스럽게 재무장된다. 단방향에서는 같은 +step 명령이 반복되어
                    # 컨트롤러가 두 번째 행부터 새 설정으로 인식하지 않을 수 있으므로,
                    # 정지 상태에서 반대 부호를 먼저 쓴 뒤 +step으로 강제 재무장한다.
                    stage.set_trigger_out(axis='x', value=f"{-trigger_step:.3f}")
                    if not self._wait_interruptible(0.02):
                        break
                    # Arm the camera only for the measured +X pass. Any trigger
                    # pulses produced during calibration, return, or Y/Z setup
                    # therefore cannot enter this row's frame buffer.
                    cam.start_capture(buffer_count=buffer_count, verbose=False)
                    camera_capture_active = True
                    if not self._wait_interruptible(0.05):
                        break
                    before = cam.get_transfer_info()
                    if before is None:
                        raise RuntimeError(
                            f"{yi + 1}행 카메라 외부 트리거 arm 실패")
                    base_count = before[1] if before is not None else 0
                    stage.set_trigger_out(axis='x', value=f"{trigger_step:.3f}")
                    received = 0
                    if fly_speed_command is None:
                        # SP does not control this controller's GT speed. Move
                        # exactly one trigger interval at a time and wait for the
                        # corresponding exposure before issuing the next move.
                        # This keeps hardware synchronization without overrunning
                        # the camera at the controller's ~30 mm/s free-run speed.
                        current_x = x_prep
                        for xi, (x_val, z_val) in enumerate(zip(x_points, z_values)):
                            if not self.is_running:
                                break
                            if xi > 0 and abs(float(z_val) - float(z_values[xi - 1])) > 1e-9:
                                stage.move_to_logical(
                                    float(current_x), float(y_val), float(z_val),
                                    wait_ack=True)
                                if not self._wait_interruptible(max(settle, 0.02)):
                                    break
                            stage.move_to_logical(
                                float(x_val), float(y_val), float(z_val),
                                wait_ack=False)
                            if not cam.wait_frame_ready(frame_timeout_ms):
                                break
                            info = cam.get_transfer_info()
                            if info is None:
                                break
                            received = max(0, info[1] - base_count)
                            current_x = float(x_val)
                    else:
                        stage.set_speed(fly_speed_command)

                        # X moves continuously to the row end. Z is updated after
                        # each completed exposure for the following trigger point.
                        stage.move_to_logical(x_end, float(y_val), float(z_values[0]),
                                              wait_ack=False)
                        while self.is_running and received < len(x_points):
                            if not cam.wait_frame_ready(frame_timeout_ms):
                                break
                            info = cam.get_transfer_info()
                            if info is None:
                                break
                            received = max(0, info[1] - base_count)
                            if 0 < received < len(x_points):
                                stage.move_to_logical(x_end, float(y_val),
                                                      float(z_values[received]), wait_ack=False)

                    info = cam.get_transfer_info()
                    received = (max(0, info[1] - base_count) if info is not None else received)
                    print(f"[Z-Corr Fly] row={yi + 1}, base={base_count}, "
                          f"received={received}/{len(x_points)}")
                    frames = [None] * len(x_points)
                    if received == len(x_points) and info is not None:
                        newest_index = info[0]
                        first_index = (newest_index - received + 1) % buffer_count
                        for xi in range(len(x_points)):
                            frames[xi] = cam.get_frame_by_index((first_index + xi) % buffer_count)
                    else:
                        failed_rows.append((yi, received))
                        self.status_signal.emit(
                            f"⚠ Y={y_val:.3f}: 트리거 프레임 {received}/{len(x_points)} — 행 무효")

                    # get_frame_by_index returns independent copies. Close the
                    # acquisition before the unmeasured return motion begins.
                    cam.stop_capture(verbose=False)
                    camera_capture_active = False
                    stage.set_trigger_out(axis='x', value='0')

                    for xi, (x_val, z_val, frame) in enumerate(
                            zip(x_points, z_values, frames)):
                        spectrum_1d = self._frame_to_spectrum(frame, x_axis)
                        self._record_point(
                            yi, xi, x_val, y_val, z_val, spectrum_1d,
                            x_axis, active_pairs, virtual_channels, formulas,
                            writer, save_full, (len(y_points), len(x_points)), p)
                        current_pt += 1
                        self.progress_signal.emit(current_pt)

                    self.row_finished_signal.emit(yi)
            else:
                # 빠른 축(줄을 따라 측정하는 축)과 느린 축(줄을 옮기는 축)을
                # 분리한다. 저장 배열은 빠른 축이 무엇이든 (Y, X)로 유지된다.
                if self.FAST_AXIS == 'y':
                    outer_points, inner_points = x_points, y_points
                    outer_label, inner_label = 'X', 'Y'
                    inner_step = abs(float(p['y_step']))
                else:
                    outer_points, inner_points = y_points, x_points
                    outer_label, inner_label = 'Y', 'X'
                    inner_step = abs(float(p['x_step']))

                if self.UNIDIRECTIONAL:
                    # 모든 줄을 - → + 한 방향으로만 측정한다. 줄이 끝나면
                    # 측정 없이 다음 줄의 시작단으로 되돌아간다. 왕복 ㄹ자보다
                    # 이동은 늘지만, 모든 줄이 같은 방향에서 목표에 접근하므로
                    # 스틱슬립 히스테리시스가 줄마다 부호를 바꾸지 않는다.
                    first_row_forward = True
                    self.status_signal.emit(
                        f"Z 보정 단방향 스텝 맵핑: {inner_label}축 - → + 측정, "
                        f"복귀 구간은 측정 없이 이동, {outer_label}축 한 칸씩 전진")
                else:
                    # Hardware trigger unchecked: alternate the fast-axis
                    # direction for every row.  The old implementation always
                    # scanned right to left, so a -25~+25 mm row was followed by
                    # an unnecessary 50 mm return that could exceed the row-start
                    # timeout.
                    first_row_forward = True
                    if stage.is_connected and len(inner_points) > 1:
                        try:
                            axis_index = 1 if self.FAST_AXIS == 'y' else 0
                            current = float(stage.get_position()[axis_index])
                            first_row_forward = (
                                abs(current - float(inner_points[0]))
                                <= abs(current - float(inner_points[-1]))
                            )
                        except Exception:
                            # A stale cached position only affects which endpoint
                            # the first row uses; later rows still snake.
                            first_row_forward = True
                    first_direction = (
                        ("+" if first_row_forward else "-") + inner_label)
                    self.status_signal.emit(
                        f"Z 보정 ㄹ자 스텝 맵핑: 첫 줄 {first_direction}, "
                        f"이후 줄마다 {inner_label} 방향 교대")

                for oi, o_val in enumerate(outer_points):
                    if not self.is_running:
                        break
                    if self.FAST_AXIS == 'y':
                        line_x = [float(o_val)] * len(inner_points)
                        line_y = [float(value) for value in inner_points]
                    else:
                        line_x = [float(value) for value in inner_points]
                        line_y = [float(o_val)] * len(inner_points)
                    z_values, row_clamped = self._z_line(
                        line_x, line_y, use_corr, z_off, z_min, z_max)
                    clamped += row_clamped

                    row_forward = (
                        True if self.UNIDIRECTIONAL
                        else (first_row_forward if oi % 2 == 0
                              else not first_row_forward)
                    )
                    row_indices = (
                        list(range(len(inner_points))) if row_forward
                        else list(range(len(inner_points) - 1, -1, -1))
                    )
                    first_ii = row_indices[0]
                    row_x = float(line_x[first_ii])
                    row_y = float(line_y[first_ii])
                    row_z = float(z_values[first_ii])

                    if stage.is_connected:
                        from_x, from_y, from_z = stage.get_position()
                        stage.set_speed(original_speed)
                        # 0.2~1.0 um 창은 Precibeo 기준이다. MF XY처럼 자기
                        # 도달 허용치를 알리는 스테이지는 그 값을 따른다.
                        xy_tolerance = float(getattr(
                            stage, 'XY_TOLERANCE_UM',
                            max(0.2, min(1.0, inner_step * 0.01))))

                        # Move XYZ together.  MFPrecibeoHybridStage interprets
                        # wait_ack=False as the verified 9 mm/s mapping profile,
                        # while the fallback RP checks below still confirm the
                        # physical target before acquisition starts.
                        stage.move_to_logical(
                            row_x, row_y, row_z, wait_ack=False)
                        axis_plan = (
                            ('x', row_x, float(from_x), xy_tolerance, 2),
                            ('y', row_y, float(from_y), xy_tolerance, 3),
                            ('z', row_z, float(from_z), 0.1, 2),
                        )
                        actual_axes = {}
                        for axis, target, start, tolerance, retries in axis_plan:
                            distance = abs(float(target) - float(start))
                            actual = None
                            raw = ""
                            try:
                                actual, raw = stage.query_axis_position(
                                    axis, timeout=0.75)
                            except Exception as exc:
                                raw = f"initial readback error: {exc}"
                            arrived = (
                                actual is not None
                                and abs(float(actual) - float(target))
                                <= float(tolerance)
                            )

                            # Normally the combined move above has already
                            # arrived. Retry only an axis whose fresh readback is
                            # genuinely outside tolerance or unavailable.
                            if not arrived:
                                axis_timeout = max(
                                    5.0,
                                    min(180.0,
                                        distance / original_speed * 3.0 + 5.0))
                                arrived, actual, raw = self._move_axis_with_retry(
                                    stage, axis, target, axis_timeout, tolerance,
                                    retries=retries)
                            actual_axes[axis] = actual
                            if not arrived:
                                diagnostics = self._diagnose_axis_readback(
                                    stage, axis, samples=3)
                                raise RuntimeError(
                                    f"{outer_label} {oi + 1}번째 줄 "
                                    f"{axis.upper()}축 시작점 미도달: "
                                    f"target={target:.3f}, actual={actual}, "
                                    f"last_rp={raw!r}, diagnostics={diagnostics!r}")
                            if axis == 'x':
                                from_x = actual
                            elif axis == 'y':
                                from_y = actual
                            else:
                                from_z = actual

                        actual_position = (
                            actual_axes.get('x'), actual_axes.get('y'),
                            actual_axes.get('z'))
                        direction = ("+" if row_forward else "-") + inner_label
                        mode = "Uni" if self.UNIDIRECTIONAL else "Snake"
                        print(f"[Z-Corr {mode}] line={oi + 1} ({outer_label}), "
                              f"direction={direction}, prep target="
                              f"({row_x:.3f}, {row_y:.3f}, {row_z:.3f}), "
                              f"actual={actual_position}, arrived=True")

                    for sequence_index, ii in enumerate(row_indices):
                        if not self.is_running:
                            break
                        x_val = float(line_x[ii])
                        y_val = float(line_y[ii])
                        z_val = float(z_values[ii])
                        # 저장 배열은 항상 (Y, X)이다.
                        if self.FAST_AXIS == 'y':
                            yi, xi = ii, oi
                        else:
                            yi, xi = oi, ii
                        if stage.is_connected and sequence_index > 0:
                            self._move_point_with_retry(
                                stage, x_val, y_val, z_val)
                        self._wait_interruptible(settle)
                        spectrum_1d = _zc_acquire_spectrum(
                            cam, x_axis, self.exposure_time,
                            sim_pos=(x_val, y_val, z_val), n_avg=n_avg)
                        self._record_point(
                            yi, xi, x_val, y_val, z_val, spectrum_1d,
                            x_axis, active_pairs, virtual_channels, formulas,
                            writer, save_full, (len(y_points), len(x_points)), p)
                        current_pt += 1
                        self.progress_signal.emit(current_pt)
                    self.row_finished_signal.emit(oi)
        except Exception as exc:
            self.failed = True
            self.error_message = str(exc)
            print(f"[Z-Corr Mapping] 오류: {exc}")
            self.status_signal.emit(f"❌ Z 보정 스캔 오류: {exc}")
        finally:
            if f_csv is not None:
                f_csv.close()
            if stage.is_connected:
                try:
                    stage.set_trigger_out(axis='x', value='0')
                    stage.set_speed(original_speed)
                except Exception:
                    pass
            if camera_external and cam.is_connected:
                try:
                    if camera_capture_active:
                        cam.stop_capture(verbose=False)
                    cam.set_trigger_mode("INTERNAL")
                    cam.start_capture()
                except Exception as exc:
                    print(f"[Z-Corr Mapping] 카메라 복구 실패: {exc}")
            if clamped:
                self.status_signal.emit(f"⚠ Z 안전범위로 제한된 지점 {clamped}개")
            if failed_rows:
                detail = ", ".join(f"{row + 1}행({count})" for row, count in failed_rows[:5])
                self.status_signal.emit(f"⚠ 프레임 수 불일치: {detail}")
            if stage.is_connected and self.is_running and not self.failed:
                print("[Z-Corr Mapping] 스캔 완료. 0점으로 복귀합니다.")
                stage.move_to_logical(0.0, 0.0, 0.0, wait_ack=True)
                time.sleep(0.5)
            elif stage.is_connected and self.failed:
                print("[Z-Corr Mapping] 진단을 위해 오류 위치를 유지합니다. "
                      "자동 0점 복귀를 수행하지 않습니다.")

        self.finished_signal.emit()

    def stop(self):
        self.is_running = False


class ZCorrectedMappingViewWidget(QWidget):
    N_POINTS = 25       # 5 × 5 격자
    GRID_N = 5
    POINT_COLORS = ['#00e5ff', '#ff9800', '#4CAF50', '#e91e63', '#ffeb3b',
                    '#b388ff', '#00e676', '#ff5252', '#80d8ff', '#ff6d00',
                    '#64ffda', '#d500f9', '#c6ff00', '#ff4081', '#40c4ff',
                    '#ffd740', '#69f0ae', '#ea80fc', '#ff8a80', '#84ffff',
                    '#b2ff59', '#ffab40', '#8c9eff', '#f4ff81', '#a7ffeb']

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.virtual_channels = []
        self.formulas = []
        self.map_layers = {}
        self.surface = ZSurfaceModel(ZC_MODEL_QUAD)
        self.focus_curves = {}
        self.sim_total_points = 1

        layout = QHBoxLayout(self)

        # ---------------- 좌측 패널 ----------------
        left_panel = QWidget()
        left_panel.setFixedWidth(440)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(455)
        left_layout = QVBoxLayout(left_panel)

        # 1) XY 스캔 범위
        scan_group = QGroupBox("① XY 스캔 범위 (Zero 기준, μm)")
        scan_layout = QGridLayout()
        scan_layout.addWidget(QLabel("Axis"), 0, 0)
        scan_layout.addWidget(QLabel("Start"), 0, 1)
        scan_layout.addWidget(QLabel("End"), 0, 2)
        scan_layout.addWidget(QLabel("Step"), 0, 3)

        def _mk_spin(vmin, vmax, val, dec=3):
            sb = QDoubleSpinBox()
            sb.setRange(vmin, vmax)
            sb.setDecimals(dec)
            sb.setValue(val)
            return sb

        self.x_start = _mk_spin(-10000, 10000, 0.0)
        self.x_end = _mk_spin(-10000, 10000, 10.0)
        self.x_step = _mk_spin(0.01, 1000, 1.0)
        self.y_start = _mk_spin(-10000, 10000, 0.0)
        self.y_end = _mk_spin(-10000, 10000, 10.0)
        self.y_step = _mk_spin(0.01, 1000, 1.0)

        scan_layout.addWidget(QLabel("X:"), 1, 0)
        scan_layout.addWidget(self.x_start, 1, 1)
        scan_layout.addWidget(self.x_end, 1, 2)
        scan_layout.addWidget(self.x_step, 1, 3)
        scan_layout.addWidget(QLabel("Y:"), 2, 0)
        scan_layout.addWidget(self.y_start, 2, 1)
        scan_layout.addWidget(self.y_end, 2, 2)
        scan_layout.addWidget(self.y_step, 2, 3)
        scan_group.setLayout(scan_layout)
        left_layout.addWidget(scan_group)

        # 2) 25-point (5×5) 기준점
        ref_group = QGroupBox("② Z 보정 기준점 (25-Point / 5×5)")
        ref_layout = QGridLayout()
        ref_layout.setVerticalSpacing(2)
        headers = ["#", "사용", "X (μm)", "Y (μm)", "Z (μm)", "", ""]
        for c, h in enumerate(headers):
            lbl = QLabel(f"<b>{h}</b>")
            ref_layout.addWidget(lbl, 0, c)

        self.pt_use, self.pt_x, self.pt_y, self.pt_z = [], [], [], []
        self.pt_status = []
        for i in range(self.N_POINTS):
            tag = QLabel(f"P{i + 1}")
            tag.setStyleSheet(f"color: {self.POINT_COLORS[i]}; font-weight: bold;")
            chk = QCheckBox()
            chk.setChecked(True)
            sx = _mk_spin(-10000, 10000, 0.0)
            sy = _mk_spin(-10000, 10000, 0.0)
            sz = _mk_spin(-10000, 10000, 0.0)
            sz.setStyleSheet(f"color: {self.POINT_COLORS[i]}; font-weight: bold;")
            btn_now = QPushButton("📍")
            btn_now.setFixedWidth(28)
            btn_now.setToolTip("현재 스테이지 Z 값을 이 기준점에 기록")
            btn_now.clicked.connect(lambda _c=False, k=i: self.capture_current_z(k))
            btn_spec = QPushButton("📷")
            btn_spec.setFixedWidth(28)
            btn_spec.setToolTip("이 기준점(X, Y, Z)으로 이동해 라만 스펙트럼을 측정하고 표시")
            btn_spec.clicked.connect(lambda _c=False, k=i: self.measure_point_spectrum(k))

            ref_layout.addWidget(tag, i + 1, 0)
            ref_layout.addWidget(chk, i + 1, 1)
            ref_layout.addWidget(sx, i + 1, 2)
            ref_layout.addWidget(sy, i + 1, 3)
            ref_layout.addWidget(sz, i + 1, 4)
            ref_layout.addWidget(btn_now, i + 1, 5)
            ref_layout.addWidget(btn_spec, i + 1, 6)

            self.pt_use.append(chk)
            self.pt_x.append(sx)
            self.pt_y.append(sy)
            self.pt_z.append(sz)
            self.pt_status.append(tag)

        row = self.N_POINTS + 1
        btn_auto_place = QPushButton("⬛ 스캔 범위에서 5×5 자동 배치")
        btn_auto_place.clicked.connect(self.auto_place_points)
        ref_layout.addWidget(btn_auto_place, row, 0, 1, 7)

        margin_layout = QHBoxLayout()
        margin_layout.addWidget(QLabel("가장자리 여백 비율:"))
        self.spin_inset = _mk_spin(0.0, 0.45, 0.10, 2)
        self.spin_inset.setSingleStep(0.05)
        self.spin_inset.setToolTip("0 = 스캔 범위 끝단까지, 0.1 = 각 변에서 10% 안쪽")
        margin_layout.addWidget(self.spin_inset)
        margin_layout.addStretch()
        ref_layout.addLayout(margin_layout, row + 1, 0, 1, 7)
        ref_group.setLayout(ref_layout)
        left_layout.addWidget(ref_group)

        # 3) Z 자동 탐색 설정
        focus_group = QGroupBox("③ Z 초점 자동 탐색 (Auto-Focus)")
        focus_layout = QGridLayout()

        self.zf_center = _mk_spin(-10000, 10000, 0.0)
        self.zf_range = _mk_spin(0.1, 1000, 5.0)
        self.zf_step = _mk_spin(0.01, 100, 0.5)
        focus_layout.addWidget(QLabel("탐색 중심 Z:"), 0, 0)
        focus_layout.addWidget(self.zf_center, 0, 1)
        focus_layout.addWidget(QLabel("± 범위:"), 0, 2)
        focus_layout.addWidget(self.zf_range, 0, 3)
        focus_layout.addWidget(QLabel("Z 스텝:"), 1, 0)
        focus_layout.addWidget(self.zf_step, 1, 1)
        focus_layout.addWidget(QLabel("평균 횟수:"), 1, 2)
        self.zf_avg = QSpinBox()
        self.zf_avg.setRange(1, 20)
        self.zf_avg.setValue(1)
        focus_layout.addWidget(self.zf_avg, 1, 3)

        focus_layout.addWidget(QLabel("초점 지표:"), 2, 0)
        self.combo_metric = QComboBox()
        self.combo_metric.addItems(["밴드 적분 (권장)", "전체 최대 강도", "전체 적분"])
        focus_layout.addWidget(self.combo_metric, 2, 1, 1, 3)

        focus_layout.addWidget(QLabel("밴드 중심 / 폭:"), 3, 0)
        self.zf_band_center = _mk_spin(-100000, 100000, 520.0, 2)
        self.zf_band_width = _mk_spin(0.1, 100000, 20.0, 2)
        focus_layout.addWidget(self.zf_band_center, 3, 1)
        focus_layout.addWidget(self.zf_band_width, 3, 2, 1, 2)

        self.chk_fine = QCheckBox("정밀 재탐색 (1/4 스텝)")
        self.chk_fine.setChecked(True)
        self.chk_track = QCheckBox("이전 점 결과를 다음 탐색 중심으로")
        self.chk_track.setChecked(True)
        focus_layout.addWidget(self.chk_fine, 4, 0, 1, 2)
        focus_layout.addWidget(self.chk_track, 4, 2, 1, 2)

        self.btn_autofocus = QPushButton("🎯 25점 Z 자동 측정 시작")
        self.btn_autofocus.setStyleSheet(
            "background-color: #9C27B0; color: white; font-weight: bold; height: 32px;")
        self.btn_autofocus.clicked.connect(self.toggle_autofocus)
        focus_layout.addWidget(self.btn_autofocus, 5, 0, 1, 4)
        focus_group.setLayout(focus_layout)
        left_layout.addWidget(focus_group)

        # 4) 보정면
        surf_group = QGroupBox("④ 보정면 (Surface Fit)")
        surf_layout = QGridLayout()
        surf_layout.addWidget(QLabel("모델:"), 0, 0)
        self.combo_surf_model = QComboBox()
        self.combo_surf_model.addItems(["Quadratic (25점 권장: 완전 2차)",
                                        "Bowing (5점 이상: 등방 보윙)",
                                        "Plane (3점 이상: 기울기만)"])
        surf_layout.addWidget(self.combo_surf_model, 0, 1, 1, 3)

        self.chk_reject_outlier = QCheckBox("초점 실패 지점 자동 제외")
        self.chk_reject_outlier.setChecked(True)
        self.chk_reject_outlier.setToolTip(
            "초점 곡선의 봉우리가 뚜렷하지 않은(=초점을 못 잡은) 기준점의\n"
            "'사용' 체크를 자동으로 해제해 보정면 계산에서 뺍니다.\n\n"
            "표면 잔차가 아니라 초점 곡선 자체의 대비도로 판정하므로,\n"
            "기준점 수가 적어도 오판이 없습니다.")
        surf_layout.addWidget(self.chk_reject_outlier, 1, 0, 1, 2)

        surf_layout.addWidget(QLabel("품질 임계값:"), 1, 2)
        self.spin_contrast_thr = _mk_spin(0.0, 1.0, 0.25, 2)
        self.spin_contrast_thr.setSingleStep(0.05)
        self.spin_contrast_thr.setToolTip(
            "품질점수 = (지표최대 / 전체중앙값) × (초점대비도 / 전체중앙값)\n"
            "다른 기준점들과 비교한 상대 점수이므로 시료·노출·탐색범위가 바뀌어도\n"
            "임계값을 다시 맞출 필요가 없습니다. 정상 ≈ 1.0, 초점 실패 ≈ 0.")
        surf_layout.addWidget(self.spin_contrast_thr, 1, 3)

        self.btn_fit = QPushButton("🧮 보정면 계산 / 미리보기")
        self.btn_fit.setStyleSheet("background-color: #607D8B; color: white; font-weight: bold;")
        self.btn_fit.clicked.connect(self.fit_surface)
        surf_layout.addWidget(self.btn_fit, 2, 0, 1, 4)

        self.lbl_surface = QLabel("보정면 미계산")
        self.lbl_surface.setWordWrap(True)
        self.lbl_surface.setStyleSheet(
            "background-color: #2b2b2b; color: #b0bec5; padding: 6px; border-radius: 4px;")
        surf_layout.addWidget(self.lbl_surface, 3, 0, 1, 4)

        self.chk_use_correction = QCheckBox("✅ 맵핑 시 Z 보정 적용")
        self.chk_use_correction.setChecked(True)
        self.chk_use_correction.setStyleSheet("color: #4CAF50; font-weight: bold;")
        surf_layout.addWidget(self.chk_use_correction, 4, 0, 1, 4)

        surf_layout.addWidget(QLabel("Z 오프셋:"), 5, 0)
        self.spin_z_offset = _mk_spin(-1000, 1000, 0.0)
        self.spin_z_offset.setToolTip("보정면 기준 상대 Z. 보정 미적용 시에는 절대 Z로 사용됩니다.")
        surf_layout.addWidget(self.spin_z_offset, 5, 1)
        surf_layout.addWidget(QLabel("정착 대기(s):"), 5, 2)
        self.spin_settle = _mk_spin(0.0, 5.0, 0.02, 3)
        surf_layout.addWidget(self.spin_settle, 5, 3)

        surf_layout.addWidget(QLabel("Z 안전 최소:"), 6, 0)
        self.spin_z_min = _mk_spin(-10000, 10000, -50.0)
        surf_layout.addWidget(self.spin_z_min, 6, 1)
        surf_layout.addWidget(QLabel("Z 안전 최대:"), 6, 2)
        self.spin_z_max = _mk_spin(-10000, 10000, 50.0)
        surf_layout.addWidget(self.spin_z_max, 6, 3)

        surf_layout.addWidget(QLabel("측정 평균:"), 7, 0)
        self.spin_map_avg = QSpinBox()
        self.spin_map_avg.setRange(1, 20)
        self.spin_map_avg.setValue(1)
        surf_layout.addWidget(self.spin_map_avg, 7, 1)

        self.btn_save_surface = QPushButton("📐 기준점/보정면 저장 (.csv)")
        self.btn_save_surface.clicked.connect(self.save_surface_info)
        surf_layout.addWidget(self.btn_save_surface, 7, 2, 1, 2)

        self.btn_export_plane = QPushButton("📤 보정면만 저장 (.json) → 다른 탭에서 불러쓰기")
        self.btn_export_plane.setStyleSheet(
            "background-color: #455A64; color: white; font-weight: bold;")
        self.btn_export_plane.setToolTip(
            "계산된 보정면 계수만 .json으로 저장합니다.\n"
            "Homoepi 탭에서 이 파일 하나만 불러오면 기준점을 다시 측정하지 않고\n"
            "같은 보정면 위에서 Z 스윕을 할 수 있습니다.")
        self.btn_export_plane.clicked.connect(self.export_surface_plane)
        surf_layout.addWidget(self.btn_export_plane, 8, 0, 1, 4)
        surf_group.setLayout(surf_layout)
        left_layout.addWidget(surf_group)

        # 5) 채널/수식 빌더
        builder_group = QGroupBox("⑤ Virtual Channel & Formula Builder")
        builder_layout = QVBoxLayout()
        self.list_channels = QListWidget()
        self.list_channels.setFixedHeight(80)
        builder_layout.addWidget(self.list_channels)

        self.btn_delete_item = QPushButton("🗑️ 선택 항목 삭제")
        self.btn_delete_item.clicked.connect(self.delete_selected_item)
        builder_layout.addWidget(self.btn_delete_item)

        add_ch_layout = QHBoxLayout()
        self.ch_name = QLineEdit("Ch1")
        self.ch_name.setFixedWidth(40)
        self.ch_mode = QComboBox()
        self.ch_mode.addItems(["적분", "최대값", "피크 위치", "무게중심"])
        self.ch_center = QLineEdit("520")
        self.ch_width = QLineEdit("15")
        btn_add_ch = QPushButton("+ 채널")
        btn_add_ch.clicked.connect(self.add_virtual_channel)
        add_ch_layout.addWidget(self.ch_name)
        add_ch_layout.addWidget(self.ch_mode)
        add_ch_layout.addWidget(QLabel("C:"))
        add_ch_layout.addWidget(self.ch_center)
        add_ch_layout.addWidget(QLabel("W:"))
        add_ch_layout.addWidget(self.ch_width)
        add_ch_layout.addWidget(btn_add_ch)
        builder_layout.addLayout(add_ch_layout)

        add_form_layout = QHBoxLayout()
        self.form_name = QLineEdit("Ratio")
        self.form_name.setFixedWidth(50)
        self.form_expr = QLineEdit("Ch1 / Ch2")
        btn_add_form = QPushButton("+ 수식")
        btn_add_form.clicked.connect(self.add_formula)
        add_form_layout.addWidget(self.form_name)
        add_form_layout.addWidget(self.form_expr)
        add_form_layout.addWidget(btn_add_form)
        builder_layout.addLayout(add_form_layout)
        builder_group.setLayout(builder_layout)
        left_layout.addWidget(builder_group)
        left_layout.addStretch()
        left_scroll.setWidget(left_panel)

        # ---------------- 우측 패널 ----------------
        right_panel = QSplitter(Qt.Orientation.Vertical)

        map_widget = QWidget()
        map_layout = QVBoxLayout(map_widget)
        view_select_layout = QHBoxLayout()
        view_select_layout.addWidget(QLabel("<b>👁️ 시각화 대상 선택:</b>"))
        self.combo_display_target = QComboBox()
        self.combo_display_target.setStyleSheet(
            "color: #00e5ff; font-weight: bold; background-color: #2b2b2b;")
        self.combo_display_target.currentIndexChanged.connect(self.refresh_mapping_display)
        view_select_layout.addWidget(self.combo_display_target, 1)
        map_layout.addLayout(view_select_layout)

        self.glw_map = pg.GraphicsLayoutWidget()
        self.plot_map = self.glw_map.addPlot()
        self.img_item = pg.ImageItem()
        self.plot_map.addItem(self.img_item)
        self.hist = pg.HistogramLUTItem()
        self.hist.setImageItem(self.img_item)
        self.glw_map.addItem(self.hist)
        self.plot_map.hideAxis('left')
        self.plot_map.hideAxis('bottom')
        self.img_item.scene().sigMouseClicked.connect(self.on_map_clicked)
        map_layout.addWidget(self.glw_map)

        bottom_split = QSplitter(Qt.Orientation.Horizontal)

        spectrum_widget = QWidget()
        spectrum_layout = QVBoxLayout(spectrum_widget)

        ref_spec_bar = QHBoxLayout()
        ref_spec_bar.addWidget(QLabel("<b>기준점 스펙트럼:</b>"))
        self.combo_ref_spec = QComboBox()
        self.combo_ref_spec.setStyleSheet("background-color: #2b2b2b;")
        self.combo_ref_spec.currentIndexChanged.connect(self._redraw_ref_spectra)
        ref_spec_bar.addWidget(self.combo_ref_spec)
        self.chk_overlay_ref = QCheckBox("전체 겹쳐보기")
        self.chk_overlay_ref.stateChanged.connect(self._redraw_ref_spectra)
        ref_spec_bar.addWidget(self.chk_overlay_ref)
        btn_measure_all = QPushButton("📷 전체 재측정")
        btn_measure_all.setToolTip("25개 기준점을 현재 Z 값으로 순회하며 스펙트럼을 측정")
        btn_measure_all.clicked.connect(self.measure_all_point_spectra)
        ref_spec_bar.addWidget(btn_measure_all)
        btn_clear_ref = QPushButton("지우기")
        btn_clear_ref.clicked.connect(self.clear_ref_spectra)
        ref_spec_bar.addWidget(btn_clear_ref)
        ref_spec_bar.addStretch()
        spectrum_layout.addLayout(ref_spec_bar)

        self.glw_spec = pg.GraphicsLayoutWidget()
        self.plot_spec = self.glw_spec.addPlot(title="Point Spectrum")
        self.plot_spec.setLabel('bottom', "Wavenumber", units="cm⁻¹")
        self.plot_spec.setLabel('left', "Intensity")
        self.plot_spec.addLegend(offset=(-10, 10))
        self.spec_curve = self.plot_spec.plot(pen='c', name="Map")

        # 초점 판정에 쓰이는 밴드를 음영으로 표시
        self.band_region = pg.LinearRegionItem(movable=False,
                                               brush=pg.mkBrush(255, 255, 0, 30))
        self.band_region.setZValue(-10)
        self.plot_spec.addItem(self.band_region)

        self.point_spectra = {}
        self.point_quality = {}
        self.ref_spec_curves = []
        for i in range(self.N_POINTS):
            c = self.plot_spec.plot(pen=pg.mkPen(self.POINT_COLORS[i], width=2),
                                    name=f"P{i + 1}")
            c.hide()
            self.ref_spec_curves.append(c)
        spectrum_layout.addWidget(self.glw_spec)

        focus_widget = QWidget()
        focus_v = QVBoxLayout(focus_widget)
        self.glw_focus = pg.GraphicsLayoutWidget()
        self.plot_focus = self.glw_focus.addPlot(title="Z Focus Curve (25-Point)")
        self.plot_focus.setLabel('bottom', "Z", units="μm")
        self.plot_focus.setLabel('left', "Focus Metric")
        self.plot_focus.addLegend(offset=(-10, 10))
        self.focus_items = []
        for i in range(self.N_POINTS):
            item = self.plot_focus.plot(pen=pg.mkPen(self.POINT_COLORS[i], width=2),
                                        name=f"P{i + 1}")
            self.focus_items.append(item)
        focus_v.addWidget(self.glw_focus)

        bottom_split.addWidget(spectrum_widget)
        bottom_split.addWidget(focus_widget)
        bottom_split.setSizes([500, 500])

        right_panel.addWidget(map_widget)
        right_panel.addWidget(bottom_split)
        right_panel.setSizes([560, 300])

        control_widget = QWidget()
        control_layout = QVBoxLayout(control_widget)
        self.lbl_scan_status = QLabel("상태: 대기 중")
        self.lbl_scan_status.setStyleSheet("font-weight: bold; color: #ff9800;")
        control_layout.addWidget(self.lbl_scan_status)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        control_layout.addWidget(self.progress_bar)

        self.chk_save_full = QCheckBox("전체 스펙트럼 실시간 저장 (.csv)")
        self.chk_save_full.setStyleSheet("color: #4CAF50; font-weight: bold;")
        self.chk_save_full.setChecked(True)
        control_layout.addWidget(self.chk_save_full)

        btn_layout = QHBoxLayout()
        self.btn_save_map = QPushButton("💾 현재 표시된 데이터 저장 (이미지/CSV)")
        self.btn_save_map.setStyleSheet(
            "background-color: #2196F3; color: white; font-weight: bold;")
        self.btn_save_map.clicked.connect(self.save_data)

        self.btn_start_mapping = QPushButton("▶ Z 보정 스캔 시작")
        self.btn_start_mapping.setStyleSheet(
            "background-color: #FF9800; color: white; font-weight: bold; height: 40px;")
        self.btn_start_mapping.clicked.connect(self.toggle_mapping)

        btn_layout.addWidget(self.btn_save_map)
        btn_layout.addWidget(self.btn_start_mapping)
        control_layout.addLayout(btn_layout)

        right_main_layout = QVBoxLayout()
        right_main_layout.addWidget(right_panel, stretch=1)
        right_main_layout.addWidget(control_widget)
        right_main_container = QWidget()
        right_main_container.setLayout(right_main_layout)

        layout.addWidget(left_scroll)
        layout.addWidget(right_main_container, stretch=1)

        # 초점 밴드 음영을 설정 변경에 맞춰 갱신
        self.zf_band_center.valueChanged.connect(self._update_band_region)
        self.zf_band_width.valueChanged.connect(self._update_band_region)
        self.combo_metric.currentIndexChanged.connect(self._update_band_region)
        self._update_band_region()

        self.auto_place_points()

    # ------------------------- 기준점 / 초점 -------------------------
    def auto_place_points(self):
        """스캔 범위 안에 5×5 격자로 25개 기준점을 자동 배치한다.
        (좌하 → 우상, 행 우선 배치. 중앙점은 P13)

        자동 초점 측정 시에는 좌표를 변경하지 않고 열별(Y 우선) ㄹ자
        경로로 재정렬하여 기준점 사이의 장거리 복귀 이동을 줄인다.
        """
        x0, x1 = self.x_start.value(), self.x_end.value()
        y0, y1 = self.y_start.value(), self.y_end.value()
        inset = self.spin_inset.value()
        dx = (x1 - x0) * inset
        dy = (y1 - y0) * inset
        xa, xb = x0 + dx, x1 - dx
        ya, yb = y0 + dy, y1 - dy

        n = self.GRID_N
        x_grid = np.linspace(xa, xb, n)
        y_grid = np.linspace(ya, yb, n)

        i = 0
        for gy in y_grid:
            for gx in x_grid:
                if i >= self.N_POINTS:
                    break
                self.pt_x[i].setValue(float(gx))
                self.pt_y[i].setValue(float(gy))
                self.pt_use[i].setChecked(True)
                i += 1
        self.point_spectra = {}
        self._redraw_ref_spectra()
        self.lbl_scan_status.setText(
            f"기준점 {self.N_POINTS}개를 {n}×{n} 격자로 자동 배치했습니다 "
            f"(X {xa:.2f}~{xb:.2f}, Y {ya:.2f}~{yb:.2f} μm, "
            "측정은 Y 우선 ㄹ자 순서).")

    def capture_current_z(self, idx):
        stage = self.main_window.stage
        if not stage.is_connected:
            QMessageBox.warning(self, "Stage", "스테이지가 연결되어 있지 않습니다.")
            return
        _x, _y, z = stage.read_position()
        self.pt_z[idx].setValue(float(z))
        self.lbl_scan_status.setText(f"P{idx + 1}에 현재 Z = {z:.3f} μm 를 기록했습니다.")

    def _metric_mode(self):
        txt = self.combo_metric.currentText()
        if "밴드" in txt:
            return 'band'
        if "최대" in txt:
            return 'max'
        return 'sum'

    def _active_points(self):
        pts = []
        for i in range(self.N_POINTS):
            if self.pt_use[i].isChecked():
                pts.append((i, self.pt_x[i].value(), self.pt_y[i].value()))

        # 같은 X 좌표끼리 열로 묶고, 열마다 Y 방향을 반전한다.
        # 5×5 자동 배치에서는 P1 → P6 → P11 → P16 → P21 →
        # P22 → P17 ... 순서가 되어 X보다 Y를 먼저 움직인다.
        columns_by_x = {}
        for point in pts:
            columns_by_x.setdefault(point[1], []).append(point)
        snake_points = []
        for column_index, x_value in enumerate(sorted(columns_by_x)):
            column = columns_by_x[x_value]
            column.sort(
                key=lambda p: p[2], reverse=(column_index % 2 == 1))
            snake_points.extend(column)
        return snake_points

    # ------------------------- 기준점 스펙트럼 확인 -------------------------
    def measure_point_spectrum(self, idx):
        """해당 기준점의 (X, Y, Z)로 이동해 라만 스펙트럼을 1회 취득하고 표시한다."""
        for name in ('focus_worker', 'map_worker', 'point_spec_worker'):
            w = getattr(self, name, None)
            if w is not None and w.isRunning():
                QMessageBox.warning(self, "실행 중", "다른 측정이 진행 중입니다. 완료 후 다시 시도해 주세요.")
                return
        try:
            exposure_val = float(self.main_window.control_panel.exposure_input.text())
        except Exception:
            exposure_val = 0.01

        z_val = float(np.clip(self.pt_z[idx].value(),
                              self.spin_z_min.value(), self.spin_z_max.value()))
        self.lbl_scan_status.setText(f"P{idx + 1} 스펙트럼 측정 중...")
        self.point_spec_worker = ZPointSpectrumWorker(
            self.main_window, idx,
            self.pt_x[idx].value(), self.pt_y[idx].value(), z_val,
            exposure_time=exposure_val, n_avg=self.spin_map_avg.value(),
            settle=self.spin_settle.value())
        self.point_spec_worker.spectrum_signal.connect(self.on_point_spectrum)
        self.point_spec_worker.finished_signal.connect(
            lambda: self.lbl_scan_status.setText("기준점 스펙트럼 측정 완료"))
        self.point_spec_worker.start()

    def measure_all_point_spectra(self):
        """사용 중인 모든 기준점을 순회하며 현재 Z에서 스펙트럼을 측정한다."""
        for name in ('focus_worker', 'map_worker', 'point_spec_worker'):
            w = getattr(self, name, None)
            if w is not None and w.isRunning():
                QMessageBox.warning(self, "실행 중", "다른 측정이 진행 중입니다. 완료 후 다시 시도해 주세요.")
                return

        batch = [(i, self.pt_x[i].value(), self.pt_y[i].value(),
                  float(np.clip(self.pt_z[i].value(),
                                self.spin_z_min.value(), self.spin_z_max.value())))
                 for i in range(self.N_POINTS) if self.pt_use[i].isChecked()]
        if not batch:
            QMessageBox.warning(self, "기준점 없음", "사용으로 체크된 기준점이 없습니다.")
            return

        try:
            exposure_val = float(self.main_window.control_panel.exposure_input.text())
        except Exception:
            exposure_val = 0.01

        self.point_spec_worker = ZPointSpectrumWorker(
            self.main_window, 0, 0, 0, 0, exposure_time=exposure_val,
            n_avg=self.spin_map_avg.value(), settle=self.spin_settle.value(),
            batch=batch)
        self.point_spec_worker.spectrum_signal.connect(self.on_point_spectrum)
        self.point_spec_worker.status_signal.connect(self.lbl_scan_status.setText)
        self.point_spec_worker.finished_signal.connect(self._on_all_spectra_done)
        self.point_spec_worker.start()

    def _on_all_spectra_done(self):
        self.chk_overlay_ref.setChecked(True)
        self.lbl_scan_status.setText("기준점 스펙트럼 전체 측정 완료")

    def on_point_spectrum(self, idx, spectrum, z_val):
        """기준점에서 얻은 스펙트럼을 저장하고 스펙트럼 창에 표시한다."""
        spec = np.asarray(spectrum, dtype=float)
        self.point_spectra[idx] = (spec, float(z_val))

        if 0 <= idx < self.N_POINTS:
            peak = np.nan
            if not np.all(np.isnan(spec)):
                peak = float(np.nanmax(spec))
            self.pt_status[idx].setToolTip(
                f"P{idx + 1}  Z={z_val:.3f} μm, 최대 강도 {peak:,.0f}")

        self.combo_ref_spec.blockSignals(True)
        want = f"P{idx + 1}"
        if self.combo_ref_spec.findText(want) < 0:
            self.combo_ref_spec.addItem(want)
        self.combo_ref_spec.setCurrentText(want)
        self.combo_ref_spec.blockSignals(False)
        self._redraw_ref_spectra()

    def _redraw_ref_spectra(self, *_):
        """선택/겹쳐보기 설정에 따라 기준점 스펙트럼을 그린다."""
        if not hasattr(self, 'ref_spec_curves'):
            return
        x_axis = self.main_window.spectrum_view.x_axis
        overlay = self.chk_overlay_ref.isChecked()
        sel = self.combo_ref_spec.currentText()

        shown = []
        for i, curve in enumerate(self.ref_spec_curves):
            data = self.point_spectra.get(i)
            visible = data is not None and (overlay or sel == f"P{i + 1}")
            if visible:
                spec, z_val = data
                n = min(len(x_axis), len(spec))
                curve.setData(x=np.asarray(x_axis)[:n], y=spec[:n])
                curve.show()
                shown.append(f"P{i + 1}(Z={z_val:.2f})")
            else:
                curve.setData([], [])
                curve.hide()

        if shown:
            self.spec_curve.setData([], [])
            self.plot_spec.setTitle("기준점 스펙트럼 — " + ", ".join(shown))

    def clear_ref_spectra(self):
        self.point_spectra = {}
        self.combo_ref_spec.blockSignals(True)
        self.combo_ref_spec.clear()
        self.combo_ref_spec.blockSignals(False)
        self._redraw_ref_spectra()
        self.plot_spec.setTitle("Point Spectrum")

    def _update_band_region(self):
        """초점 지표 밴드를 스펙트럼 창에 음영으로 표시."""
        if not hasattr(self, 'band_region'):
            return
        if self._metric_mode() == 'band':
            c = self.zf_band_center.value()
            w = self.zf_band_width.value()
            self.band_region.setRegion([c - w / 2.0, c + w / 2.0])
            self.band_region.show()
        else:
            self.band_region.hide()

    def toggle_autofocus(self):
        if hasattr(self, 'focus_worker') and self.focus_worker is not None \
                and self.focus_worker.isRunning():
            self.focus_worker.stop()
            return

        if hasattr(self, 'map_worker') and self.map_worker is not None and self.map_worker.isRunning():
            QMessageBox.warning(self, "실행 중", "맵핑 스캔이 진행 중입니다.")
            return

        pts = self._active_points()
        if len(pts) < 3:
            QMessageBox.warning(self, "기준점 부족", "최소 3개 이상의 기준점을 사용으로 체크해 주세요.")
            return

        if hasattr(self.main_window, 'live_view'):
            self.main_window.live_view.timer.stop()
        if self.main_window.control_panel.chk_auto_update.isChecked():
            # 타이머만 멈추면 이미 시작된 비동기 위치 조회 스레드가 맵핑과 겹쳐
            # 같은 직렬 포트를 계속 두드린다. 하이브리드 창은 그 스레드까지
            # 정리한다.
            if hasattr(self.main_window, 'pause_stage_position_polling'):
                self.main_window.pause_stage_position_polling()
            else:
                self.main_window.control_panel.update_timer.stop()

        try:
            exposure_val = float(self.main_window.control_panel.exposure_input.text())
        except Exception:
            exposure_val = 0.01

        for item in self.focus_items:
            item.setData([], [])
        self.focus_curves = {}
        self.point_quality = {}
        for i in range(self.N_POINTS):
            self.pt_status[i].setStyleSheet(
                f"color: {self.POINT_COLORS[i]}; font-weight: bold;")
            self.pt_status[i].setToolTip("")
        self.clear_ref_spectra()

        self.focus_worker = ZFocusWorker(
            self.main_window, pts,
            z_center=self.zf_center.value(),
            z_range=self.zf_range.value(),
            z_step=self.zf_step.value(),
            metric_mode=self._metric_mode(),
            band_center=self.zf_band_center.value(),
            band_width=self.zf_band_width.value(),
            exposure_time=exposure_val,
            n_avg=self.zf_avg.value(),
            settle=self.spin_settle.value(),
            use_fine=self.chk_fine.isChecked(),
            track_previous=self.chk_track.isChecked(),
            z_min=self.spin_z_min.value(),
            z_max=self.spin_z_max.value()
        )
        self.focus_worker.status_signal.connect(self.lbl_scan_status.setText)
        self.focus_worker.curve_signal.connect(self.on_focus_curve)
        self.focus_worker.point_signal.connect(self.on_focus_point)
        self.focus_worker.spectrum_signal.connect(self.on_point_spectrum)
        self.focus_worker.finished_signal.connect(self.on_focus_finished)
        self.focus_worker.start()

        self.btn_autofocus.setText("⏹ Z 자동 측정 중단")
        self.btn_autofocus.setStyleSheet(
            "background-color: #f44336; color: white; font-weight: bold; height: 32px;")
        self.btn_start_mapping.setEnabled(False)

    def on_focus_curve(self, idx, z_vals, metrics):
        self.focus_curves[idx] = (np.asarray(z_vals), np.asarray(metrics))
        if 0 <= idx < len(self.focus_items):
            m = np.asarray(metrics, dtype=float)
            valid = ~np.isnan(m)
            if np.any(valid):
                self.focus_items[idx].setData(np.asarray(z_vals)[valid], m[valid])

    def on_focus_point(self, idx, best_z, contrast=1.0, peak=0.0, edge=False):
        if not (0 <= idx < self.N_POINTS):
            return
        if np.isfinite(best_z):
            self.pt_z[idx].setValue(float(best_z))
        self.point_quality[idx] = {'contrast': float(contrast), 'peak': float(peak),
                                   'edge': bool(edge), 'z': float(best_z), 'score': None}
        if edge:
            self.pt_status[idx].setStyleSheet("color: #ffb300; font-weight: bold;")
            self.pt_status[idx].setToolTip(
                f"P{idx + 1} ⚠ 초점이 탐색창 끝에 있습니다. '± 범위'를 넓히세요.\nZ = {best_z:.3f} μm")

    def evaluate_focus_quality(self):
        """모든 기준점을 서로 비교해 초점 실패 지점을 판정한다.

        기준점들은 동일한 시료·노출·탐색조건에서 측정되므로, 절대 임계값 대신
        '다른 점들 대비 얼마나 나쁜가'를 보는 것이 훨씬 안정적이다.
            score = (peak / median(peak)) × (contrast / median(contrast))
        정상 점은 score ≈ 1, 초점을 못 잡은 점은 0에 가깝다.
        """
        q = self.point_quality
        if len(q) < 3:
            return [], ""

        peaks = np.array([q[i]['peak'] for i in q], dtype=float)
        cons = np.array([q[i]['contrast'] for i in q], dtype=float)
        med_p = float(np.median(peaks))
        med_c = float(np.median(cons))
        if med_p <= 0 or med_c <= 0:
            return [], "⚠ 초점 지표가 0입니다. 밴드 위치나 노출을 확인하세요."

        thr = self.spin_contrast_thr.value()
        failed = []
        for i in list(q.keys()):
            score = (q[i]['peak'] / med_p) * (q[i]['contrast'] / med_c)
            q[i]['score'] = float(score)
            if score < thr:
                failed.append(i)

        # 불량 점이 너무 많으면 '이상치'가 아니라 설정 자체가 잘못된 것이므로
        # 임의로 골라 버리지 않고 사용자에게 알린다.
        note = ""
        max_drop = max(1, len(q) // 3)
        if len(failed) > max_drop or (len(q) - len(failed)) < 4:
            note = (f"⚠ 초점 품질이 낮은 기준점이 {len(failed)}개로 너무 많습니다. "
                    f"자동 제외를 건너뜁니다 — 탐색 중심 Z와 '± 범위', 밴드 위치를 확인하세요.")
            failed = []
        elif med_c < 0.4:
            note = "⚠ 전체적으로 초점 봉우리가 뚜렷하지 않습니다. '± 범위'를 넓혀 다시 측정해 보세요."

        for i in list(q.keys()):
            score = q[i]['score']
            if i in failed:
                color = '#ff5252'
                mark = "❌ 초점 실패"
                if self.chk_reject_outlier.isChecked():
                    self.pt_use[i].setChecked(False)
                    mark += " → 보정면에서 제외"
            elif q[i]['edge']:
                color, mark = '#ffb300', "⚠ 초점이 탐색창 끝 (± 범위를 넓히세요)"
            else:
                color, mark = self.POINT_COLORS[i], "✅ 정상"
            self.pt_status[i].setStyleSheet(f"color: {color}; font-weight: bold;")
            self.pt_status[i].setToolTip(
                f"P{i + 1}  {mark}\n품질점수 {score:.3f} (임계값 {thr:.2f})\n"
                f"초점 대비도 {q[i]['contrast']:.3f} | 지표 최대 {q[i]['peak']:,.0f}\n"
                f"Z = {q[i]['z']:.3f} μm")
        return failed, note

    def on_focus_finished(self, completed):
        if getattr(self.main_window, '_closing', False):
            return
        if defer_until_worker_finished(self, getattr(self, 'focus_worker', None),
                                       lambda: self.on_focus_finished(completed), '_focus_stop_timer'):
            return
        self.btn_autofocus.setText("🎯 25점 Z 자동 측정 시작")
        self.btn_autofocus.setStyleSheet(
            "background-color: #9C27B0; color: white; font-weight: bold; height: 32px;")
        self.btn_start_mapping.setEnabled(True)

        if getattr(self.main_window, 'is_measuring', False):
            self.main_window.live_view.timer.start(50)
        if self.main_window.control_panel.chk_auto_update.isChecked():
            self.main_window.control_panel.update_timer.start(100)

        if completed:
            failed, note = self.evaluate_focus_quality()
            self.fit_surface()
            if failed:
                self.lbl_scan_status.setText(
                    "초점 실패 " + ", ".join(f"P{i + 1}" for i in failed) + " 제외 후 보정면 계산 완료")
            if note:
                self.lbl_scan_status.setText(note)
        else:
            self.lbl_scan_status.setText("Z 자동 측정 중단됨")

    # ------------------------- 보정면 -------------------------
    def _selected_model(self):
        txt = self.combo_surf_model.currentText()
        if "Quadratic" in txt:
            return ZC_MODEL_QUAD
        if "Bowing" in txt:
            return ZC_MODEL_BOWING
        return ZC_MODEL_PLANE

    def fit_surface(self):
        ids, xs, ys, zs = [], [], [], []
        for i in range(self.N_POINTS):
            if self.pt_use[i].isChecked():
                ids.append(i)
                xs.append(self.pt_x[i].value())
                ys.append(self.pt_y[i].value())
                zs.append(self.pt_z[i].value())

        model = self._selected_model()
        try:
            surf = ZSurfaceModel(model).fit(xs, ys, zs)
        except Exception as e:
            self.surface = ZSurfaceModel(model)
            self.lbl_surface.setText(f"❌ 보정면 계산 실패: {e}")
            self.lbl_surface.setStyleSheet(
                "background-color: #2b2b2b; color: #ff5252; padding: 6px; border-radius: 4px;")
            return

        self.surface = surf
        self.fit_point_ids = ids

        detail = surf.describe()
        resid = "  ".join(f"P{ids[k] + 1}:{r:+.3f}"
                          for k, r in enumerate(surf.residuals))
        msg = f"{detail}\n잔차(μm)  {resid}"

        excluded = [i for i in range(self.N_POINTS) if not self.pt_use[i].isChecked()]
        if excluded:
            msg += "\n제외된 기준점: " + ", ".join(f"P{d + 1}" for d in excluded)

        # 잔차만으로는 이상치를 특정할 수 없다(자유도 부족). 사용자가 판단하도록 안내만 한다.
        color = '#4CAF50'
        dof = surf.n_points - ZC_MODEL_NPARAM[surf.model]
        if surf.rms > 0.5 and dof > 0:
            k_worst = int(np.argmax(np.abs(surf.residuals)))
            msg += (f"\n⚠ 잔차가 큽니다. 최대 편차 P{ids[k_worst] + 1} "
                    f"({surf.residuals[k_worst]:+.3f} μm) — 초점 곡선을 확인하고 "
                    f"필요하면 해당 점의 '사용'을 해제하세요.")
            color = '#ffb300'
        self.lbl_surface.setText(msg)
        self.lbl_surface.setStyleSheet(
            f"background-color: #2b2b2b; color: {color}; padding: 6px; border-radius: 4px;")

        self._preview_surface()
        self.lbl_scan_status.setText(
            f"보정면 계산 완료 (기준점 {surf.n_points}개, 자유도 {max(0, dof)}, "
            f"RMS {surf.rms:.4f} μm)")

    def _preview_surface(self):
        if not self.surface.is_ready():
            return
        x_vals = np.arange(self.x_start.value(),
                           self.x_end.value() + self.x_step.value() / 2.0, self.x_step.value())
        y_vals = np.arange(self.y_start.value(),
                           self.y_end.value() + self.y_step.value() / 2.0, self.y_step.value())
        if len(x_vals) == 0 or len(y_vals) == 0:
            return
        gx, gy = np.meshgrid(x_vals, y_vals)
        z_grid = self.surface.evaluate(gx.ravel(), gy.ravel()).reshape(gx.shape)
        z_grid = z_grid + self.spin_z_offset.value()

        self.map_layers["보정면 미리보기 (μm)"] = z_grid
        keys = [k for k in self.map_layers.keys() if k != "RAW_SPECTRA"]
        self.combo_display_target.blockSignals(True)
        self.combo_display_target.clear()
        self.combo_display_target.addItems(keys)
        self.combo_display_target.setCurrentText("보정면 미리보기 (μm)")
        self.combo_display_target.blockSignals(False)
        self.refresh_mapping_display()

    def save_surface_info(self):
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Z Correction Info", "",
                                                   "CSV Files (*.csv)")
        if not file_path:
            return
        fit_ids = getattr(self, 'fit_point_ids', None)
        rows = []
        for i in range(self.N_POINTS):
            resid = ""
            if fit_ids is not None and i in fit_ids and self.surface.residuals is not None:
                resid = round(float(self.surface.residuals[fit_ids.index(i)]), 5)
            z_fit = (round(self.surface.evaluate_scalar(self.pt_x[i].value(),
                                                        self.pt_y[i].value()), 5)
                     if self.surface.is_ready() else "")
            rows.append({
                "Point": f"P{i + 1}",
                "Used": self.pt_use[i].isChecked(),
                "X(um)": self.pt_x[i].value(),
                "Y(um)": self.pt_y[i].value(),
                "Z_focus(um)": self.pt_z[i].value(),
                "Z_fitted(um)": z_fit,
                "Residual(um)": resid,
                "InFit": (fit_ids is not None and i in fit_ids),
                "FocusContrast": (round(self.point_quality[i]['contrast'], 4)
                                  if i in self.point_quality else ""),
                "FocusPeak": (round(self.point_quality[i]['peak'], 2)
                              if i in self.point_quality else ""),
                "QualityScore": (round(self.point_quality[i]['score'], 4)
                                 if i in self.point_quality
                                 and self.point_quality[i]['score'] is not None else ""),
                "EdgePinned": (self.point_quality[i]['edge']
                               if i in self.point_quality else ""),
                "Spectrum_peak": (round(float(np.nanmax(self.point_spectra[i][0])), 2)
                                  if i in self.point_spectra
                                  and not np.all(np.isnan(self.point_spectra[i][0])) else ""),
            })
        df = pd.DataFrame(rows)
        with open(file_path, 'w', newline='', encoding='utf-8-sig') as f:
            f.write(f"# {self.surface.describe()}\n".replace("\n", " | ") + "\n")
            df.to_csv(f, index=False)
        self.lbl_scan_status.setText(f"보정면 정보 저장 완료: {os.path.basename(file_path)}")

    def export_surface_plane(self):
        """보정면 계수만 .json으로 저장한다 (다른 스캔 탭에서 불러쓰는 용도)."""
        if not self.surface.is_ready():
            QMessageBox.warning(self, "보정면 없음",
                                "먼저 '보정면 계산 / 미리보기'로 보정면을 만들어 주세요.")
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Z Surface Plane", "z_surface.json", "JSON Files (*.json)")
        if not file_path:
            return
        if not os.path.splitext(file_path)[1]:
            file_path += '.json'
        used = [i for i in range(self.N_POINTS) if self.pt_use[i].isChecked()]
        meta = {
            'scan_x': [self.x_start.value(), self.x_end.value()],
            'scan_y': [self.y_start.value(), self.y_end.value()],
            'ref_x': [self.pt_x[i].value() for i in used],
            'ref_y': [self.pt_y[i].value() for i in used],
            'ref_z': [self.pt_z[i].value() for i in used],
            'saved_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        try:
            zc_save_surface_plane(file_path, self.surface, meta)
        except Exception as exc:
            QMessageBox.critical(self, "저장 실패", f"보정면 저장에 실패했습니다:\n{exc}")
            return
        self.lbl_scan_status.setText(
            f"보정면 계수 저장 완료: {os.path.basename(file_path)}")

    # ------------------------- 채널 / 수식 -------------------------
    def add_virtual_channel(self):
        name = self.ch_name.text().strip()
        txt = self.ch_mode.currentText()
        if "적분" in txt:
            mode = "integrate"
        elif "최대값" in txt:
            mode = "max"
        elif "위치" in txt:
            mode = "position"
        elif "중심" in txt:
            mode = "com"
        else:
            mode = "integrate"
        try:
            center = float(self.ch_center.text())
            width = float(self.ch_width.text())
        except ValueError:
            QMessageBox.warning(self, "입력 오류", "채널 중심/폭은 숫자여야 합니다.")
            return
        self.virtual_channels.append(VirtualChannel(name, mode, center, width))
        self.list_channels.addItem(f"[채널: {name}] {txt} | C: {center}, W: {width}")
        if name.startswith("Ch") and name[2:].isdigit():
            self.ch_name.setText(f"Ch{int(name[2:]) + 1}")

    def add_formula(self):
        name = self.form_name.text().strip()
        expr = self.form_expr.text().strip()
        self.formulas.append(CustomFormula(name, expr))
        self.list_channels.addItem(f"[수식: {name}] = {expr}")

    def delete_selected_item(self):
        current_item = self.list_channels.currentItem()
        if not current_item:
            return
        text = current_item.text()
        if text.startswith("[채널:"):
            ch_name = text.split("]")[0].replace("[채널: ", "").strip()
            self.virtual_channels = [ch for ch in self.virtual_channels if ch.name != ch_name]
        elif text.startswith("[수식:"):
            f_name = text.split("]")[0].replace("[수식: ", "").strip()
            self.formulas = [f for f in self.formulas if f.name != f_name]
        self.list_channels.takeItem(self.list_channels.row(current_item))

    # ------------------------- 맵핑 -------------------------
    def toggle_mapping(self):
        if hasattr(self, 'map_worker') and self.map_worker is not None and self.map_worker.isRunning():
            self.stop_mapping()
            return

        if hasattr(self, 'focus_worker') and self.focus_worker is not None \
                and self.focus_worker.isRunning():
            QMessageBox.warning(self, "실행 중", "Z 자동 측정이 진행 중입니다.")
            return

        use_corr = self.chk_use_correction.isChecked()
        if use_corr and not self.surface.is_ready():
            reply = QMessageBox.question(
                self, "보정면 미계산",
                "보정면이 아직 계산되지 않았습니다.\n지금 기준점 값으로 계산할까요?\n"
                "(아니오를 누르면 Z 보정 없이 오프셋 Z로 스캔합니다.)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if reply == QMessageBox.StandardButton.Yes:
                self.fit_surface()
                if not self.surface.is_ready():
                    return
            else:
                use_corr = False

        if hasattr(self.main_window, 'live_view'):
            self.main_window.live_view.timer.stop()
        if self.main_window.control_panel.chk_auto_update.isChecked():
            # 타이머만 멈추면 이미 시작된 비동기 위치 조회 스레드가 맵핑과 겹쳐
            # 같은 직렬 포트를 계속 두드린다. 하이브리드 창은 그 스레드까지
            # 정리한다.
            if hasattr(self.main_window, 'pause_stage_position_polling'):
                self.main_window.pause_stage_position_polling()
            else:
                self.main_window.control_panel.update_timer.stop()

        params = {
            'x_start': self.x_start.value(), 'x_end': self.x_end.value(),
            'x_step': self.x_step.value(),
            'y_start': self.y_start.value(), 'y_end': self.y_end.value(),
            'y_step': self.y_step.value(),
            'use_correction': use_corr,
            'z_offset': self.spin_z_offset.value(),
            'z_min': self.spin_z_min.value(), 'z_max': self.spin_z_max.value(),
            'settle': self.spin_settle.value(),
            'n_avg': self.spin_map_avg.value(),
            'use_hw_trigger': self.main_window.control_panel.chk_hw_trigger.isChecked(),
            'stage_speed': self.main_window.control_panel.spin_speed.value(),
            'save_full': self.chk_save_full.isChecked(),
            'use_gaussian': self.main_window.spectrum_view.chk_filter.isChecked(),
            'use_ml': self.main_window.spectrum_view.chk_ml.isChecked(),
            'use_als': self.main_window.spectrum_view.chk_als.isChecked(),
            'virtual_channels': list(self.virtual_channels),
            'formulas': list(self.formulas),
        }

        pts_x = max(1, int(abs(params['x_end'] - params['x_start']) /
                           max(0.01, params['x_step'])) + 1)
        pts_y = max(1, int(abs(params['y_end'] - params['y_start']) /
                           max(0.01, params['y_step'])) + 1)
        shape = (pts_y, pts_x)
        self.sim_total_points = pts_x * pts_y

        self.map_layers = {"전체 강도": np.full(shape, np.nan),
                           "적용 Z (μm)": np.full(shape, np.nan)}
        for pair in self.main_window.control_panel.active_pairs:
            self.map_layers[f"온도 (Pair {pair.pair_id})"] = np.full(shape, np.nan)
        for ch in self.virtual_channels:
            self.map_layers[f"채널: {ch.name}"] = np.full(shape, np.nan)
        for form in self.formulas:
            self.map_layers[f"수식: {form.name}"] = np.full(shape, np.nan)

        self.combo_display_target.blockSignals(True)
        self.combo_display_target.clear()
        self.combo_display_target.addItems(
            [k for k in self.map_layers.keys() if k != "RAW_SPECTRA"])
        self.combo_display_target.blockSignals(False)

        self.progress_bar.setRange(0, self.sim_total_points)
        self.progress_bar.setValue(0)

        try:
            exposure_val = float(self.main_window.control_panel.exposure_input.text())
        except Exception:
            exposure_val = 0.01

        self.map_worker = ZCorrectedMappingWorker(self.main_window, params, self.map_layers,
                                                  self.surface if use_corr else None,
                                                  exposure_time=exposure_val)
        self.map_worker.progress_signal.connect(self.update_mapping_progress)
        self.map_worker.row_finished_signal.connect(self.refresh_mapping_display)
        self.map_worker.status_signal.connect(self.lbl_scan_status.setText)
        self.map_worker.finished_signal.connect(self.stop_mapping)
        self.map_worker.start()

        self.btn_start_mapping.setText("⏹ 스캔 중단")
        self.btn_start_mapping.setStyleSheet(
            "background-color: #f44336; color: white; font-weight: bold; height: 40px;")
        self.btn_autofocus.setEnabled(False)

    def update_mapping_progress(self, current_pt):
        self.progress_bar.setValue(current_pt)
        self.lbl_scan_status.setText(f"Z 보정 스캔 중... {current_pt} / {self.sim_total_points}")

    def stop_mapping(self):
        if getattr(self.main_window, '_closing', False):
            return
        mapping_failed = False
        mapping_error = ""
        if hasattr(self, 'map_worker') and self.map_worker is not None:
            mapping_failed = bool(getattr(self.map_worker, 'failed', False))
            mapping_error = str(getattr(self.map_worker, 'error_message', ''))
            self.map_worker.stop()
            if defer_until_worker_finished(self, self.map_worker,
                                           self.stop_mapping, '_zcorr_stop_timer'):
                self.btn_start_mapping.setText("?? ?? ??")
                return

        self.btn_start_mapping.setText("▶ Z 보정 스캔 시작")
        self.btn_start_mapping.setStyleSheet(
            "background-color: #FF9800; color: white; font-weight: bold; height: 40px;")
        self.btn_autofocus.setEnabled(True)
        if mapping_failed:
            self.lbl_scan_status.setText(
                f"❌ 스캔 오류 — 현재 위치 유지: {mapping_error}")
        else:
            self.lbl_scan_status.setText("스캔 완료 / 대기 중")
        self.refresh_mapping_display()

        if getattr(self.main_window, 'is_measuring', False):
            self.main_window.live_view.timer.start(50)
        if self.main_window.control_panel.chk_auto_update.isChecked():
            self.main_window.control_panel.update_timer.start(100)

    def refresh_mapping_display(self, dummy_arg=None):
        target_key = self.combo_display_target.currentText()
        if not target_key or target_key not in self.map_layers:
            return
        selected_data = self.map_layers[target_key]
        valid_data = selected_data[~np.isnan(selected_data)]
        if len(valid_data) > 0:
            v_min, v_max = valid_data.min(), valid_data.max()
            if v_min == v_max:
                v_max += 0.1
            self.img_item.setImage(selected_data, autoLevels=False, levels=(v_min, v_max))
        else:
            self.img_item.setImage(selected_data, autoLevels=False, levels=(0, 1))

    def on_map_clicked(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = self.img_item.mapFromScene(event.scenePos())
        x_idx, y_idx = int(pos.x()), int(pos.y())

        if "RAW_SPECTRA" in self.map_layers:
            raw_data = self.map_layers["RAW_SPECTRA"]
            if 0 <= y_idx < raw_data.shape[0] and 0 <= x_idx < raw_data.shape[1]:
                spec = raw_data[y_idx, x_idx, :]
                if not np.all(np.isnan(spec)):
                    x_axis = self.main_window.spectrum_view.x_axis
                    # 맵 클릭 스펙트럼을 보기 위해 기준점 곡선은 잠시 숨긴다
                    self.chk_overlay_ref.blockSignals(True)
                    self.chk_overlay_ref.setChecked(False)
                    self.chk_overlay_ref.blockSignals(False)
                    self.combo_ref_spec.blockSignals(True)
                    self.combo_ref_spec.setCurrentIndex(-1)
                    self.combo_ref_spec.blockSignals(False)
                    for c in self.ref_spec_curves:
                        c.setData([], [])
                        c.hide()
                    self.spec_curve.setData(x=x_axis, y=spec)
                    z_txt = ""
                    if "적용 Z (μm)" in self.map_layers:
                        zv = self.map_layers["적용 Z (μm)"][y_idx, x_idx]
                        if np.isfinite(zv):
                            z_txt = f", Z: {zv:.3f} μm"
                    self.plot_spec.setTitle(f"Point Spectrum (X: {x_idx}, Y: {y_idx}{z_txt})")
        else:
            self.plot_spec.setTitle("※ RAW 저장 체크 해제됨 (스펙트럼 정보 없음)")
            self.spec_curve.setData([], [])

    def save_data(self):
        target_key = self.combo_display_target.currentText()
        if not target_key or target_key not in self.map_layers:
            return
        current_data = self.map_layers[target_key]
        file_path, _ = QFileDialog.getSaveFileName(self, f"Save [{target_key}] Result", "",
                                                   "CSV Files (*.csv);;PNG Image (*.png)")
        if not file_path:
            return
        if file_path.endswith('.csv'):
            x_vals = np.arange(self.x_start.value(),
                               self.x_end.value() + self.x_step.value() / 2.0, self.x_step.value())
            y_vals = np.arange(self.y_start.value(),
                               self.y_end.value() + self.y_step.value() / 2.0, self.y_step.value())
            min_y = min(len(y_vals), current_data.shape[0])
            min_x = min(len(x_vals), current_data.shape[1])
            df = pd.DataFrame(current_data[:min_y, :min_x],
                              index=np.round(y_vals[:min_y], 3),
                              columns=np.round(x_vals[:min_x], 3))
            df.index.name = "Y \\ X"
            df.to_csv(file_path, encoding='utf-8-sig')
        else:
            pg.exporters.ImageExporter(self.plot_map.scene()).export(file_path)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        app_diagnostics.attach_gui_watchdog(self)
        self.setWindowTitle("Raman Thermography Pro (Real Hardware Mode)")
        self.resize(1400, 850)

        self.cam = CameraController()
        self.stage = PiezoController(port='COM4', simulate=False)
        self.is_measuring = False

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.tabs = QTabWidget()
        self.spectrum_view = SpectrumViewWidget(self)
        self.live_view = LiveViewWidget(self)
        self.mapping_view = MappingViewWidget(self)
        self.library_view = LibrarySearchWidget(self)

        self.control_panel = ControlPanelWidget(self)
        splitter.addWidget(self.control_panel)

        self.temp_log_view = TempLogViewWidget(self)
        self.homoepi_view = HomoepiViewWidget(self)
        self.zcorr_mapping_view = ZCorrectedMappingViewWidget(self)

        self.tabs.addTab(self.live_view, "📷 2D Live View")
        self.tabs.addTab(self.spectrum_view, "📈 1D Spectrum & Temp")
        self.tabs.addTab(self.mapping_view, "🗺️ Mapping & Scan")
        self.tabs.addTab(self.zcorr_mapping_view, "🎯 Z-Corrected Mapping")
        self.tabs.addTab(self.homoepi_view, "💎 Homoepi (Z-Depth)")
        self.tabs.addTab(self.temp_log_view, "⏱️ Real-time Temp Log")
        self.tabs.addTab(self.library_view, "Material Analysis")

        splitter.addWidget(self.tabs)
        splitter.setSizes([450, 950])
        main_layout.addWidget(splitter)

        settings = self.control_panel.calibration_settings
        try:
            self.spectrum_view.apply_calibration_quadratic(
                settings["pixels"], settings["wavelengths_nm"], settings["laser_wavelength_nm"])
        except Exception as exc:
            QMessageBox.warning(self, "Calibration Settings", f"저장된 보정 적용 실패:\n{exc}")

    def toggle_camera(self):
        if not self.cam.is_connected:
            self.cam.initialize_dcam()
            if self.cam.connect_first_available_camera():
                self.control_panel.btn_cam_connect.setText("카메라 연결 해제")
                cooler_state = self.control_panel.chk_cooler.isChecked()
                self.cam.set_cooler(cooler_state)
            else:
                self.control_panel.btn_cam_connect.setText("카메라(가상) 해제")
        else:
            if self.is_measuring: self.toggle_measurement()
            self.cam.disconnect()
            self.control_panel.btn_cam_connect.setText("카메라 연결")

    def toggle_stage(self):
        if not self.stage.is_connected:
            selected_port = self.control_panel.combo_com_port.currentText()
            if self.stage.connect(port_name=selected_port):
                self.control_panel.btn_stage_connect.setText("스테이지 연결 해제")
                self.control_panel.btn_find_index.setEnabled(True)
                self.control_panel.apply_speed()

                if not self.stage.check_is_indexed():
                    reply = QMessageBox.question(
                        self, 'Hardware Index Not Found',
                        '장비의 기계적 절대 영점(Index)이 설정되어 있지 않습니다.\n정확한 맵핑과 이동을 위해 지금 영점(INdex) 찾기를 수행하시겠습니까?',
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                    )
                    if reply == QMessageBox.StandardButton.Yes:
                        self.run_find_index()
            else:
                QMessageBox.warning(self, "Error", f"{selected_port} 연결 실패\n{self.stage.last_error}")
        else:
            self.stage.disconnect()
            self.control_panel.btn_stage_connect.setText("스테이지 연결")
            self.control_panel.btn_find_index.setEnabled(False)

    def toggle_measurement(self):
        worker = getattr(getattr(self, 'homoepi_view', None), 'worker', None)
        if worker is not None and worker.isRunning():
            return
        if not self.is_measuring:
            self.live_view.start_live()
            self.control_panel.btn_start_meas.setText("⏹ 모니터링 정지")
            self.control_panel.btn_start_meas.setStyleSheet(
                "background-color: #f44336; color: white; font-weight: bold;")
            self.is_measuring = True
        else:
            self.live_view.stop_live()
            self.control_panel.btn_start_meas.setText("▶ 라이브 뷰/스펙트럼 모니터링 시작")
            self.control_panel.btn_start_meas.setStyleSheet(
                "background-color: #4CAF50; color: white; font-weight: bold;")
            self.is_measuring = False

    def _shutdown_workers(self):
        for view_name, names in (
            ('mapping_view', ('mapping_worker',)),
            ('homoepi_view', ('worker',)),
            ('zcorr_mapping_view', ('map_worker', 'focus_worker', 'point_spec_worker')),
        ):
            view = getattr(self, view_name, None)
            for name in names:
                worker = getattr(view, name, None)
                if worker is not None and worker.isRunning():
                    yield worker
        for name in ('_position_read_worker', '_manual_move_worker'):
            worker = getattr(self, name, None)
            if worker is not None and worker.isRunning():
                yield worker

    def closeEvent(self, event):
        if getattr(self, '_shutdown_complete', False):
            event.accept()
            return
        event.ignore()
        if getattr(self, '_closing', False):
            return
        self._closing = True
        self.setEnabled(False)
        self.setWindowTitle("?? ?? ?? ??")
        self.live_view.timer.stop()
        self.control_panel.update_timer.stop()
        self.control_panel.cooler_timer.stop()
        app_diagnostics.logging.info('Window close requested')
        for worker in self._shutdown_workers():
            worker.requestInterruption()
            if hasattr(worker, 'stop'):
                worker.stop()
        self._shutdown_timer = QTimer(self)
        self._shutdown_started = time.monotonic()
        self._shutdown_timer.timeout.connect(self._advance_shutdown)
        self._shutdown_timer.start(100)

    def _advance_shutdown(self):
        if list(self._shutdown_workers()):
            if time.monotonic() - self._shutdown_started > 15:
                self.setWindowTitle("?? ?? ?? ? ? ?? ?? ?? ?")
                if not getattr(self, '_shutdown_stall_reported', False):
                    self._shutdown_stall_reported = True
                    app_diagnostics.logging.warning('Shutdown workers still running after 15s')
                    app_diagnostics.faulthandler.dump_traceback(file=app_diagnostics._stacks, all_threads=True)
            return
        self._shutdown_timer.stop()
        self._device_shutdown_worker = DeviceShutdownWorker(self)
        self._device_shutdown_worker.finished.connect(self._finish_shutdown)
        self._device_shutdown_worker.start()
        defer_until_worker_finished(self, self._device_shutdown_worker,
                                    lambda: None, '_device_stop_timer')

    def _finish_shutdown(self):
        self._shutdown_complete = True
        app_diagnostics.logging.info('Shutdown completed')
        self.close()

    def run_find_index(self):
        if self.stage.is_connected:
            timer_was_active = False
            if self.control_panel.chk_auto_update.isChecked():
                self.control_panel.update_timer.stop()
                timer_was_active = True

            self.stage.find_index()
            QMessageBox.information(
                self, "진행 중", "하드웨어 영점(Index) 탐색을 시작했습니다.\n모든 축이 기준점으로 이동할 때까지 잠시 기다려주세요."
            )

            if timer_was_active:
                self.control_panel.update_timer.start(100)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
