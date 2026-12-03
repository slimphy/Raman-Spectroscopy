"""장비 관리: 연결, 라이브 취득 스레드, 스테이지 명령 스레드, 파수축 보정, 다크 프레임.

GUI 스레드에서는 장비를 직접 기다리지 않는다.
- 카메라 프레임은 LiveWorker가 받아 신호로 보낸다.
- 스테이지 명령·위치 조회는 StageWorker 한 스레드가 줄 세워 처리한다 (직렬 포트 경쟁 방지).
- 맵핑 중에는 둘 다 멈추고 맵핑 워커가 장비를 독점한다.
"""

from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np
from PyQt6.QtCore import QObject, QThread, pyqtSignal

from .. import hardware
from ..analysis.spectral import frame_to_spectrum, quadratic_axis

_LOG = logging.getLogger(__name__)


class LiveWorker(QThread):
    frame = pyqtSignal(object, object)   # (2D 프레임, 1D 스펙트럼)

    def __init__(self, cam, max_hz=15.0):
        super().__init__()
        self.cam = cam
        self._run = True
        self.period = 1.0 / max_hz

    def stop(self):
        self._run = False

    def run(self):
        last = 0.0
        while self._run:
            f = self.cam.grab_latest(200)
            if f is None:
                time.sleep(0.01)
                continue
            now = time.monotonic()
            if now - last < self.period:
                continue
            last = now
            self.frame.emit(f, frame_to_spectrum(f))


class StageWorker(QThread):
    position = pyqtSignal(float, float, float)
    failed = pyqtSignal(str)
    done = pyqtSignal(str)

    def __init__(self, stage, poll_s=0.5):
        super().__init__()
        self.stage = stage
        self.q = queue.Queue()
        self.poll_s = poll_s
        self.polling = True
        self.paused = False
        self._run = True
        self.busy = threading.Event()

    def submit(self, label, fn):
        self.q.put((label, fn))

    def stop(self):
        self._run = False
        self.q.put(None)

    def idle(self, timeout=10.0):
        """대기열이 비고 실행 중인 명령이 없을 때까지 기다린다."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.q.empty() and not self.busy.is_set():
                return True
            time.sleep(0.02)
        return False

    def run(self):
        last_poll = 0.0
        while self._run:
            try:
                item = self.q.get(timeout=0.05)
            except queue.Empty:
                item = False
            if item is None:
                break
            if item:
                label, fn = item
                self.busy.set()
                try:
                    fn()
                    self.done.emit(label)
                except Exception as exc:
                    _LOG.exception("stage command %s", label)
                    self.failed.emit(f"{label}: {exc}")
                finally:
                    self.busy.clear()
                last_poll = 0.0
            if self.polling and not self.paused and time.monotonic() - last_poll > self.poll_s:
                last_poll = time.monotonic()
                self.busy.set()
                try:
                    if getattr(self.stage, "is_connected", False):
                        x, y, z = self.stage.read_position()
                        self.position.emit(float(x), float(y), float(z))
                except Exception as exc:
                    self.failed.emit(f"위치 읽기: {exc}")
                finally:
                    self.busy.clear()


class DeviceManager(QObject):
    camera_state = pyqtSignal(bool, str)
    stage_state = pyqtSignal(bool, str)
    live_frame = pyqtSignal(object, object)       # 프레임, 스펙트럼 (다크 보정 후)
    live_state = pyqtSignal(bool)
    position = pyqtSignal(float, float, float)
    calibration_changed = pyqtSignal()
    message = pyqtSignal(str)

    def __init__(self, setup):
        super().__init__()
        self.setup = setup
        self.cam = None
        self.stage = None
        self.live = None
        self.stage_worker = None
        self.pos = (0.0, 0.0, 0.0)
        self.exposure = 0.01
        self.calibration = {"mode": "none", "laser": 532.0, "pixels": [2052.0, 1456.0, 2616.0],
                            "wavelengths": [532.0, 547.14, 517.68]}
        self.dark = None
        self.last_spectrum = None
        self.last_frame = None
        self.scanning = False

    # ---------------------------------------------------------------- 셋업
    def set_setup(self, setup):
        if self.cam_connected or self.stage_connected:
            raise RuntimeError("장비 연결을 끊은 뒤에 셋업을 바꿀 수 있습니다.")
        self.setup = setup
        self.cam = None
        self.stage = None

    @property
    def cam_connected(self):
        return self.cam is not None and self.cam.is_connected

    @property
    def stage_connected(self):
        return self.stage is not None and getattr(self.stage, "is_connected", False)

    @property
    def caps(self):
        return self.setup["caps"]

    # ---------------------------------------------------------------- 카메라
    def connect_camera(self):
        if self.cam_connected:
            return True
        self.cam = hardware.make_camera(self.setup)
        ok = self.cam.connect()
        msg = self.cam.name if ok else (self.cam.last_error or "카메라 연결 실패")
        if ok:
            self.cam.set_exposure(self.exposure)
        self.camera_state.emit(ok, msg)
        self.message.emit(("카메라 연결: " if ok else "카메라 연결 실패: ") + msg)
        return ok

    def disconnect_camera(self):
        self.stop_live()
        if self.cam is not None:
            try:
                self.cam.disconnect()
            except Exception:
                _LOG.exception("camera disconnect")
        self.camera_state.emit(False, "연결 안 됨")

    def start_live(self):
        if not self.cam_connected or self.scanning:
            return False
        if self.live is not None:
            return True
        cam = self.cam
        cam.stop_capture()
        cam.set_trigger_mode("INTERNAL")
        cam.set_exposure(self.exposure)
        if not cam.start_capture(4):
            self.message.emit("라이브 시작 실패: " + (cam.last_error or ""))
            return False
        self.live = LiveWorker(cam)
        self.live.frame.connect(self._on_frame)
        self.live.start()
        self.live_state.emit(True)
        return True

    def stop_live(self):
        if self.live is not None:
            self.live.stop()
            self.live.wait(2000)
            self.live = None
            if self.cam is not None:
                self.cam.stop_capture()
        self.live_state.emit(False)

    @property
    def live_running(self):
        return self.live is not None

    def _on_frame(self, frame, spectrum):
        if self.dark is not None and self.dark.shape == spectrum.shape:
            spectrum = spectrum - self.dark
        self.last_frame, self.last_spectrum = frame, spectrum
        self.live_frame.emit(frame, spectrum)

    def set_exposure(self, s):
        self.exposure = float(s)
        if self.cam_connected and not self.scanning:
            self.cam.set_exposure(self.exposure)

    def apply_camera(self, cfg):
        """노출·비닝·센서 모드·ROI를 적용한다. 바뀐 ROI는 캡처를 잠깐 멈췄다 다시 시작한다."""
        if not self.cam_connected:
            return False
        cam = self.cam
        ok = cam.set_exposure(cfg["exposure"])
        self.exposure = cfg["exposure"]
        ok = cam.set_binning(cfg["binning"]) and ok
        ok = cam.set_sensor_mode(cfg["sensor_mode"]) and ok
        ok = cam.set_roi(*cfg["roi"]) and ok
        return ok

    def capture_dark(self, n=20, done=None):
        """셔터를 닫은 상태에서 n장 평균 → 다크 스펙트럼 (라이브·맵핑에서 뺀다)."""
        if not self.live_running:
            raise RuntimeError("라이브를 켠 상태에서 측정하세요.")
        frames = []

        def collect(_f, s):
            frames.append(s + (self.dark if self.dark is not None and self.dark.shape == s.shape else 0))
            if len(frames) >= n:
                self.live.frame.disconnect(collect)
                self.dark = np.mean(frames, axis=0)
                self.message.emit(f"다크 {n}장 평균 저장")
                if done:
                    done()
        self.live.frame.connect(collect)

    # ---------------------------------------------------------------- 파수축
    def waves(self, n_pix):
        c = self.calibration
        if c.get("mode") == "quadratic":
            return quadratic_axis(c["pixels"], c["wavelengths"], c["laser"], n_pix)
        if c.get("mode") == "linear":
            return np.arange(n_pix) * c["slope"] + c["intercept"]
        return np.arange(n_pix, dtype=float)

    @property
    def calibrated(self):
        return self.calibration.get("mode") in ("quadratic", "linear")

    def set_calibration(self, cal):
        self.calibration = dict(cal)
        self.calibration_changed.emit()

    # ---------------------------------------------------------------- 스테이지
    def connect_stage(self, port=None, xy_port=None):
        if self.stage_connected:
            return True
        self.stage = hardware.make_stage(self.setup, port, xy_port)
        try:
            ok = bool(self.stage.connect(port) if port else self.stage.connect())
        except Exception as exc:
            ok = False
            self.stage.last_error = str(exc)
        if ok:
            self.stage.set_speed(min(1000.0, self.setup["limits"]["max_speed_um_s"]))
            self.stage_worker = StageWorker(self.stage, 0.5 if self.caps.get("blocking_moves") else 0.3)
            self.stage_worker.position.connect(self._on_pos)
            self.stage_worker.failed.connect(lambda m: self.message.emit("스테이지: " + m))
            self.stage_worker.start()
        msg = (getattr(self.stage, "port", "") if ok else (getattr(self.stage, "last_error", "") or "연결 실패"))
        self.stage_state.emit(ok, str(msg))
        self.message.emit(("스테이지 연결: " if ok else "스테이지 연결 실패: ") + str(msg))
        return ok

    def disconnect_stage(self):
        if self.stage_worker is not None:
            self.stage_worker.stop()
            self.stage_worker.wait(3000)
            self.stage_worker = None
        if self.stage is not None:
            try:
                self.stage.disconnect()
            except Exception:
                _LOG.exception("stage disconnect")
        self.stage_state.emit(False, "연결 안 됨")

    def _on_pos(self, x, y, z):
        self.pos = (x, y, z)
        self.position.emit(x, y, z)

    def stage_cmd(self, label, fn):
        if not self.stage_connected or self.stage_worker is None:
            self.message.emit("스테이지가 연결되어 있지 않습니다.")
            return False
        if self.scanning:
            self.message.emit("맵핑 중에는 수동 이동을 할 수 없습니다.")
            return False
        self.stage_worker.submit(label, fn)
        return True

    def stop_stage_now(self):
        """정지는 대기열을 거치지 않고 바로 보낸다."""
        if self.stage is not None and self.stage_connected:
            try:
                self.stage.stop_motion()
            except Exception as exc:
                self.message.emit(f"정지 명령 실패: {exc}")
        if self.stage_worker is not None:
            while not self.stage_worker.q.empty():
                try:
                    self.stage_worker.q.get_nowait()
                except queue.Empty:
                    break

    def set_polling(self, on):
        if self.stage_worker is not None:
            self.stage_worker.polling = bool(on)

    # ---------------------------------------------------------------- 맵핑용 독점
    def begin_scan(self):
        """라이브와 위치 조회를 멈추고 장비를 맵핑 워커에 넘긴다."""
        if not self.cam_connected:
            raise RuntimeError("카메라가 연결되어 있지 않습니다.")
        if not self.stage_connected:
            raise RuntimeError("스테이지가 연결되어 있지 않습니다.")
        self.stop_live()
        if self.stage_worker is not None:
            self.stage_worker.paused = True
            if not self.stage_worker.idle(15.0):
                self.stage_worker.paused = False
                raise RuntimeError("진행 중인 스테이지 명령이 끝나지 않았습니다.")
        self.scanning = True

    def end_scan(self):
        self.scanning = False
        if self.stage_worker is not None:
            self.stage_worker.paused = False

    def shutdown(self):
        self.stop_live()
        self.disconnect_stage()
        if self.cam is not None:
            try:
                self.cam.disconnect()
            except Exception:
                pass
