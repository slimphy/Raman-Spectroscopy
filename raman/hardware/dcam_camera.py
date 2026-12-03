"""Hamamatsu DCAM 카메라 (ORCA-Quest2 등).

stability-fix 브랜치의 '모든 DCAM 호출 직렬화 + 측정 중 독점'과
RTsetup 브랜치의 고속 맵핑용 기능(프레임 번호·인덱스 읽기, 새 프레임만 받기,
소프트웨어 트리거, 최소 트리거 간격)을 합쳤다.

규칙
- 모든 DCAM 호출은 self._lock 안에서 한다.
- 맵핑 워커는 claim()으로 카메라를 독점한다. 그동안 다른 스레드(라이브뷰)의
  grab_latest()는 기다리지 않고 None을 돌려준다.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import numpy as np

_LOG = logging.getLogger(__name__)

try:
    from .vendor.dcam import Dcam, Dcamapi  # noqa: F401
    from .vendor.dcamapi4 import DCAM_IDPROP, DCAMWAIT_CAPEVENT

    DCAM_AVAILABLE = True
    DCAM_IMPORT_ERROR = ""
except Exception as exc:  # dcamapi.dll 없음 등
    DCAM_AVAILABLE = False
    DCAM_IMPORT_ERROR = str(exc)

TRIGGER_SOURCE = {"INTERNAL": 1.0, "EXTERNAL": 2.0, "SOFTWARE": 3.0}
SENSOR_MODES = {"AREA": 1.0, "PROGRESSIVE": 12.0, "PHOTONRESOLVING": 18.0}


class CameraError(RuntimeError):
    pass


class DcamCamera:
    name = "Hamamatsu DCAM"
    simulated = False

    def __init__(self, buffer_count: int = 8):
        self.dcam = None
        self.is_connected = False
        self._lock = threading.RLock()
        self._api = False
        self._capturing = False
        self._buffers = 0
        self._default_buffers = max(3, int(buffer_count))
        self._owner: Optional[int] = None
        self.trigger_mode = "INTERNAL"
        self.last_error = ""

    # ---------------------------------------------------------------- 연결
    def connect(self) -> bool:
        if not DCAM_AVAILABLE:
            self.last_error = f"DCAM을 불러오지 못했습니다: {DCAM_IMPORT_ERROR}"
            return False
        with self._lock:
            if self.is_connected:
                return True
            try:
                if not self._api:
                    if not Dcamapi.init():
                        self.last_error = "DCAM API 초기화 실패 (다른 프로그램이 카메라를 쓰고 있지 않은지 확인)"
                        return False
                    self._api = True
                dev = Dcam(0)
                if not dev.dev_open():
                    self.last_error = "카메라 열기 실패"
                    return False
                self.dcam = dev
                self.is_connected = True
                self._capturing = False
                self._buffers = 0
                self.trigger_mode = "INTERNAL"
                _LOG.info("DCAM camera connected")
                return True
            except Exception as exc:
                self.last_error = f"카메라 연결 예외: {exc}"
                _LOG.exception("camera connect")
                return False

    def disconnect(self):
        with self._lock:
            self._owner = None
            self._stop_locked()
            if self.dcam is not None:
                try:
                    self.dcam.dev_close()
                except Exception:
                    _LOG.exception("dev_close")
            self.dcam = None
            self.is_connected = False
            if self._api:
                try:
                    Dcamapi.uninit()
                except Exception:
                    _LOG.exception("Dcamapi.uninit")
                self._api = False

    # ---------------------------------------------------------------- 독점
    def claim(self):
        """현재 스레드가 카메라를 독점한다 (맵핑 워커)."""
        with self._lock:
            me = threading.get_ident()
            if self._owner not in (None, me):
                raise CameraError("다른 작업이 카메라를 쓰고 있습니다.")
            self._owner = me

    def release(self):
        with self._lock:
            if self._owner == threading.get_ident():
                self._owner = None

    def _foreign(self):
        return self._owner is not None and self._owner != threading.get_ident()

    # ---------------------------------------------------------------- 캡처
    @property
    def is_capturing(self):
        return self._capturing

    def start_capture(self, buffer_count: Optional[int] = None) -> bool:
        with self._lock:
            if self._foreign() or not self.is_connected:
                return False
            if self._capturing:
                return True
            n = max(3, int(buffer_count or self._default_buffers))
            if not self.dcam.buf_alloc(n):
                self.last_error = f"프레임 버퍼 {n}개 할당 실패"
                return False
            self._buffers = n
            if not self.dcam.cap_start():
                self.dcam.buf_release()
                self._buffers = 0
                self.last_error = "캡처 시작 실패"
                return False
            self._capturing = True
            return True

    def stop_capture(self) -> bool:
        with self._lock:
            if self._foreign():
                return False
            return self._stop_locked()

    def _stop_locked(self):
        if self.dcam is None:
            self._capturing = False
            self._buffers = 0
            return True
        ok = True
        if self._capturing:
            try:
                ok = self.dcam.cap_stop() is not False
            except Exception:
                ok = False
                _LOG.exception("cap_stop")
            self._capturing = False
        if self._buffers:
            try:
                ok = (self.dcam.buf_release() is not False) and ok
            except Exception:
                ok = False
                _LOG.exception("buf_release")
            self._buffers = 0
        return ok

    @property
    def buffer_count(self):
        return self._buffers

    # ---------------------------------------------------------------- 속성
    def _set(self, prop, value) -> bool:
        if not self.is_connected:
            return False
        try:
            return self.dcam.prop_setvalue(prop, value) is not False
        except Exception:
            _LOG.exception("prop_setvalue %s=%s", prop, value)
            return False

    def _get(self, prop):
        if not self.is_connected:
            return None
        try:
            v = self.dcam.prop_getvalue(prop)
            return None if v is False else float(v)
        except Exception:
            return None

    def _with_capture_stopped(self, fn):
        """캡처 중에 바꾸면 위험한 속성(ROI·비닝·센서 모드)은 멈췄다가 다시 시작한다."""
        with self._lock:
            if self._foreign():
                return False
            was = self._capturing
            n = self._buffers
            if was:
                self._stop_locked()
            try:
                return fn()
            finally:
                if was:
                    self.start_capture(n)

    def set_exposure(self, seconds: float) -> bool:
        with self._lock:
            return self._set(DCAM_IDPROP.EXPOSURETIME, float(seconds))

    def get_exposure(self):
        with self._lock:
            return self._get(DCAM_IDPROP.EXPOSURETIME)

    def set_binning(self, n: int) -> bool:
        return self._with_capture_stopped(lambda: self._set(DCAM_IDPROP.BINNING, int(n)))

    def set_sensor_mode(self, name: str) -> bool:
        code = SENSOR_MODES.get(str(name).upper().replace(" ", ""))
        if code is None:
            return False
        return self._with_capture_stopped(lambda: self._set(DCAM_IDPROP.SENSORMODE, code))

    def set_roi(self, y0: int, height: int) -> bool:
        if y0 < 0 or height <= 0:
            raise ValueError("ROI 시작은 0 이상, 높이는 1 이상이어야 합니다.")

        def apply():
            ok = self._set(DCAM_IDPROP.SUBARRAYMODE, 1)
            ok = self._set(DCAM_IDPROP.SUBARRAYVSIZE, int(height)) and ok
            ok = self._set(DCAM_IDPROP.SUBARRAYVPOS, int(y0)) and ok
            ok = self._set(DCAM_IDPROP.SUBARRAYMODE, 2) and ok
            return ok
        return self._with_capture_stopped(apply)

    def set_cooler(self, on: bool) -> bool:
        with self._lock:
            ok = self._set(DCAM_IDPROP.SENSORCOOLER, 4.0 if on else 1.0)
            try:
                self.dcam.prop_setvalue(DCAM_IDPROP.SENSORCOOLERFAN, 1.0)
            except Exception:
                pass
            return ok

    def get_temperature(self):
        # 측정 중에는 다른 스레드에서 조회하지 않는다 (DCAM 경쟁 방지).
        if self._foreign():
            return None
        if not self._lock.acquire(blocking=False):
            return None
        try:
            return self._get(DCAM_IDPROP.SENSORTEMPERATURE)
        finally:
            self._lock.release()

    def geometry(self) -> dict:
        with self._lock:
            out = {}
            for name in ("BINNING", "SUBARRAYMODE", "SUBARRAYHSIZE", "SUBARRAYHPOS",
                         "SUBARRAYVSIZE", "SUBARRAYVPOS"):
                v = self._get(getattr(DCAM_IDPROP, name))
                if v is not None:
                    out[name] = v
            return out

    def min_trigger_interval(self):
        with self._lock:
            vals = [v for v in (self._get(DCAM_IDPROP.TIMING_MINTRIGGERINTERVAL),
                                self._get(DCAM_IDPROP.TIMING_CYCLICTRIGGERPERIOD)) if v and v > 0]
            return max(vals) if vals else None

    def set_trigger_mode(self, mode: str) -> bool:
        mode = str(mode).upper()
        if mode not in TRIGGER_SOURCE:
            raise ValueError(mode)
        with self._lock:
            if self._foreign():
                return False
            was = self._capturing
            n = self._buffers
            if was:
                self._stop_locked()
            ok = self._set(DCAM_IDPROP.TRIGGERSOURCE, TRIGGER_SOURCE[mode])
            if ok and mode in ("EXTERNAL", "SOFTWARE"):
                try:
                    self.dcam.prop_setvalue(DCAM_IDPROP.TRIGGERACTIVE, 1.0)  # edge
                except Exception:
                    pass
                if mode == "EXTERNAL":
                    try:
                        self.dcam.prop_setvalue(DCAM_IDPROP.TRIGGERPOLARITY, 1.0)
                    except Exception:
                        pass
                    time.sleep(0.1)
            actual = self._get(DCAM_IDPROP.TRIGGERSOURCE)
            ok = ok and actual is not None and abs(actual - TRIGGER_SOURCE[mode]) < 1e-6
            if ok:
                self.trigger_mode = mode
            else:
                self.last_error = f"트리거 모드 {mode} 설정 실패 (현재 {actual})"
            if was:
                self.start_capture(n)
            return ok

    # ---------------------------------------------------------------- 프레임
    def grab_latest(self, timeout_ms: int = 100):
        """라이브뷰용. 새 프레임을 짧게 기다렸다가 최신 프레임을 준다. 독점 중이면 None."""
        if self._foreign():
            return None
        if not self._lock.acquire(blocking=False):
            return None
        try:
            if self._foreign() or not self._capturing:
                return None
            if not self.dcam.wait_capevent_frameready(max(1, int(timeout_ms))):
                return None
            f = self.dcam.buf_getlastframedata()
            return None if f is False or f is None else np.asarray(f)
        except Exception:
            _LOG.exception("grab_latest")
            return None
        finally:
            self._lock.release()

    def wait_frame_ready(self, timeout_ms: int) -> bool:
        with self._lock:
            if not self._capturing:
                return False
            return bool(self.dcam.wait_capevent_frameready(max(1, int(timeout_ms))))

    def wait_exposure_end(self, timeout_ms: int) -> bool:
        """노출이 끝나는 순간까지 기다린다 (판독·전송은 아직). 다음 이동을 앞당길 때 쓴다."""
        with self._lock:
            if not self._capturing:
                return False
            r = self.dcam.wait_event(DCAMWAIT_CAPEVENT.EXPOSUREEND, max(1, int(timeout_ms)))
            return r is not False

    def transfer_info(self):
        """(가장 최근 버퍼 인덱스, 누적 프레임 수) 또는 None."""
        with self._lock:
            if not self._capturing:
                return None
            info = self.dcam.cap_transferinfo()
            if info is False:
                return None
            return int(info.nNewestFrameIndex), int(info.nFrameCount)

    def frame_at(self, index: int):
        with self._lock:
            f = self.dcam.buf_getframedata(int(index))
            return None if f is False else np.asarray(f)

    def fire_software_trigger(self) -> bool:
        with self._lock:
            return bool(self.dcam.cap_firetrigger())

    def grab_fresh(self, timeout_ms: int = 1000, count_before: Optional[int] = None):
        """이 호출 이후 새로 찍힌 프레임만 돌려준다. 시간 초과면 CameraError.

        SOFTWARE 모드면 트리거를 쏜다. INTERNAL 모드면 프레임 번호가 늘어난 것만 받는다
        (이동 중에 시작된 노출을 피하려면 SOFTWARE 모드를 쓴다).
        """
        with self._lock:
            if count_before is None:
                info = self.transfer_info()
                if info is None:
                    raise CameraError("카메라 프레임 번호를 읽지 못했습니다.")
                count_before = info[1]
                if self.trigger_mode == "SOFTWARE" and not self.dcam.cap_firetrigger():
                    raise CameraError("소프트웨어 트리거 실패")
            deadline = time.monotonic() + timeout_ms / 1000.0
            while time.monotonic() < deadline:
                left = max(1, int((deadline - time.monotonic()) * 1000))
                if not self.dcam.wait_capevent_frameready(left):
                    continue
                info = self.transfer_info()
                if info is not None and info[1] > count_before:
                    f = self.frame_at(info[0])
                    if f is not None:
                        return f
            raise CameraError("새 프레임 대기 시간 초과")

    def trigger_start(self):
        """SOFTWARE 모드에서 트리거를 쏘고 (그 직전 프레임 수)를 돌려준다. grab_fresh(count_before=)와 짝."""
        with self._lock:
            info = self.transfer_info()
            if info is None:
                raise CameraError("카메라 프레임 번호를 읽지 못했습니다.")
            if self.trigger_mode == "SOFTWARE" and not self.dcam.cap_firetrigger():
                raise CameraError("소프트웨어 트리거 실패")
            return info[1]
