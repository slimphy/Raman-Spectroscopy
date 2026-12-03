"""Raman mapping application using MultiFields XY and Precibeo Z.

This file reuses the UI, camera, spectrum analysis, and mapping workers from
``main.py`` while replacing its single Precibeo XYZ controller with a hybrid
stage:

* X/Y: MultiFields Carrier.L1010s.XY, MCM-Newton.MS2 on COM3
* Z:   the existing Precibeo controller (COM7 / PRECON000620A by default)

The application-facing coordinate unit remains micrometres so the existing
mapping code does not need unit changes.  The adapter converts X/Y to and from
millimetres only at the MultiFields API boundary.

Run::

    python main_MF_piezo.py
    python main_MF_piezo.py --simulate-stage
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import threading
import time
from typing import Optional

import main as raman_app
from serial.tools import list_ports
from Piezo_controller_MF import MCMNewtonMS2Controller, MultiFieldError
from stage_controller import PiezoController as PrecibeoController


class MFPrecibeoHybridStage:
    """Expose MultiFields XY + Precibeo Z through the legacy XYZ interface.

    Public positions and speeds use micrometres and micrometres/second, as
    expected by ``main.py``.  MultiFields values are converted to mm/mm/s.
    """

    # Precibeo의 move_to_logical은 명령만 보내고 즉시 돌아온다(fire-and-forget).
    # 이 어댑터는 MF XY의 STAT:TARG와 Precibeo Z의 RP를 폴링해 도착을 확인한
    # 뒤에야 돌아오므로, wait_ack=False라도 블로킹이다. 정밀도는 올라가지만
    # "움직이는 동안 프레임을 받는" 연속 fly-scan은 성립하지 않는다.
    # 워커가 이 차이를 보고 안전한 경로를 고를 수 있도록 능력을 명시한다.
    BLOCKING_MOVES = True
    # MF 컨트롤러에는 Precibeo TO에 해당하는 위치 트리거 출력이 없다.
    # set_trigger_out(axis='x'/'y')는 무시되므로, XY를 빠른 축으로 쓰는
    # 하드웨어 트리거 맵핑은 프레임을 한 장도 받지 못한다.
    SUPPORTS_XY_TRIGGER_OUT = False
    SUPPORTS_Z_TRIGGER_OUT = True

    MF_MIN_UM = -50_000.0
    MF_MAX_UM = 50_000.0
    # 10 mm/s는 무부하 표준형 사양값이다. 실제 장비에서는 5000 um/s에서
    # 254(기계적 한계)와 이동 완료 대기 초과가 자주 나오고 1000 um/s에서는
    # 거의 나오지 않는 것이 확인됐다. 스틱슬립 구동은 속도가 올라가면 슬립이
    # 커져 폐루프가 목표로 수렴하지 못하고, 그대로 스트로크 끝까지 밀려간다.
    # 따라서 사양 한계와 실사용 한계를 분리한다.
    MF_MAX_SPEED_UM_S = 10_000.0
    # 검증된 상한. 부하를 바꾸거나 더 빠른 값을 실측으로 확인했다면 올려도
    # 되지만, 확인 없이 올리면 위 오류가 다시 나온다.
    MF_RELIABLE_SPEED_UM_S = 2_000.0
    MF_MAPPING_SPEED_MM_S = 2.0
    MF_MAPPING_ACCELERATION_MM_S2 = 100.0
    MF_MAPPING_DECELERATION_MM_S2 = 100.0
    SOFTWARE_MAPPING_SETTLE_S = 0.0
    MF_MIN_STEP_UM = 0.01
    # Do not re-command the other MF axis for encoder noise below the specified
    # 10 nm minimum incremental motion.
    POSITION_EPSILON_UM = 0.01
    MF_USB_SERIAL = "5AE6077345"
    MF_USB_VID_PID = (0x1A86, 0x55D3)
    PRECIBEO_USB_SERIAL = "PRECON000620A"
    PRECIBEO_USB_VID_PID = (0x0403, 0x6015)
    READ_RETRIES = 2
    READ_RETRY_DELAY_S = 0.06
    # A late reply is not a dead cable.  Only a real transport failure closes
    # the ports now, so a burst of slow answers no longer aborts a long map.
    CONSECUTIVE_FAILURE_LIMIT = 10
    TRANSPORT_RECOVERY_ATTEMPTS = 4
    # Windows can take two to three seconds to re-enumerate a CH343 after a
    # drop, so one retry a second after the failure usually finds nothing.
    TRANSPORT_RECOVERY_DELAY_S = 1.5
    # Arrival window for a commanded XY target.  The stick-slip positioner does
    # not hold the 0.2 um window inherited from the Precibeo stage; measure the
    # residual distribution with MODE:FIN on and off before tightening this.
    XY_TOLERANCE_UM = 0.5
    # Relative MOVE:JOG correction used when an absolute move lands outside the
    # window above.  It runs only where a target is verified (row starts and
    # manual moves), never per mapping point, so it does not affect map speed.
    JOG_CORRECTION_ATTEMPTS = 6
    JOG_MIN_STEP_UM = 0.02
    JOG_SETTLE_TIMEOUT_S = 3.0
    # 이동 완료 대기 한계. estimate_motion_time()이 주는 이상적인 사다리꼴
    # 프로파일 시간은 하한일 뿐이다. 스틱슬립 구동은 긴 구간에서 명령 속도에
    # 못 미치고, MODE:FIN이 켜져 있으면 도착 후 미세 정정 구간이 더 붙는다.
    # 그래서 예상 시간에 배수 여유와 고정 여유를 함께 준다. 한계를 넉넉히
    # 잡아도 정상 이동은 STAT:TARG로 즉시 빠져나가므로 손해가 없고, 짧게
    # 잡으면 멀쩡한 이동이 "대기 시간 초과"로 중단된다.
    MOTION_TIMEOUT_MARGIN_FACTOR = 4.0
    MOTION_TIMEOUT_FIXED_MARGIN_S = 5.0
    MOTION_TIMEOUT_MIN_S = 5.0
    MOTION_TIMEOUT_MAX_S = 300.0
    # STAT:TARG still reads 1 for a few milliseconds after a new MOVE:JOG is
    # accepted, so polling it immediately can report the previous move as
    # finished and the residual would then be measured while the axis is still
    # travelling.  Hold off for the jog's own flight time first.
    JOG_LAUNCH_DELAY_S = 0.05
    # Precibeo Z 도착 폴링 간격. 예전 20 ms는 Z 이동 1초당 RP z를 50번
    # 보냈다. Z 하드웨어는 바뀌지 않았는데도 MF 전환 후 Z까지 끊기기
    # 시작한 원인이 이 새 폴링 부하였다. 50 ms로 늘려도 도착 판정이 늦어지는
    # 폭은 한 주기뿐이다.
    Z_TARGET_POLL_INTERVAL_S = 0.05

    def __init__(
        self,
        port: str = "COM7",
        baudrate: int = 115200,
        simulate: bool = False,
        *,
        xy_port: str = "COM3",
    ) -> None:
        self.port = str(port)
        self.xy_port = str(xy_port)
        self.baudrate = int(baudrate)
        self.simulate = bool(simulate)
        self.lock = threading.RLock()

        self.xy_stage = MCMNewtonMS2Controller(
            simulate=self.simulate,
            logger=lambda message: print(f"[MF XY] {message}"),
        )
        self.z_stage = PrecibeoController(
            port=self.port,
            baudrate=self.baudrate,
            simulate=self.simulate,
        )

        self.is_connected = False
        self.last_error = ""
        self.speed_um_s = 1000.0
        self._stop_event = threading.Event()
        self._last_z_move_ack = ""
        self._consecutive_read_failures = 0
        self._last_good_read_monotonic = 0.0
        self._last_clamped_speed_um_s = 0.0

        self.offset_x = 0.0
        self.offset_y = 0.0
        self.offset_z = 0.0
        self.hard_x = 0.0
        self.hard_y = 0.0
        self.hard_z = 0.0
        self.logical_x = 0.0
        self.logical_y = 0.0
        self.logical_z = 0.0

    @property
    def serial_conn(self):
        """Compatibility alias for code that inspects the Precibeo port."""
        return self.z_stage.serial_conn

    @staticmethod
    def _finite(value: float, name: str) -> float:
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"{name} 값은 유한한 숫자여야 합니다.")
        return result

    def _set_connected_state(self) -> None:
        self.is_connected = bool(
            self.xy_stage.is_connected and self.z_stage.is_connected
        )

    @staticmethod
    def _discover_usb_port(
        serial_number: str,
        vid_pid: tuple[int, int],
        fallback: str,
    ) -> str:
        """Find a known controller after Windows has reassigned its COM port."""
        wanted_serial = serial_number.casefold()
        for info in list_ports.comports():
            found_serial = str(info.serial_number or "").strip().casefold()
            if found_serial and found_serial == wanted_serial:
                return str(info.device)
        for info in list_ports.comports():
            if (info.vid, info.pid) == vid_pid:
                return str(info.device)
        return str(fallback)

    @staticmethod
    def _friendly_connection_error(message: str) -> str:
        text = str(message).strip() or "알 수 없는 연결 오류"
        lowered = text.casefold()
        # Windows raises PermissionError for both "another program holds the
        # port" (error 5) and "the device is not functioning" (error 31).  The
        # second one is a dead USB link, not a busy port, and telling the user
        # to close other programs sends them the wrong way.  Check it first.
        dead_link_markers = (
            "none, 31)",
            ", 31)",
            "gen_failure",
            "장치가 작동하지 않습니다",
            "not functioning",
        )
        if any(marker in lowered for marker in dead_link_markers):
            return (
                f"{text}\n\nUSB 링크가 끊어졌습니다(ERROR_GEN_FAILURE). 포트를 열 수는 "
                "있으나 컨트롤러와의 USB 전송이 실패합니다. 다른 프로그램의 점유 문제가 "
                "아니므로 프로그램을 닫아도 해결되지 않습니다.\n"
                "MS2 전원과 USB 케이블을 다시 연결하거나, 장치 관리자에서 CH343을 "
                "'사용 안 함' → '사용'으로 재초기화하세요. 반복된다면 USB 허브를 거치지 "
                "말고 메인보드 포트에 직접 연결하십시오."
            )
        busy_markers = (
            "permissionerror",
            "access is denied",
            "access denied",
            "accesso negato",
            "errno 13",
            "액세스가 거부",
        )
        missing_markers = (
            "file not found",
            "cannot find",
            "could not open port",
            "지정된 파일을 찾을 수",
        )
        if any(marker in lowered for marker in busy_markers):
            return (
                f"{text}\n\n해당 COM 포트를 다른 프로그램이 사용 중입니다. "
                "main_MF_piezo.py, Piezo_controller_MF.py, 제조사 MCNewton 프로그램 "
                "중 하나만 실행하고 남아 있는 python.exe 프로세스를 종료한 뒤 다시 연결하세요."
            )
        if any(marker in lowered for marker in missing_markers):
            return (
                f"{text}\n\nUSB 장치가 빠졌거나 Windows에서 COM 번호가 바뀌었습니다. "
                "케이블을 다시 연결한 뒤 장치 관리자에서 포트를 확인하세요."
            )
        return text

    def connect(self, port_name: Optional[str] = None) -> bool:
        """Connect the known MF XY and Precibeo Z USB devices."""
        with self.lock:
            if port_name:
                self.port = str(port_name).strip()
            if not self.simulate:
                configured_xy = self.xy_port
                configured_z = self.port
                self.xy_port = self._discover_usb_port(
                    self.MF_USB_SERIAL,
                    self.MF_USB_VID_PID,
                    configured_xy,
                )
                self.port = self._discover_usb_port(
                    self.PRECIBEO_USB_SERIAL,
                    self.PRECIBEO_USB_VID_PID,
                    configured_z,
                )
                if self.xy_port != configured_xy or self.port != configured_z:
                    print(
                        "[Hybrid Stage] USB 식별자로 COM 포트 자동 선택: "
                        f"MF XY={self.xy_port}, Precibeo Z={self.port}"
                    )
            self.z_stage.port = self.port
            if not self.simulate and self.port.casefold() == self.xy_port.casefold():
                self.last_error = (
                    f"XY가 {self.xy_port}를 사용하므로 Precibeo Z에는 다른 COM 포트가 "
                    "필요합니다. 현재 Precibeo 기본값은 COM7입니다."
                )
                print(f"[Hybrid Stage] {self.last_error}")
                return False

            self.disconnect()
            try:
                self.xy_stage.connect(self.xy_port)
                if not self.z_stage.connect(self.port):
                    raise RuntimeError(f"Precibeo Z {self.port} 연결 실패")
                self._set_connected_state()
                if not self.is_connected:
                    raise RuntimeError("XY/Z 중 하나가 연결되지 않았습니다.")
                self.read_position()
                self._consecutive_read_failures = 0
                self._stop_event.clear()
                self.last_error = ""
                print(
                    f"[Hybrid Stage] 연결 완료: MF XY={self.xy_port}, "
                    f"Precibeo Z={self.port}"
                )
                return True
            except Exception as exc:
                detail = str(exc)
                if not self.z_stage.is_connected:
                    z_detail = str(getattr(self.z_stage, "last_error", "")).strip()
                    if z_detail and z_detail not in detail:
                        detail = f"{detail}: {z_detail}"
                self.last_error = self._friendly_connection_error(detail)
                print(f"[Hybrid Stage] 연결 실패: {self.last_error}")
                self.disconnect()
                return False

    def disconnect(self) -> None:
        with self.lock:
            if self.xy_stage.is_connected or self.z_stage.is_connected:
                try:
                    self.stop_motion()
                except Exception:
                    pass
            try:
                self.xy_stage.disconnect()
            finally:
                self.z_stage.disconnect()
                self._set_connected_state()

    def _require_connected(self) -> None:
        self._set_connected_state()
        if not self.is_connected:
            raise RuntimeError(
                "MF XY 또는 Precibeo Z 연결이 끊어졌습니다. "
                + self._transport_state_detail()
            )

    def _transport_state_detail(self) -> str:
        xy_error = str(getattr(self.xy_stage, "last_error", "")).strip() or "없음"
        z_error = str(getattr(self.z_stage, "last_error", "")).strip() or "없음"
        return (
            f"[MF XY connected={self.xy_stage.is_connected}, last_error={xy_error!r}; "
            f"Precibeo Z connected={self.z_stage.is_connected}, last_error={z_error!r}]"
        )

    def _recover_failed_transports(self, context: str) -> bool:
        """Reopen a controller after one transient USB/driver handle failure."""
        if self.simulate:
            self.xy_stage.is_connected = True
            self.z_stage.is_connected = True
            self._set_connected_state()
            return True

        recovery_errors = []
        for attempt in range(1, self.TRANSPORT_RECOVERY_ATTEMPTS + 1):
            if attempt > 1:
                time.sleep(self.TRANSPORT_RECOVERY_DELAY_S)
            try:
                if not self.xy_stage.is_connected:
                    self.xy_port = self._discover_usb_port(
                        self.MF_USB_SERIAL,
                        self.MF_USB_VID_PID,
                        self.xy_port,
                    )
                    self.xy_stage.connect(self.xy_port)
                if not self.z_stage.is_connected:
                    self.port = self._discover_usb_port(
                        self.PRECIBEO_USB_SERIAL,
                        self.PRECIBEO_USB_VID_PID,
                        self.port,
                    )
                    self.z_stage.port = self.port
                    if not self.z_stage.connect(self.port):
                        raise RuntimeError(
                            str(getattr(self.z_stage, "last_error", "")).strip()
                            or f"Precibeo Z {self.port} 재연결 실패"
                        )
                self._set_connected_state()
                if self.is_connected:
                    self._consecutive_read_failures = 0
                    self._stop_event.clear()
                    print(
                        f"[Hybrid Stage] {context}: 자동 재연결 성공 "
                        f"(MF XY={self.xy_port}, Precibeo Z={self.port})"
                    )
                    return True
            except Exception as exc:
                recovery_errors.append(f"{attempt}차: {exc}")
                print(
                    f"[Hybrid Stage] {context}: 자동 재연결 {attempt}차 실패: {exc}"
                )

        self._set_connected_state()
        detail = " / ".join(recovery_errors) or self._transport_state_detail()
        self.last_error = f"{context}: 자동 재연결 실패 - {detail}"
        return False

    def reconnect(self, context: str = "재연결") -> bool:
        """Public recovery hook for mapping workers after a dropped transport."""
        with self.lock:
            return self._recover_failed_transports(context)

    def correct_axis_residual(
        self,
        axis_label: str,
        target_um: float,
        tolerance_um: Optional[float] = None,
    ) -> tuple[bool, Optional[float]]:
        """Close the residual an absolute XY move left behind.

        Once the controller reports on-target, re-sending the same absolute
        MOVE:CLOS does not move the axis, so a residual left by a coarse
        stick-slip step cannot be retried away.  A relative MOVE:JOG is
        measured from the encoder position and does move.

        Returns ``(arrived, measured_position_um)``.
        """
        axis = str(axis_label).strip().lower()
        if axis not in ("x", "y"):
            raise ValueError("MF 잔차 보정은 X/Y 축만 지원합니다.")
        target = self._finite(target_um, f"{axis.upper()} 목표")
        tolerance = float(
            self.XY_TOLERANCE_UM if tolerance_um is None else tolerance_um
        )
        axis_name = axis.upper()

        with self.lock:
            self._require_connected()
            # Make sure the axis has finished travelling before its residual is
            # measured; jogging a moving axis would only overshoot.
            self.xy_stage.wait_axis_settled(axis_name, timeout=2.0)
            actual, _raw = self.query_axis_position(axis, timeout=0.5)
            for attempt in range(1, self.JOG_CORRECTION_ATTEMPTS + 1):
                if actual is None:
                    return False, None
                residual = target - float(actual)
                if abs(residual) <= tolerance:
                    return True, float(actual)
                if abs(residual) < self.JOG_MIN_STEP_UM:
                    # Below the positioner's minimum incremental motion; a jog
                    # this small would only add serial traffic.
                    return False, float(actual)
                self.xy_stage.nudge_axis(
                    axis_name, residual / 1000.0, log_io=False
                )
                jog_flight_s = (
                    abs(residual) / 1000.0
                    / max(0.001, self.xy_stage.JOG_SPEED_MM_S)
                )
                time.sleep(self.JOG_LAUNCH_DELAY_S + jog_flight_s)
                self.xy_stage.wait_until_stopped(
                    self.JOG_SETTLE_TIMEOUT_S,
                    cancelled=self._stop_event.is_set,
                    axes=(axis_name,),
                    check_errors=False,
                )
                actual, _raw = self.query_axis_position(axis, timeout=0.5)
                print(
                    f"[Hybrid Stage] {axis_name} 잔차 보정 {attempt}회: "
                    f"{residual:+.4f} um 이동 → 실측 {actual} um "
                    f"(목표 {target:.4f}, 허용 {tolerance:.4f})"
                )

            if actual is None:
                return False, None
            return abs(target - float(actual)) <= tolerance, float(actual)

    def _update_logical_cache(self) -> tuple[float, float, float]:
        self.logical_x = self.hard_x - self.offset_x
        self.logical_y = self.hard_y - self.offset_y
        self.logical_z = self.hard_z - self.offset_z
        return self.logical_x, self.logical_y, self.logical_z

    def _physical_xy_um(self, logical_x: float, logical_y: float) -> tuple[float, float]:
        physical_x = self._finite(logical_x, "X 목표") + self.offset_x
        physical_y = self._finite(logical_y, "Y 목표") + self.offset_y
        reported = getattr(self.xy_stage, "travel_range", {}) or {}
        for axis, value in (("X", physical_x), ("Y", physical_y)):
            # 컨트롤러가 실제 스트로크를 알려주면 그 값이 우선한다. 설정
            # 상수는 하드웨어를 확인하지 못했을 때의 대비책일 뿐이고, 그것만
            # 믿으면 스트로크 밖 목표가 통과해 이동 도중 254로 실패한다.
            limits = reported.get(axis)
            if limits is not None:
                low_um, high_um = limits[0] * 1000.0, limits[1] * 1000.0
                source = "컨트롤러 보고 범위"
            else:
                low_um, high_um = self.MF_MIN_UM, self.MF_MAX_UM
                source = "설정 범위(컨트롤러 미보고)"
            if not low_um <= value <= high_um:
                raise MultiFieldError(
                    f"{axis} 물리 목표 {value:.3f} um가 {source} "
                    f"[{low_um:.0f}, {high_um:.0f}] um 밖입니다. "
                    "현재 SET ZERO 오프셋도 포함된 값입니다."
                )
        return physical_x, physical_y

    def _mf_motion_profile(self, fast_mapping: bool) -> tuple[float, float, float]:
        if fast_mapping:
            return (
                self.MF_MAPPING_SPEED_MM_S,
                self.MF_MAPPING_ACCELERATION_MM_S2,
                self.MF_MAPPING_DECELERATION_MM_S2,
            )
        requested = max(0.1, float(self.speed_um_s))
        allowed = min(self.MF_MAX_SPEED_UM_S, self.MF_RELIABLE_SPEED_UM_S)
        if requested > allowed:
            if requested != self._last_clamped_speed_um_s:
                self._last_clamped_speed_um_s = requested
                print(
                    f"[Hybrid Stage] 요청 속도 {requested:.0f} um/s를 검증된 "
                    f"상한 {allowed:.0f} um/s로 제한합니다. 이보다 빠르면 "
                    "스틱슬립 구동이 목표에 수렴하지 못하고 254(기계적 한계) "
                    "또는 이동 완료 대기 초과로 실패합니다."
                )
            requested = allowed
        return (
            requested / 1000.0,
            self.xy_stage.DEFAULT_ACCELERATION_MM_S2,
            self.xy_stage.DEFAULT_DECELERATION_MM_S2,
        )

    def _mf_speed_mm_s(self) -> float:
        return self._mf_motion_profile(False)[0]

    def _mf_timeout(self, distance_um: float, fast_mapping: bool) -> float:
        speed_mm_s, acceleration, deceleration = self._mf_motion_profile(
            fast_mapping
        )
        distance_mm = abs(float(distance_um)) / 1000.0
        estimate = self.xy_stage.estimate_motion_time(
            distance_mm,
            speed_mm_s,
            acceleration,
            deceleration,
        )
        budget = (
            estimate * self.MOTION_TIMEOUT_MARGIN_FACTOR
            + self.MOTION_TIMEOUT_FIXED_MARGIN_S
        )
        return max(
            self.MOTION_TIMEOUT_MIN_S,
            min(self.MOTION_TIMEOUT_MAX_S, budget),
        )

    def _read_position_once(self) -> tuple[float, float, float]:
        self._require_connected()
        x_mm, y_mm = self.xy_stage.read_position(timeout=0.5)
        self.hard_x = float(x_mm) * 1000.0
        self.hard_y = float(y_mm) * 1000.0

        z_value, raw = self.z_stage.query_axis_position("z", timeout=0.5)
        if z_value is None:
            detail = str(getattr(self.z_stage, "last_error", "")).strip()
            suffix = f" ({detail})" if detail else ""
            raise RuntimeError(f"Precibeo Z 위치 응답이 없습니다: {raw!r}{suffix}")
        # z_stage's own offset is intentionally kept at zero.  The hybrid
        # adapter owns the logical zero for all three axes.
        self.hard_z = float(z_value)
        return self._update_logical_cache()

    def read_position(self) -> tuple[float, float, float]:
        """Read all axes, tolerating one isolated USB/serial timeout."""
        with self.lock:
            last_error: Optional[Exception] = None
            for attempt in range(self.READ_RETRIES):
                try:
                    result = self._read_position_once()
                    self._consecutive_read_failures = 0
                    self._last_good_read_monotonic = time.monotonic()
                    self.last_error = ""
                    return result
                except Exception as exc:
                    last_error = exc
                    self._set_connected_state()
                    if not self.is_connected:
                        if (
                            attempt + 1 < self.READ_RETRIES
                            and self._recover_failed_transports("위치 조회")
                        ):
                            continue
                        break
                    if attempt + 1 >= self.READ_RETRIES:
                        break
                    time.sleep(self.READ_RETRY_DELAY_S)

            self._consecutive_read_failures += 1
            hard_transport_failure = not (
                self.xy_stage.is_connected and self.z_stage.is_connected
            )
            if hard_transport_failure:
                message = (
                    "하이브리드 스테이지 통신 연결 복구 실패: "
                    f"{last_error}; {self._transport_state_detail()}"
                )
            else:
                message = (
                    "하이브리드 스테이지 위치 조회 실패 "
                    f"({self._consecutive_read_failures}/"
                    f"{self.CONSECUTIVE_FAILURE_LIMIT}): {last_error}"
                )
            self.last_error = message
            if (
                hard_transport_failure
                or self._consecutive_read_failures >= self.CONSECUTIVE_FAILURE_LIMIT
            ):
                # Close both sides without issuing more motion commands through
                # a transport that has already failed.  Reconnection is manual.
                self.xy_stage.disconnect()
                self.z_stage.disconnect()
                self._set_connected_state()
                message += " - 연결을 안전하게 닫았습니다. 다시 연결하세요."
                self.last_error = message
            raise RuntimeError(message) from last_error

    def get_logical_position(self) -> tuple[float, float, float]:
        return self._update_logical_cache()

    def get_position(self) -> tuple[float, float, float]:
        return self.get_logical_position()

    def query_axis_position(self, axis_label: str, timeout: float = 0.5):
        axis = str(axis_label).strip().lower()
        if axis not in ("x", "y", "z"):
            raise ValueError(f"Invalid stage axis: {axis}")
        with self.lock:
            self._require_connected()
            if axis in ("x", "y"):
                x_mm, y_mm = self.xy_stage.read_position(timeout=timeout)
                self.hard_x = x_mm * 1000.0
                self.hard_y = y_mm * 1000.0
                logical = self._update_logical_cache()[0 if axis == "x" else 1]
                channel = 1 if axis == "x" else 2
                raw = f"{channel}-SENS:POS {(x_mm if axis == 'x' else y_mm):.6f}"
                return logical, raw

            physical_z, raw = self.z_stage.query_axis_position("z", timeout=timeout)
            if physical_z is None:
                return None, raw
            self.hard_z = float(physical_z)
            logical_z = self._update_logical_cache()[2]
            return logical_z, raw

    def set_zero(self) -> None:
        with self.lock:
            self.read_position()
            self.offset_x = self.hard_x
            self.offset_y = self.hard_y
            self.offset_z = self.hard_z
            self._update_logical_cache()
            print(
                "[Hybrid Stage] 논리 영점 설정: "
                f"MF X={self.offset_x:.3f} um, MF Y={self.offset_y:.3f} um, "
                f"Precibeo Z={self.offset_z:.3f} um"
            )

    def set_speed(self, speed: float) -> None:
        speed_um_s = self._finite(speed, "속도")
        if speed_um_s <= 0.0:
            raise ValueError("속도는 0보다 커야 합니다.")
        self.speed_um_s = min(speed_um_s, self.MF_MAX_SPEED_UM_S)
        if self.z_stage.is_connected:
            self.z_stage.send_command(f"SP z{speed_um_s:.3f}", wait_for_ack=True)
        print(
            f"[Hybrid Stage] 속도: MF XY={self.speed_um_s:.3f} um/s, "
            f"Precibeo Z={speed_um_s:.3f} um/s"
        )

    def _move_mf_axis(self, axis: str, logical_target_um: float) -> str:
        if axis == "x":
            physical_x, _ = self._physical_xy_um(logical_target_um, self.logical_y)
            physical_target = physical_x
            axis_name = "X"
        else:
            _, physical_y = self._physical_xy_um(self.logical_x, logical_target_um)
            physical_target = physical_y
            axis_name = "Y"
        self.xy_stage.move_axis_absolute(
            axis_name,
            physical_target / 1000.0,
            speed_mm_s=self._mf_speed_mm_s(),
        )
        return f"MF CH{1 if axis == 'x' else 2} MOVE:CLOS"

    def move_axis_to_logical(self, axis_label: str, target: float, timeout: float = 0.5):
        axis = str(axis_label).strip().lower()
        if axis not in ("x", "y", "z"):
            raise ValueError(f"Invalid stage axis: {axis}")
        target = self._finite(target, f"{axis.upper()} 목표")
        with self.lock:
            self._require_connected()
            self._stop_event.clear()
            if axis in ("x", "y"):
                return self._move_mf_axis(axis, target)
            if not self._z_is_referenced():
                raise RuntimeError(
                    "Precibeo Z Reference가 설정되지 않았습니다. "
                    "'Find Reference (MF XY + Z)'를 먼저 실행하세요."
                )
            physical_z = target + self.offset_z
            self._last_z_move_ack = self.z_stage.move_axis_to_logical(
                "z", physical_z, timeout=timeout
            )
            return self._last_z_move_ack

    def _z_is_referenced(self) -> bool:
        if self.simulate:
            return True
        response = ''
        for _ in range(3):
            response = self.z_stage.send_command('RI z', wait_for_ack=True, timeout=1.0)
            match = re.search(r'z\s*([01])', response or '', re.IGNORECASE)
            if match:
                return int(match.group(1)) == 1
            if not self.z_stage.is_connected:
                break
        raise RuntimeError(f'Precibeo Z Reference 응답 확인 불가: {response!r}; '
                           f'{self._transport_state_detail()}')

    def prepare_homoepi(self):
        """Validate once per scan/resume; fast sweeps never poll RI/RP."""
        with self.lock:
            self._require_connected()
            self.read_position()
            if not all(self._xy_reference_states()) or not self._z_is_referenced():
                raise RuntimeError('Reference 미설정: 기준점 확인 후 이어서 측정하세요.')

    def command_z_fast(self, target):
        target = self._finite(target, 'Z 목표')
        with self.lock:
            self._require_connected()
            self.z_stage.command_z_fast(target + self.offset_z)
            self.logical_z = target  # commanded, not measured

    def start_homoepi_point(self, x, y, z):
        # Verify XY travel once per point; keep Z completely out of arrival polling.
        self.move_to_logical(x, y, self.logical_z, wait_ack=False)
        self.command_z_fast(z)

    def _xy_reference_states(self) -> tuple[bool, bool]:
        if self.simulate:
            return True, True
        return tuple(
            bool(
                self.xy_stage._query_channel_value(
                    channel,
                    "SENS:REF",
                    "SENS:REF",
                    int,
                )
            )
            for channel in (1, 2)
        )

    def _wait_z_target(self, logical_target: float, timeout: float) -> None:
        deadline = time.monotonic() + max(1.0, float(timeout))
        last_value = None
        while time.monotonic() < deadline:
            if self._stop_event.is_set():
                raise RuntimeError("Z 이동이 사용자에 의해 중단되었습니다.")
            value, _raw = self.query_axis_position("z", timeout=0.5)
            if value is not None:
                last_value = float(value)
                if abs(last_value - logical_target) <= 0.1:
                    return
            time.sleep(self.Z_TARGET_POLL_INTERVAL_S)
        raise RuntimeError(
            f"Precibeo Z 목표 미도달: target={logical_target:.3f} um, "
            f"actual={last_value}, command_response={self._last_z_move_ack!r}"
        )

    def _issue_xy_move(
        self,
        changed_axes: tuple[str, ...],
        physical_x: float,
        physical_y: float,
        fast_mapping: bool,
    ) -> None:
        speed, acceleration, deceleration = self._mf_motion_profile(fast_mapping)
        if len(changed_axes) == 1:
            axis = changed_axes[0]
            physical_target = physical_x if axis == "X" else physical_y
            # Most XY mapping points change only the fast X axis. A
            # channel-specific MOVE:CLOS needs one serial command, whereas
            # reconfiguring both axes needs three.
            self.xy_stage.move_axis_absolute(
                axis,
                physical_target / 1000.0,
                speed_mm_s=speed,
                acceleration_mm_s2=acceleration,
                deceleration_mm_s2=deceleration,
                log_io=not fast_mapping,
            )
        else:
            self.xy_stage.move_absolute(
                physical_x / 1000.0,
                physical_y / 1000.0,
                speed_mm_s=speed,
                acceleration_mm_s2=acceleration,
                deceleration_mm_s2=deceleration,
                log_io=not fast_mapping,
            )

    def _move_xy_with_recovery(
        self,
        changed_axes: tuple[str, ...],
        physical_x: float,
        physical_y: float,
        distance_um: float,
        strict_checks: bool,
    ) -> None:
        """Execute one absolute XY target, retrying one transient COM failure."""
        last_error: Optional[Exception] = None
        fast_mapping = not strict_checks
        for attempt in range(2):
            try:
                self._issue_xy_move(
                    changed_axes,
                    physical_x,
                    physical_y,
                    fast_mapping,
                )
                self.xy_stage.wait_until_stopped(
                    self._mf_timeout(distance_um, fast_mapping),
                    cancelled=self._stop_event.is_set,
                    axes=changed_axes,
                    check_errors=strict_checks,
                )
                return
            except MultiFieldError as exc:
                last_error = exc
                text = str(exc).casefold()
                retryable = (
                    not self.xy_stage.is_connected
                    or "통신 오류" in text
                    or "응답이 없습니다" in text
                    or "직렬 포트" in text
                    or "연결되지 않았습니다" in text
                )
                if attempt > 0 or not retryable:
                    break
                if not self.xy_stage.is_connected:
                    if not self._recover_failed_transports("MF XY 이동"):
                        break
                else:
                    time.sleep(self.READ_RETRY_DELAY_S)
                print(
                    f"[Hybrid Stage] MF XY 일시 통신 오류 후 목표 재전송: {exc}"
                )

        message = self._describe_move_failure(
            last_error, changed_axes, physical_x, physical_y
        )
        self.last_error = message
        raise RuntimeError(message) from last_error

    def _describe_move_failure(
        self,
        error: Optional[Exception],
        changed_axes: tuple[str, ...],
        physical_x: float,
        physical_y: float,
    ) -> str:
        """Name the actual fault instead of blaming the serial link.

        A mechanical limit or a completion timeout is a motion failure; the
        cable is fine.  Reporting both as "이동 통신 실패" sent every one of
        these to the wrong diagnosis, so split them and attach the numbers
        needed to tell which axis ran out of travel.
        """
        text = str(error)
        transport_fault = (
            not self.xy_stage.is_connected
            or "통신 오류" in text
            or "직렬 포트" in text
            or "연결되지 않았습니다" in text
        )
        if transport_fault:
            return f"MF XY 이동 통신 실패: {error}; {self._transport_state_detail()}"

        try:
            measured_x, measured_y = self.xy_stage.read_position(timeout=0.5)
            measured = (
                f"실측 X={measured_x * 1000.0:.3f}, Y={measured_y * 1000.0:.3f} um"
            )
        except Exception:
            measured = f"실측 X={self.hard_x:.3f}, Y={self.hard_y:.3f} um (캐시)"

        axes = "/".join(changed_axes) if changed_axes else "없음"
        detail = (
            f"MF XY 이동 실패: {error} "
            f"[이동 축 {axes}, 목표 X={physical_x:.3f}, Y={physical_y:.3f} um, "
            f"{measured}]"
        )
        if "기계적 한계" in text:
            detail += (
                "\n축이 하드 스톱에 닿았습니다. 목표가 Carrier.L1010s의 실제 "
                "이동 범위를 벗어났는지, SET ZERO 오프셋이 원점을 범위 밖으로 "
                "밀어놓지 않았는지 확인하세요."
            )
        elif "대기 시간이 초과" in text:
            detail += (
                "\n한계 시간 안에 STAT:TARG가 1이 되지 않았습니다. 위 실측이 "
                "목표 근처라면 정정 지연이고, 멀다면 축이 도중에 막힌 것입니다."
            )
        return detail

    def move_to_logical(
        self,
        target_x: float,
        target_y: float,
        target_z: float,
        wait_ack: bool = False,
    ) -> None:
        tx = self._finite(target_x, "X 목표")
        ty = self._finite(target_y, "Y 목표")
        tz = self._finite(target_z, "Z 목표")

        with self.lock:
            self._require_connected()
            self._stop_event.clear()
            if wait_ack:
                # logical_* 는 명시적인 위치 조회가 있을 때만 갱신된다. 수동
                # 이동처럼 앞선 조회가 오래됐을 수 있는 경로에서는 그 값으로
                # 계산한 이동 거리가 실제와 크게 다를 수 있고, 그러면 아래에서
                # 만드는 대기 한계도 함께 틀어진다. 검증된 이동에서는 세 번의
                # 직렬 조회를 더 쓰더라도 실측에서 출발한다.
                try:
                    self.read_position()
                except Exception as exc:
                    print(
                        "[Hybrid Stage] 이동 전 위치 조회 실패, 캐시 좌표로 "
                        f"진행합니다: {exc}"
                    )
            physical_x, physical_y = self._physical_xy_um(tx, ty)
            changed_axes = tuple(
                axis
                for axis, target, current in (
                    ("X", tx, self.logical_x),
                    ("Y", ty, self.logical_y),
                )
                if abs(target - current) > self.POSITION_EPSILON_UM
            )
            z_changed = abs(tz - self.logical_z) > self.POSITION_EPSILON_UM
            max_xy_distance = max(abs(tx - self.logical_x), abs(ty - self.logical_y))
            z_distance = abs(tz - self.logical_z)

            if z_changed and not self._z_is_referenced():
                raise RuntimeError(
                    "Precibeo Z Reference가 설정되지 않아 이동할 수 없습니다. "
                    "제어 패널에서 'Find Reference (MF XY + Z)'를 먼저 실행하세요."
                )

            # Start Z and XY close together, then verify both independently.
            if z_changed:
                self._last_z_move_ack = self.z_stage.move_axis_to_logical(
                    "z", tz + self.offset_z, timeout=0.5
                )
            if changed_axes:
                self._move_xy_with_recovery(
                    changed_axes,
                    physical_x,
                    physical_y,
                    max_xy_distance,
                    # MappingWorker passes wait_ack=False. It still waits for
                    # two on-target reads, but omits redundant per-point error
                    # queries. Manual/Z-corrected moves retain strict checks.
                    strict_checks=bool(wait_ack),
                )
            if z_changed:
                z_timeout = max(
                    3.0,
                    min(180.0, z_distance / max(0.1, self.speed_um_s) * 3.0 + 2.0),
                )
                self._wait_z_target(tz, z_timeout)

            self.logical_x, self.logical_y, self.logical_z = tx, ty, tz
            self.hard_x = tx + self.offset_x
            self.hard_y = ty + self.offset_y
            self.hard_z = tz + self.offset_z

    def move_absolute(self, x: float, y: float, z: float) -> None:
        self.move_to_logical(x, y, z, wait_ack=True)

    def move_relative(self, dx: float, dy: float, dz: float) -> None:
        dx = self._finite(dx, "X 상대 이동")
        dy = self._finite(dy, "Y 상대 이동")
        dz = self._finite(dz, "Z 상대 이동")
        current_x, current_y, current_z = self.read_position()
        self.move_to_logical(
            current_x + dx,
            current_y + dy,
            current_z + dz,
            wait_ack=True,
        )

    def check_is_indexed(self) -> bool:
        if self.simulate:
            return True
        try:
            self._require_connected()
            return all(self._xy_reference_states()) and self._z_is_referenced()
        except Exception as exc:
            print(f"[Hybrid Stage] Reference 상태 확인 실패: {exc}")
            return False

    def find_index(self) -> None:
        """Start reference search only for axes that are not referenced."""
        with self.lock:
            self._require_connected()
            self._stop_event.clear()
            started = []
            for axis, channel, referenced in zip(
                ("X", "Y"),
                (1, 2),
                self._xy_reference_states(),
            ):
                if not referenced:
                    self.xy_stage.send_command(f"{channel}-MOVE:REF")
                    started.append(f"MF {axis}")
            if not self._z_is_referenced():
                self.z_stage.send_command("IN z", wait_for_ack=True)
                started.append("Precibeo Z")
            if started:
                print("[Hybrid Stage] 기준점 탐색 시작: " + ", ".join(started))
            else:
                print("[Hybrid Stage] 모든 축이 이미 Reference 완료 상태입니다.")

    def set_trigger_out(self, axis: str = "x", value: str = "0.0"):
        axis_name = str(axis).strip().lower()
        if axis_name == "z":
            return self.z_stage.set_trigger_out(axis="z", value=value)
        print(
            f"[Hybrid Stage] MF {axis_name.upper()}축은 Precibeo TO 트리거를 "
            "지원하지 않아 명령을 무시했습니다."
        )
        return ""

    def send_command(self, command: str, wait_for_ack: bool = True, timeout=None):
        """Allow raw Precibeo commands only when they do not address X/Y."""
        if re.search(r"(?:^|\s)[xy](?:[-+\d.]|\s|$)", str(command), re.IGNORECASE):
            raise MultiFieldError(
                "X/Y raw Precibeo 명령은 차단되었습니다. MF XY API를 사용하세요."
            )
        return self.z_stage.send_command(
            command,
            wait_for_ack=wait_for_ack,
            timeout=timeout,
        )

    def stop_motion(self) -> None:
        self._stop_event.set()
        errors = []
        if self.xy_stage.is_connected:
            try:
                self.xy_stage.stop()
            except Exception as exc:
                errors.append(f"MF XY: {exc}")
        if self.z_stage.is_connected:
            try:
                self.z_stage.send_command("SH z", wait_for_ack=False)
            except Exception as exc:
                errors.append(f"Precibeo Z: {exc}")
        if errors:
            raise RuntimeError(" / ".join(errors))


class MFMappingWorker(raman_app.MappingWorker):
    """Y 우선 단방향 XY 맵핑."""

    FAST_AXIS = 'y'
    UNIDIRECTIONAL = True


class MFZCorrectedMappingWorker(raman_app.ZCorrectedMappingWorker):
    """Z 보정 맵핑도 같은 기하를 쓴다."""

    FAST_AXIS = 'y'
    UNIDIRECTIONAL = True


# main.py의 뷰 위젯은 버튼을 누르는 시점에 모듈 전역에서 워커 클래스를 찾는다.
# 여기서 전역을 갈아끼우면 main.py를 건드리지 않고 이 앱에서만 스캔 기하가
# 바뀐다. Precibeo 전용 main.py는 기존 X 우선 ㄹ자 스캔을 그대로 쓴다.
raman_app.MappingWorker = MFMappingWorker
raman_app.ZCorrectedMappingWorker = MFZCorrectedMappingWorker


class HybridPositionReadWorker(raman_app.QThread):
    """Perform the three serial position queries away from the Qt GUI thread."""

    succeeded = raman_app.pyqtSignal(float, float, float)
    failed = raman_app.pyqtSignal(str)

    def __init__(self, stage: MFPrecibeoHybridStage) -> None:
        super().__init__()
        self.stage = stage

    def run(self) -> None:
        try:
            self.succeeded.emit(*self.stage.read_position())
        except Exception as exc:
            self.failed.emit(str(exc))


class ManualStageMoveWorker(raman_app.QThread):
    """Run control-panel GO/Jog commands without blocking the Qt GUI thread."""

    succeeded = raman_app.pyqtSignal()
    failed = raman_app.pyqtSignal(str)

    def __init__(self, stage: MFPrecibeoHybridStage, mode: str, values) -> None:
        super().__init__()
        self.stage = stage
        self.mode = str(mode)
        self.values = tuple(float(value) for value in values)

    def run(self) -> None:
        try:
            if self.mode == "absolute":
                self.stage.move_absolute(*self.values)
            elif self.mode == "relative":
                self.stage.move_relative(*self.values)
            else:
                raise ValueError(f"지원하지 않는 수동 이동 모드: {self.mode}")
            self.succeeded.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(raman_app.MainWindow):
    """Original Raman UI with a hybrid stage and MF-appropriate limits."""

    POSITION_POLL_INTERVAL_MS = 500

    def __init__(self, simulate_stage: bool = False) -> None:
        super().__init__()
        # The original stage object is not connected during construction, so it
        # is safe to replace it after all widgets have been created. Widgets and
        # workers access main_window.stage dynamically.
        self.stage = MFPrecibeoHybridStage(
            port="COM7",
            xy_port="COM3",
            simulate=simulate_stage,
        )
        self._manual_move_worker: Optional[ManualStageMoveWorker] = None
        self._position_read_worker: Optional[HybridPositionReadWorker] = None
        self._manual_auto_update_was_active = False
        self._connection_loss_notified = False
        self.setWindowTitle(
            "Raman Thermography Pro — MultiFields XY + Precibeo Z"
        )
        self._configure_hybrid_stage_ui()

    @staticmethod
    def _set_position_range(widgets) -> None:
        for widget in widgets:
            widget.setRange(
                MFPrecibeoHybridStage.MF_MIN_UM,
                MFPrecibeoHybridStage.MF_MAX_UM,
            )
            widget.setToolTip(
                "MultiFields Carrier.L1010s 물리 범위: -50,000~+50,000 um. "
                "SET ZERO 사용 시 실제 허용 논리 범위는 오프셋만큼 이동합니다."
            )

    @staticmethod
    def _set_step_range(widgets) -> None:
        for widget in widgets:
            widget.setRange(
                MFPrecibeoHybridStage.MF_MIN_STEP_UM,
                MFPrecibeoHybridStage.MF_MAX_UM - MFPrecibeoHybridStage.MF_MIN_UM,
            )

    def _configure_hybrid_stage_ui(self) -> None:
        control = self.control_panel
        if control.combo_com_port.findText("COM7") < 0:
            control.combo_com_port.addItem("COM7")
        control.combo_com_port.setCurrentText("COM7")
        control.combo_com_port.setToolTip(
            "이 포트는 Precibeo Z 전용입니다. MultiFields XY는 COM3에 고정됩니다."
        )
        control.btn_stage_connect.setText("MF XY + Precibeo Z 연결")
        control.btn_find_index.setText("Find Reference (MF XY + Z)")

        # A hybrid read is three serial transactions and can take hundreds of
        # milliseconds.  Keep it off the GUI thread and poll at a sustainable
        # 2 Hz instead of blocking the interface at the legacy 10 Hz setting.
        try:
            control.update_timer.timeout.disconnect(control.auto_update_indicator)
        except (TypeError, RuntimeError):
            pass
        control.update_timer.timeout.connect(self._request_async_position_update)
        control.update_timer.setInterval(self.POSITION_POLL_INTERVAL_MS)
        try:
            control.chk_auto_update.stateChanged.disconnect(control.toggle_auto_update)
        except (TypeError, RuntimeError):
            pass
        control.chk_auto_update.stateChanged.connect(self._toggle_hybrid_auto_update)
        control.chk_auto_update.setText("Auto Update (비동기 2 Hz)")

        for label in control.findChildren(raman_app.QLabel):
            if label.text() == "Stage Port:":
                label.setText("Precibeo Z Port:")
        for group in control.findChildren(raman_app.QGroupBox):
            if group.title() == "Piezo Stage Control":
                group.setTitle("Hybrid Stage — MultiFields XY / Precibeo Z")

        control.chk_hw_trigger.setChecked(False)
        control.chk_hw_trigger.setEnabled(False)
        control.chk_hw_trigger.setText("MF XY: 하드웨어 트리거 미지원 (스텝 맵핑 사용)")
        control.btn_trigger_test.setEnabled(False)
        control.btn_trigger_test.setToolTip(
            "기존 트리거 테스트는 Precibeo X축 전용이므로 MF XY에서는 사용할 수 없습니다."
        )

        # The original slots call blocking stage methods directly from the GUI
        # thread. Replace them with QThread-backed handlers for this hybrid app.
        try:
            control.btn_go.clicked.disconnect()
        except TypeError:
            pass
        control.btn_go.clicked.connect(self._start_go_move)

        try:
            control.btn_set_zero.clicked.disconnect()
        except TypeError:
            pass
        control.btn_set_zero.clicked.connect(self._set_hybrid_zero)

        jog_bindings = (
            (control.btn_x_plus, 1, 0, 0),
            (control.btn_x_minus, -1, 0, 0),
            (control.btn_y_plus, 0, 1, 0),
            (control.btn_y_minus, 0, -1, 0),
            (control.btn_z_plus, 0, 0, 1),
            (control.btn_z_minus, 0, 0, -1),
        )
        for button, dx, dy, dz in jog_bindings:
            try:
                button.pressed.disconnect()
            except TypeError:
                pass
            try:
                button.released.disconnect()
            except TypeError:
                pass
            button.pressed.connect(
                lambda _checked=False, x=dx, y=dy, z=dz: self._start_jog_move(
                    x, y, z
                )
            )
            button.released.connect(self._finish_jog_press)

        try:
            control.btn_stop.clicked.disconnect()
        except TypeError:
            pass
        control.btn_stop.clicked.connect(self._stop_manual_motion)

        self._manual_motion_widgets = [
            control.btn_go,
            control.input_go_x,
            control.input_go_y,
            control.input_go_z,
            control.radio_go_abs,
            control.radio_go_rel,
            control.btn_x_plus,
            control.btn_x_minus,
            control.btn_y_plus,
            control.btn_y_minus,
            control.btn_z_plus,
            control.btn_z_minus,
            control.btn_set_zero,
            control.btn_refresh,
            control.btn_stage_connect,
            control.btn_find_index,
        ]

        self._set_position_range((control.input_go_x, control.input_go_y))
        control.spin_speed.setRange(0.1, MFPrecibeoHybridStage.MF_MAX_SPEED_UM_S)
        control.spin_speed.setValue(1000.0)
        control.spin_speed.setToolTip(
            "수동 이동 및 Precibeo Z 속도입니다. 일반 XY 맵핑(wait_ack=False)은 "
            "MF 전용 고속 프로파일 9 mm/s, 300/300 mm/s²를 자동 사용합니다."
        )
        control.spin_step.setRange(
            MFPrecibeoHybridStage.MF_MIN_STEP_UM,
            MFPrecibeoHybridStage.MF_MAX_UM - MFPrecibeoHybridStage.MF_MIN_UM,
        )

        mapping = self.mapping_view
        self._set_position_range(
            (mapping.x_start, mapping.x_end, mapping.y_start, mapping.y_end)
        )
        self._set_step_range((mapping.x_step, mapping.y_step))

        homoepi = self.homoepi_view
        self._set_position_range(
            (
                homoepi.sp_x_start,
                homoepi.sp_x_end,
                homoepi.sp_y_start,
                homoepi.sp_y_end,
            )
        )
        self._set_step_range((homoepi.sp_x_step, homoepi.sp_y_step))

        zcorr = self.zcorr_mapping_view
        self._set_position_range(
            (zcorr.x_start, zcorr.x_end, zcorr.y_start, zcorr.y_end)
        )
        self._set_step_range((zcorr.x_step, zcorr.y_step))
        self._set_position_range(tuple(zcorr.pt_x) + tuple(zcorr.pt_y))

    def _set_manual_motion_running(self, running: bool) -> None:
        for widget in self._manual_motion_widgets:
            widget.setEnabled(not running)
        # STOP must remain available while a background motion is active.
        self.control_panel.btn_stop.setEnabled(True)

    def _toggle_hybrid_auto_update(self, state: int) -> None:
        if state == raman_app.Qt.CheckState.Checked.value:
            self.control_panel.update_timer.start(self.POSITION_POLL_INTERVAL_MS)
        else:
            self.control_panel.update_timer.stop()

    def pause_stage_position_polling(self) -> None:
        """Stop and drain an in-flight idle poll before a mapping worker starts."""
        self.control_panel.update_timer.stop()
        worker = self._position_read_worker
        if worker is not None and worker.isRunning():
            worker.requestInterruption()
            if not worker.wait(3000):
                print(
                    "[Hybrid Stage] 맵핑 시작 전 자동 위치 조회 스레드 종료 대기 초과"
                )

    def _request_async_position_update(self) -> None:
        timer = self.control_panel.update_timer
        if timer.interval() != self.POSITION_POLL_INTERVAL_MS:
            # Some inherited mapping cleanup paths restart this timer with the
            # legacy 100 ms interval.  Normalize it on the first tick.
            timer.setInterval(self.POSITION_POLL_INTERVAL_MS)
        if not self.stage.is_connected:
            return
        worker = self._position_read_worker
        if worker is not None and worker.isRunning():
            return
        worker = HybridPositionReadWorker(self.stage)
        self._position_read_worker = worker
        worker.succeeded.connect(self._apply_async_position)
        worker.failed.connect(self._async_position_failed)
        worker.finished.connect(self._async_position_finished)
        worker.start()

    def _apply_async_position(self, log_x: float, log_y: float, log_z: float) -> None:
        control = self.control_panel
        if control.chk_absolute.isChecked():
            control.lbl_x.setText(f"X: {self.stage.hard_x:.3f} µm (Abs)")
            control.lbl_y.setText(f"Y: {self.stage.hard_y:.3f} µm (Abs)")
            control.lbl_z.setText(f"Z: {self.stage.hard_z:.3f} µm (Abs)")
        else:
            control.lbl_x.setText(f"X: {log_x:.3f} µm")
            control.lbl_y.setText(f"Y: {log_y:.3f} µm")
            control.lbl_z.setText(f"Z: {log_z:.3f} µm")
        self._connection_loss_notified = False

    def _async_position_failed(self, message: str) -> None:
        print(f"[Hybrid Stage] 자동 위치 조회 오류: {message}")
        self.control_panel.lbl_x.setToolTip(message)
        if self.stage.is_connected or self._connection_loss_notified:
            return
        self._connection_loss_notified = True
        self.control_panel.update_timer.stop()
        self.control_panel.btn_stage_connect.setText("MF XY + Precibeo Z 연결")
        self.control_panel.btn_find_index.setEnabled(False)
        raman_app.QMessageBox.warning(
            self,
            "피에조 연결 끊김",
            f"{self.stage.last_error or message}\n\n"
            "두 컨트롤러의 연결을 닫았습니다. 케이블과 다른 프로그램의 COM 포트 "
            "점유 여부를 확인한 뒤 다시 연결하세요.",
        )

    def _async_position_finished(self) -> None:
        worker = self._position_read_worker
        if worker is not None:
            worker.deleteLater()
        self._position_read_worker = None

    def _start_manual_worker(self, mode: str, values) -> None:
        if not self.stage.is_connected:
            raman_app.QMessageBox.warning(
                self,
                "스테이지 연결 필요",
                "MF XY와 Precibeo Z를 먼저 연결하세요.",
            )
            return
        if self._manual_move_worker is not None and self._manual_move_worker.isRunning():
            return

        timer = self.control_panel.update_timer
        self._manual_auto_update_was_active = timer.isActive()
        if self._manual_auto_update_was_active:
            timer.stop()

        self._manual_move_worker = ManualStageMoveWorker(self.stage, mode, values)
        self._manual_move_worker.succeeded.connect(self._manual_move_succeeded)
        self._manual_move_worker.failed.connect(self._manual_move_failed)
        self._manual_move_worker.finished.connect(self._manual_move_finished)
        self._set_manual_motion_running(True)
        self._manual_move_worker.start()

    def _start_go_move(self) -> None:
        control = self.control_panel
        values = (
            control.input_go_x.value(),
            control.input_go_y.value(),
            control.input_go_z.value(),
        )
        mode = "absolute" if control.radio_go_abs.isChecked() else "relative"
        self._start_manual_worker(mode, values)

    def _set_hybrid_zero(self) -> None:
        if not self.stage.is_connected:
            return
        if not self.stage.check_is_indexed():
            raman_app.QMessageBox.warning(
                self,
                "Reference 필요",
                "Reference가 완료되지 않은 축이 있어 SET ZERO를 적용하지 않았습니다.\n"
                "먼저 'Find Reference (MF XY + Z)'를 실행하고 모든 축이 멈춘 뒤 "
                "SET ZERO를 다시 누르세요.",
            )
            return
        timer = self.control_panel.update_timer
        restart_timer = timer.isActive()
        if restart_timer:
            timer.stop()
        try:
            self.stage.set_zero()
            self.control_panel._update_ui_labels()
        except Exception as exc:
            raman_app.QMessageBox.critical(self, "SET ZERO 실패", str(exc))
        finally:
            if restart_timer and self.control_panel.chk_auto_update.isChecked():
                timer.start(self.POSITION_POLL_INTERVAL_MS)

    def _start_jog_move(self, dx: int, dy: int, dz: int) -> None:
        control = self.control_panel
        distance = control.spin_step.value()
        if control.radio_jog_cont.isChecked():
            distance = 10_000.0
        self._start_manual_worker(
            "relative",
            (dx * distance, dy * distance, dz * distance),
        )

    def _finish_jog_press(self) -> None:
        if self.control_panel.radio_jog_cont.isChecked():
            self._stop_manual_motion()

    def _stop_manual_motion(self) -> None:
        worker = self._manual_move_worker
        if worker is not None and worker.isRunning():
            worker.requestInterruption()
        try:
            self.stage.stop_motion()
        except Exception as exc:
            raman_app.QMessageBox.critical(self, "스테이지 정지 실패", str(exc))

    def _manual_move_succeeded(self) -> None:
        try:
            self.control_panel._update_ui_labels()
        except Exception as exc:
            print(f"[Hybrid Stage] 이동 후 위치 갱신 실패: {exc}")

    def _manual_move_failed(self, message: str) -> None:
        if "사용자에 의해 중단" in message or "취소" in message:
            self.control_panel.lbl_x.setToolTip(message)
            return
        raman_app.QMessageBox.critical(self, "스테이지 이동 실패", message)

    def _manual_move_finished(self) -> None:
        self._set_manual_motion_running(False)
        if (
            self._manual_auto_update_was_active
            and self.control_panel.chk_auto_update.isChecked()
        ):
            self.control_panel.update_timer.start(self.POSITION_POLL_INTERVAL_MS)
        worker = self._manual_move_worker
        if worker is not None:
            worker.deleteLater()
        self._manual_move_worker = None

    def toggle_stage(self) -> None:
        control = self.control_panel
        if not self.stage.is_connected:
            selected_port = control.combo_com_port.currentText()
            if self.stage.connect(port_name=selected_port):
                self._connection_loss_notified = False
                control.btn_stage_connect.setText("MF XY + Precibeo Z 연결 해제")
                control.btn_stage_connect.setToolTip(
                    f"MF XY={self.stage.xy_port}, Precibeo Z={self.stage.port}"
                )
                control.btn_find_index.setEnabled(True)
                index = control.combo_com_port.findText(self.stage.port)
                if index < 0:
                    control.combo_com_port.addItem(self.stage.port)
                    index = control.combo_com_port.findText(self.stage.port)
                control.combo_com_port.setCurrentIndex(index)
                control.apply_speed()
                if not self.stage.check_is_indexed():
                    reply = raman_app.QMessageBox.question(
                        self,
                        "Hardware Reference Not Found",
                        "Reference가 완료되지 않은 축이 있습니다. 정확한 이동과 맵핑을 "
                        "위해 지금 Find Reference를 실행하시겠습니까?",
                        raman_app.QMessageBox.StandardButton.Yes
                        | raman_app.QMessageBox.StandardButton.No,
                    )
                    if reply == raman_app.QMessageBox.StandardButton.Yes:
                        self.run_find_index()
            else:
                control.btn_stage_connect.setToolTip(self.stage.last_error)
                raman_app.QMessageBox.warning(
                    self,
                    "피에조 연결 실패",
                    self.stage.last_error or f"{selected_port} 연결 실패",
                )
        else:
            control.update_timer.stop()
            self.stage.disconnect()
            control.btn_stage_connect.setText("MF XY + Precibeo Z 연결")
            control.btn_find_index.setEnabled(False)
            if control.chk_auto_update.isChecked():
                control.update_timer.start(self.POSITION_POLL_INTERVAL_MS)

    def run_find_index(self) -> None:
        if not self.stage.is_connected:
            return
        answer = raman_app.QMessageBox.warning(
            self,
            "MF XY + Precibeo Z 기준점 탐색",
            "Reference가 완료되지 않은 축만 기계적 기준점을 찾습니다. "
            "MultiFields X/Y가 미설정이면 최대 100 mm 범위에서 움직일 수 있고, "
            "현재 상태에서는 Precibeo Z가 대상입니다.\n\n스테이지 이동 공간과 "
            "케이블을 확인했습니까?",
            raman_app.QMessageBox.StandardButton.Yes
            | raman_app.QMessageBox.StandardButton.No,
            raman_app.QMessageBox.StandardButton.No,
        )
        if answer != raman_app.QMessageBox.StandardButton.Yes:
            return
        super().run_find_index()
        if self.control_panel.update_timer.isActive():
            self.control_panel.update_timer.setInterval(self.POSITION_POLL_INTERVAL_MS)

    def closeEvent(self, event) -> None:
        super().closeEvent(event)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Raman mapping with MultiFields XY and Precibeo Z"
    )
    parser.add_argument(
        "--simulate-stage",
        action="store_true",
        help="simulate both the MultiFields XY and Precibeo Z stage",
    )
    args = parser.parse_args()

    app = raman_app.QApplication(sys.argv[:1])
    window = MainWindow(simulate_stage=args.simulate_stage)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
