"""MultiFields Carrier.L1010s.XY / MCM-Newton.MS2 test controller.

Hardware confirmed on 2026-08-21::

    USB port     COM3 (CH343, VID:PID 1A86:55D3)
    ControllerPN MCM-Newton.MS2
    ControllerSN MCM2604017
    Firmware     V1.5.1

The MS2 exposes both axes through one serial port. Channel-addressed queries
return one axis at a time, for example::

    1-SENS:POS?  -> 1-SENS:POS 0.003320
    2-STAT:ERR?  -> 2-STAT:ERR 0

The channel mapping and command framing were confirmed from the supplied
MultiFields Python Serial SDK v1.1.1 and from the connected hardware::

    channel 1  Carrier.L1010s-X
    channel 2  Carrier.L1010s-Y

Each axis must therefore be addressed as ``1-...`` or ``2-...``.  For a
synchronised XY move, both ``PAR:CLOS`` targets are configured first and the
SDK's multi-channel start frame ``1-MOVE:CLOS;2-MOVE:CLOS`` is then sent.
Finding the hardware reference can traverse a large part of the 100 x 100 mm
travel, so it is never started automatically.

Run::

    python Piezo_controller_MF.py
    python Piezo_controller_MF.py --simulate
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import serial
import serial.tools.list_ports
from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)


NUMBER_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

ERROR_DESCRIPTIONS = {
    0: "오류 없음",
    255: "알 수 없는 명령",
    254: "기계적 한계",
    253: "정밀 조정 실패",
    252: "기준점 탐색 실패",
}


class MultiFieldError(RuntimeError):
    """Communication, protocol, or motion failure."""


def _finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} 값은 유한한 숫자여야 합니다.")
    return value


@dataclass(frozen=True)
class SoftwareLimits:
    enabled: bool
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def __post_init__(self) -> None:
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("소프트웨어 최소 한계는 최대 한계보다 작아야 합니다.")

    def check(self, x_mm: float, y_mm: float) -> None:
        if not self.enabled:
            return
        if not self.x_min <= x_mm <= self.x_max:
            raise MultiFieldError(
                f"X 목표 {x_mm:.6f} mm가 소프트웨어 한계 "
                f"[{self.x_min:.6f}, {self.x_max:.6f}] mm 밖입니다."
            )
        if not self.y_min <= y_mm <= self.y_max:
            raise MultiFieldError(
                f"Y 목표 {y_mm:.6f} mm가 소프트웨어 한계 "
                f"[{self.y_min:.6f}, {self.y_max:.6f}] mm 밖입니다."
            )


class MCMNewtonMS2Controller:
    """One serial connection controlling channel 1 (X) and channel 2 (Y)."""

    BAUDRATE = 115200
    EXPECTED_MODEL = "MCM-Newton.MS2"
    AXIS_CHANNELS = {"X": 1, "Y": 2}
    EXPECTED_POSITIONERS = {
        "X": "Carrier.L1010s-X",
        "Y": "Carrier.L1010s-Y",
    }
    # Carrier.L1010s.XY (standard/atmosphere) is specified for up to 10 mm/s.
    # Use 90% of that limit for mapping.  The manufacturer does not publish an
    # acceleration limit; 300 mm/s² is derived from the published 2 N push
    # force and a deliberately conservative 6 kg moving mass (4 kg maximum
    # payload + the full 2 kg stage), with about 10% force margin.
    MAX_SPEED_MM_S = 10.0
    # 10 mm/s는 무부하 표준형 사양값이다. 실측에서는 5 mm/s부터 254(기계적
    # 한계)와 이동 완료 대기 초과가 잦고 1 mm/s에서는 거의 없었다. 기본값은
    # 그 관측을 반영해 보수적으로 잡는다. 가감속도 역시 슬립을 줄이는 쪽으로
    # 낮췄다 -- 어차피 짧은 구간에서는 최고 속도에 도달하지도 않는다.
    DEFAULT_SPEED_MM_S = 2.0
    DEFAULT_ACCELERATION_MM_S2 = 100.0
    DEFAULT_DECELERATION_MM_S2 = 100.0
    # Ceiling for a single-line reply.  readline() returns the moment the
    # terminating LF arrives, so raising this does not slow a healthy reply.
    # It only stops a reply delayed by USB scheduling from being reported as
    # "no response".  The supplied SDK allows 30 ms for the first byte and a
    # further 30 ms for the rest of the line, so 30 ms for the whole line was
    # stricter than the vendor's own transport.
    # A reply that lands after this window is still sitting in the driver
    # buffer when the next frame is written, so every later query reads one
    # answer behind until _query_channel_value resynchronises.  Under mapping
    # load those resyncs cascade into "위치 조회 실패" and eventually close both
    # ports, so the ceiling is generous: readline() still returns on LF, and a
    # healthy reply never pays for it.
    SHORT_QUERY_TIMEOUT_S = 0.600
    # 벤더 SDK가 명령 처리 간격으로 요구하는 값. 이보다 촘촘히 쿼리를 던지면
    # 컨트롤러 UART가 밀려 응답이 자기 읽기 창보다 늦게 도착하고, 그러면 그
    # 뒤의 모든 쿼리가 한 칸 밀린 답을 읽는다(_query_channel_value가 재동기화로
    # 걷어내지만, 맵핑 부하에서는 그 재동기화가 "위치 조회 실패"로 번져 결국
    # 양쪽 포트를 닫는다). 그래서 폴링도 이 간격 아래로 내려가지 않는다.
    COMMAND_INTERVAL_S = 0.030
    # STAT:TARG 폴링 간격. readline()이 LF에서 즉시 반환하므로 간격을 늘려도
    # 도착 판정이 늦어지는 폭은 최대 이 값 하나뿐이고, USB 트랜잭션 수는
    # 간격에 반비례해 줄어든다.
    TARGET_POLL_INTERVAL_S = 0.030
    # STAT:ERR 확인 간격. 폴링 횟수 기준(매 5회)으로 묻던 것을 시간 기준으로
    # 바꿨다. 기계적 한계(254)처럼 이동이 끝나지 않는 고장은 여전히 0.5초 안에
    # 잡히지만, 정상 이동에서 오가는 조회 수는 크게 줄어든다.
    ERROR_CHECK_INTERVAL_S = 0.5
    # Fine positioning closed loop (MODE:FIN) and stop mode (MODE:STOP).
    # With MODE:FIN off the stick-slip drive stops on the nearest coarse step
    # and still reports STAT:TARG 1, so an absolute move can settle several
    # micrometres past its target and no absolute retry removes that residual.
    # That is what made row starts fail with "N행 X축 시작점 미도달" once the
    # caller verified arrival against a sub-micrometre window.  Turn it on so
    # the controller pulls in the last step itself; the extra settling time per
    # move is the price of a target that is actually reached.
    # Set to None to leave the controller's persisted setting alone.
    FINE_MODE_ON_CONNECT: Optional[bool] = True
    HOLD_VOLTAGE_ON_CONNECT: Optional[bool] = None
    # Speed for the small relative corrections issued through MOVE:JOG.
    JOG_SPEED_MM_S = 0.2

    def __init__(
        self,
        simulate: bool = False,
        logger: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.simulate = simulate
        self.logger = logger
        self.port: Optional[str] = None
        self.serial_conn: Optional[serial.Serial] = None
        self.is_connected = False
        self.last_error = ""
        self.device_info = ""
        self.channel_info: dict[str, str] = {}
        # Travel limits in mm as reported by each positioner, when it answers.
        self.travel_range: dict[str, tuple[float, float]] = {}
        # Reported MODE:FIN / MODE:STOP state per axis, filled in at connect.
        self.mode_info: dict[str, dict[str, Optional[int]]] = {}
        self.resync_count = 0
        self.lock = threading.RLock()
        self._sim_position = [0.0, 0.0]
        self._sim_target = [False, False]
        self._sim_clos_target = [0.0, 0.0]

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger(message)

    def connect(self, port: str = "COM3") -> str:
        port = str(port).strip()
        if not port:
            raise MultiFieldError("COM 포트를 선택하세요.")

        with self.lock:
            if self.is_connected:
                self.disconnect()
            self.port = port

            if self.simulate:
                self.is_connected = True
                self.device_info = self._simulate_command("HARD:IDN?")
                # Run the same range/mode handshake as the hardware path so
                # that --simulate-stage exercises it too.
                self._identify_travel_range()
                self._configure_motion_modes()
                self._log(f"시뮬레이션 연결: {port}")
                return self.device_info

            try:
                self.serial_conn = serial.Serial(
                    port=port,
                    baudrate=self.BAUDRATE,
                    bytesize=serial.EIGHTBITS,
                    parity=serial.PARITY_NONE,
                    stopbits=serial.STOPBITS_ONE,
                    timeout=0.05,
                    write_timeout=0.5,
                )
                time.sleep(0.20)
                self.serial_conn.reset_input_buffer()
                self.is_connected = True
                self.device_info = self.query("HARD:IDN?", timeout=1.5)
                model = self.device_fields().get("ControllerPN", "")
                if model.casefold() != self.EXPECTED_MODEL.casefold():
                    raise MultiFieldError(
                        f"{self.EXPECTED_MODEL}가 아닙니다. 응답 모델: {model or 'unknown'}"
                    )
                self._identify_xy_channels()
                self._identify_travel_range()
                self._configure_motion_modes()
                self.last_error = ""
                self._log(f"{port} 연결 확인: {self.identity_summary()}")
                self._log("채널 확인: CH1=Carrier.L1010s-X / CH2=Carrier.L1010s-Y")
                return self.device_info
            except Exception as exc:
                self._close_serial()
                self.is_connected = False
                self.last_error = str(exc)
                if isinstance(exc, MultiFieldError):
                    raise
                raise MultiFieldError(f"{port} 연결 실패: {exc}") from exc

    def _close_serial(self) -> None:
        conn = self.serial_conn
        self.serial_conn = None
        if conn is not None:
            try:
                if conn.is_open:
                    conn.close()
            except Exception:
                pass

    def disconnect(self) -> None:
        with self.lock:
            old_port = self.port
            self._close_serial()
            self.is_connected = False
            self.device_info = ""
            self.channel_info.clear()
            if old_port:
                self._log(f"연결 해제: {old_port}")

    def _require_connected(self) -> None:
        if not self.is_connected:
            raise MultiFieldError("MCM-Newton.MS2가 연결되지 않았습니다.")

    def send_command(
        self,
        command: str,
        *,
        expect_response: bool = False,
        timeout: float = 0.8,
        log_io: bool = True,
    ) -> str:
        command = str(command).strip()
        if not command or "\r" in command or "\n" in command:
            raise ValueError("명령은 줄바꿈이 없는 한 줄이어야 합니다.")

        with self.lock:
            self._require_connected()
            if log_io:
                self._log(f"> {command}")

            if self.simulate:
                response = self._simulate_command(command)
            else:
                conn = self.serial_conn
                if conn is None or not conn.is_open:
                    self.is_connected = False
                    raise MultiFieldError("직렬 포트가 닫혀 있습니다.")
                try:
                    # 예전에는 매 프레임마다 reset_input_buffer()를 불렀다.
                    # Windows에서 이것은 PURGE_RXABORT를 포함한 PurgeComm이고,
                    # 초당 수백 번 호출하는 것이 CH343 드라이버에 가장 가혹한
                    # 패턴이다. 정상 상태에서는 버퍼가 비어 있어 지울 것도 없으니
                    # in_waiting(ClearCommError, 훨씬 가벼움)으로 먼저 확인하고,
                    # 실제로 남은 바이트가 있을 때만 지운다. 늦게 도착한 답이
                    # 남아 있는 경우의 보호는 그대로 유지된다.
                    if conn.in_waiting:
                        conn.reset_input_buffer()
                    # The supplied SDK writes each frame without CR/LF.
                    conn.write(command.encode("ascii"))
                    conn.flush()
                    response = (
                        self._read_response(
                            conn,
                            timeout,
                            multiline="HARD:IDN?" in command.upper(),
                        )
                        if expect_response
                        else ""
                    )
                    if not expect_response:
                        # Match the SDK's commandSet processing interval.
                        time.sleep(self.COMMAND_INTERVAL_S)
                except (serial.SerialException, OSError) as exc:
                    # A Windows USB/COM removal or driver error leaves the
                    # Serial object present but unusable.  Do not keep
                    # advertising that dead transport as connected.
                    failed_port = self.port
                    self._close_serial()
                    self.is_connected = False
                    message = f"{failed_port} 통신 오류: {exc}"
                    self.last_error = message
                    self._log(message)
                    raise MultiFieldError(message) from exc

            if log_io and response:
                shown = response.replace("\r", " ").replace("\n", " | ")
                self._log(f"< {shown}")
            self.last_error = ""
            return response

    @classmethod
    def _read_response(
        cls,
        conn: serial.Serial,
        timeout: float,
        *,
        multiline: bool = False,
    ) -> str:
        # All frequently polled status/position replies are one newline-ended
        # line, and readline() returns immediately on LF.  The caller's timeout
        # is therefore only an upper bound on how long a *late* reply is still
        # accepted; it costs nothing when the controller answers promptly.
        if not multiline:
            previous_timeout = conn.timeout
            conn.timeout = min(
                cls.SHORT_QUERY_TIMEOUT_S,
                max(0.02, float(timeout)),
            )
            try:
                data = conn.readline()
            finally:
                conn.timeout = previous_timeout
            return data.decode("ascii", errors="replace").strip("\x00\r\n ")

        # HARD:IDN? is the exceptional multi-line response.  Keep a quiet-gap
        # collector for connection-time identification, where latency is not
        # part of the per-point mapping budget.
        deadline = time.monotonic() + max(0.05, float(timeout))
        quiet_deadline: Optional[float] = None
        data = bytearray()
        while time.monotonic() < deadline:
            waiting = conn.in_waiting
            if waiting:
                data.extend(conn.read(waiting))
                quiet_deadline = time.monotonic() + 0.06
                continue
            if data and quiet_deadline is not None and time.monotonic() >= quiet_deadline:
                break
            time.sleep(0.005)
        return data.decode("ascii", errors="replace").strip("\x00\r\n ")

    def query(self, command: str, timeout: float = 0.8, log_io: bool = True) -> str:
        if not command.endswith("?"):
            raise ValueError("조회 명령은 '?'로 끝나야 합니다.")
        response = self.send_command(
            command,
            expect_response=True,
            timeout=timeout,
            log_io=log_io,
        )
        if not response:
            self.last_error = f"{command} 응답이 없습니다."
            raise MultiFieldError(self.last_error)
        return response

    def device_fields(self) -> dict[str, str]:
        fields: dict[str, str] = {}
        for part in re.split(r"[;\r\n]+", self.device_info):
            key, separator, value = part.partition(":")
            if separator:
                fields[key.strip()] = value.strip()
        return fields

    def identity_summary(self) -> str:
        fields = self.device_fields()
        return " / ".join(
            filter(
                None,
                (
                    fields.get("ControllerPN"),
                    fields.get("ControllerSN"),
                    fields.get("CPU Version"),
                ),
            )
        )

    @staticmethod
    def _fields_from_response(response: str) -> dict[str, str]:
        fields: dict[str, str] = {}
        for part in re.split(r"[;\r\n]+", response):
            key, separator, value = part.partition(":")
            if separator:
                fields[key.strip()] = value.strip()
        return fields

    def _identify_xy_channels(self) -> None:
        """Verify the fixed X/Y wiring reported by each subordinate channel."""
        self.channel_info.clear()
        for axis, channel in self.AXIS_CHANNELS.items():
            response = self.query(f"{channel}-HARD:IDN?", timeout=1.5)
            fields = self._fields_from_response(response)
            positioner = fields.get("PositionerPN", "")
            expected = self.EXPECTED_POSITIONERS[axis]
            if positioner.casefold() != expected.casefold():
                raise MultiFieldError(
                    f"채널 {channel}이 {axis}축이 아닙니다. "
                    f"예상 PositionerPN={expected}, 응답={positioner or 'unknown'}"
                )
            self.channel_info[axis] = response

    @classmethod
    def _channel_for_axis(cls, axis: str) -> int:
        name = str(axis).strip().upper()
        try:
            return cls.AXIS_CHANNELS[name]
        except KeyError as exc:
            raise ValueError("axis는 'X' 또는 'Y'여야 합니다.") from exc

    @staticmethod
    def _parse_channel_value(
        response: str,
        channel: int,
        response_name: str,
        cast=float,
    ):
        match = re.search(
            rf"{int(channel)}-{re.escape(response_name)}\s+({NUMBER_RE})",
            response,
            flags=re.IGNORECASE,
        )
        if not match:
            raise MultiFieldError(
                f"채널 {channel} {response_name} 응답을 해석할 수 없습니다: "
                f"{response!r}"
            )
        return cast(match.group(1))

    def _query_channel_value(
        self,
        channel: int,
        command: str,
        response_name: str,
        cast=float,
        *,
        timeout: float = 0.35,
        log_io: bool = False,
    ):
        # A reply that arrives after its own read window has expired is still
        # sitting in the driver buffer when the next query is written, so the
        # following query reads the previous answer and every later one stays
        # one reply behind.  Detect that from the channel/name mismatch, drop
        # the stale bytes, and ask once more.  Queries are reads, so retrying
        # is free of side effects.
        last_error: Optional[MultiFieldError] = None
        for attempt in range(2):
            try:
                response = self.query(
                    f"{channel}-{command}?",
                    timeout=timeout,
                    log_io=log_io,
                )
                return self._parse_channel_value(
                    response, channel, response_name, cast
                )
            except MultiFieldError as exc:
                last_error = exc
                if attempt or not self.is_connected:
                    break
                self._resynchronise(f"CH{channel} {response_name}")
        raise last_error

    def _resynchronise(self, context: str) -> None:
        """Drop a stale reply so the next query reads its own answer."""
        if self.simulate:
            return
        with self.lock:
            conn = self.serial_conn
            if conn is None or not conn.is_open:
                return
            try:
                conn.reset_input_buffer()
            except (serial.SerialException, OSError):
                return
        self.resync_count += 1
        self._log(f"{context}: 응답 재동기화 (누적 {self.resync_count}회)")

    def _mode_state(self, channel: int, command: str) -> Optional[int]:
        """Read one MODE: value, returning None when it cannot be read."""
        try:
            response = self.query(
                f"{channel}-{command}?", timeout=0.5, log_io=False
            )
        except MultiFieldError as exc:
            self._log(f"CH{channel} {command}? 조회 실패: {exc}")
            return None
        match = re.search(
            rf"{re.escape(command)}\s+(\d+)", response, flags=re.IGNORECASE
        )
        if not match:
            self._log(f"CH{channel} {command}? 응답 해석 실패: {response!r}")
            return None
        return int(match.group(1))

    def _identify_travel_range(self) -> None:
        """Record the travel each positioner reports, when it reports one.

        A target past the mechanical end of travel is accepted by the
        controller and then fails mid-move with error 254, so the only way to
        reject it up front is to know the real range.  PAR:RANG is not part of
        the vendor GUI's own command set, so treat a missing or unparseable
        answer as "unknown" and leave the caller's configured limits alone.
        """
        self.travel_range.clear()
        for axis, channel in self.AXIS_CHANNELS.items():
            try:
                response = self.query(
                    f"{channel}-PAR:RANG?", timeout=0.5, log_io=False
                )
            except MultiFieldError as exc:
                self._log(
                    f"CH{channel}({axis}) 이동 범위 조회 실패, 설정값을 사용합니다: {exc}"
                )
                continue
            match = re.search(
                rf"{channel}-PAR:RANG\s+({NUMBER_RE})\s*,\s*({NUMBER_RE})",
                response,
                flags=re.IGNORECASE,
            )
            if not match:
                self._log(
                    f"CH{channel}({axis}) 이동 범위 응답 해석 실패, "
                    f"설정값을 사용합니다: {response!r}"
                )
                continue
            low = float(match.group(1))
            high = float(match.group(2))
            if low >= high:
                self._log(
                    f"CH{channel}({axis}) 이동 범위가 뒤집혀 있어 무시합니다: "
                    f"{low}, {high}"
                )
                continue
            self.travel_range[axis] = (low, high)
            self._log(
                f"CH{channel}({axis}) 이동 범위: "
                f"{low * 1000.0:.0f} ~ {high * 1000.0:.0f} um"
            )
        if not self.travel_range:
            self._log(
                "이동 범위를 보고하는 축이 없습니다. 목표가 실제 스트로크를 "
                "넘으면 이동 도중 254(기계적 한계)로 실패합니다."
            )

    def _configure_motion_modes(self) -> None:
        """Report -- and only optionally change -- the positioning modes.

        MODE:FIN off makes the axis stop on the nearest coarse stick-slip step,
        which can leave a residual of several hundred nanometres while
        STAT:TARG still reads 1.  Forcing it on costs settling time per move,
        so the default is to record the state and let the caller decide.
        """
        self.mode_info.clear()
        for axis, channel in self.AXIS_CHANNELS.items():
            if self.FINE_MODE_ON_CONNECT is not None:
                self.send_command(
                    f"{channel}-MODE:FIN {int(bool(self.FINE_MODE_ON_CONNECT))}"
                )
            if self.HOLD_VOLTAGE_ON_CONNECT is not None:
                self.send_command(
                    f"{channel}-MODE:STOP "
                    f"{0 if self.HOLD_VOLTAGE_ON_CONNECT else 1}"
                )
            fine = self._mode_state(channel, "MODE:FIN")
            stop = self._mode_state(channel, "MODE:STOP")
            self.mode_info[axis] = {"fine": fine, "stop": stop}
            fine_text = (
                "알 수 없음" if fine is None
                else "ON" if fine
                else "OFF — 거친 스텝에서 정지하므로 목표를 지나칠 수 있습니다"
            )
            stop_text = (
                "알 수 없음" if stop is None
                else "HoldVoltage" if stop == 0
                else "GND"
            )
            self._log(
                f"CH{channel}({axis}) 정밀조정 MODE:FIN={fine_text} / "
                f"정지 모드 MODE:STOP={stop_text}"
            )

    def nudge_axis(
        self,
        axis: str,
        delta_mm: float,
        speed_mm_s: Optional[float] = None,
        *,
        log_io: bool = True,
    ) -> None:
        """Move one axis by a relative step measured from its current position.

        Re-sending the same absolute MOVE:CLOS target does nothing once the
        controller considers itself on target, so an absolute retry cannot
        remove a residual.  MOVE:JOG is measured from the encoder position and
        therefore still moves.  The SDK demonstrates jog intervals down to 5 nm.
        """
        channel = self._channel_for_axis(axis)
        delta = _finite(delta_mm, "보정 거리")
        speed = _finite(
            self.JOG_SPEED_MM_S if speed_mm_s is None else speed_mm_s,
            "속도",
        )
        if speed <= 0.0:
            raise ValueError("속도는 0보다 커야 합니다.")
        if speed > self.MAX_SPEED_MM_S:
            raise ValueError(
                f"Carrier.L1010s.XY 표준형 최대 속도는 {self.MAX_SPEED_MM_S:g} mm/s입니다."
            )
        # n-MOVE:JOG <interval>,<jog mode>,<speed>;  jog mode 0 = FromPosition.
        self.send_command(
            f"{channel}-MOVE:JOG {delta:.6f},0,{speed:.6f}",
            log_io=log_io,
        )

    def read_position(
        self, timeout: float = 0.35, log_io: bool = False
    ) -> tuple[float, float]:
        return tuple(
            self._query_channel_value(
                channel,
                "SENS:POS",
                "SENS:POS",
                float,
                timeout=timeout,
                log_io=log_io,
            )
            for channel in (1, 2)
        )

    def read_speed(
        self, timeout: float = 0.35, log_io: bool = False
    ) -> tuple[float, float]:
        return tuple(
            self._query_channel_value(
                channel,
                "SENS:SPE",
                "SENS:SPE",
                float,
                timeout=timeout,
                log_io=log_io,
            )
            for channel in (1, 2)
        )

    def moving(
        self, timeout: float = 0.35, log_io: bool = False
    ) -> tuple[bool, bool]:
        return tuple(
            bool(
                self._query_channel_value(
                    channel,
                    "STAT:MOVE",
                    "STAT:MOVE",
                    int,
                    timeout=timeout,
                    log_io=log_io,
                )
            )
            for channel in (1, 2)
        )

    def on_target(
        self, timeout: float = 0.35, log_io: bool = False
    ) -> tuple[bool, bool]:
        return tuple(
            bool(
                self._query_channel_value(
                    channel,
                    "STAT:TARG",
                    "STAT:TARG",
                    int,
                    timeout=timeout,
                    log_io=log_io,
                )
            )
            for channel in (1, 2)
        )

    def error_codes(
        self, timeout: float = 0.35, log_io: bool = False
    ) -> tuple[int, int]:
        return tuple(
            self._query_channel_value(
                channel,
                "STAT:ERR",
                "STAT:ERR",
                int,
                timeout=timeout,
                log_io=log_io,
            )
            for channel in (1, 2)
        )

    def read_status(self, log_io: bool = False) -> dict[str, tuple]:
        return {
            "moving": self.moving(log_io=log_io),
            "target": self.on_target(log_io=log_io),
            "error": self.error_codes(log_io=log_io),
        }

    @classmethod
    def _motion_values(
        cls,
        target_mm: float,
        speed_mm_s: float,
        acceleration_mm_s2: float,
        deceleration_mm_s2: float,
    ) -> tuple[float, float, float, float]:
        target = _finite(target_mm, "목표")
        speed = _finite(speed_mm_s, "속도")
        acceleration = _finite(acceleration_mm_s2, "가속도")
        deceleration = _finite(deceleration_mm_s2, "감속도")
        if speed <= 0.0 or acceleration <= 0.0 or deceleration <= 0.0:
            raise ValueError("속도, 가속도, 감속도는 0보다 커야 합니다.")
        if speed > cls.MAX_SPEED_MM_S:
            raise ValueError(
                f"Carrier.L1010s.XY 표준형 최대 속도는 {cls.MAX_SPEED_MM_S:g} mm/s입니다."
            )
        return target, speed, acceleration, deceleration

    @staticmethod
    def estimate_motion_time(
        distance_mm: float,
        speed_mm_s: float,
        acceleration_mm_s2: float,
        deceleration_mm_s2: float,
    ) -> float:
        """Return the ideal asymmetric trapezoidal/triangular move time."""
        distance = abs(_finite(distance_mm, "이동 거리"))
        speed = _finite(speed_mm_s, "속도")
        acceleration = _finite(acceleration_mm_s2, "가속도")
        deceleration = _finite(deceleration_mm_s2, "감속도")
        if distance == 0.0:
            return 0.0
        if speed <= 0.0 or acceleration <= 0.0 or deceleration <= 0.0:
            raise ValueError("속도, 가속도, 감속도는 0보다 커야 합니다.")

        ramp_distance = (
            speed * speed / (2.0 * acceleration)
            + speed * speed / (2.0 * deceleration)
        )
        if distance >= ramp_distance:
            cruise_distance = distance - ramp_distance
            return speed / acceleration + cruise_distance / speed + speed / deceleration

        peak_speed = math.sqrt(
            2.0 * distance / (1.0 / acceleration + 1.0 / deceleration)
        )
        return peak_speed / acceleration + peak_speed / deceleration

    def _configure_closed_loop(
        self,
        channel: int,
        target_mm: float,
        speed_mm_s: float,
        acceleration_mm_s2: float,
        deceleration_mm_s2: float,
        *,
        log_io: bool = True,
    ) -> None:
        values = self._motion_values(
            target_mm,
            speed_mm_s,
            acceleration_mm_s2,
            deceleration_mm_s2,
        )
        self.send_command(
            f"{channel}-PAR:CLOS " + ",".join(f"{value:.6f}" for value in values),
            log_io=log_io,
        )

    def move_axis_absolute(
        self,
        axis: str,
        target_mm: float,
        speed_mm_s: float = DEFAULT_SPEED_MM_S,
        acceleration_mm_s2: float = DEFAULT_ACCELERATION_MM_S2,
        deceleration_mm_s2: float = DEFAULT_DECELERATION_MM_S2,
        *,
        log_io: bool = True,
    ) -> None:
        """Move only X or Y using the SDK's channel-addressed MOVE:CLOS form."""
        channel = self._channel_for_axis(axis)
        values = self._motion_values(
            target_mm,
            speed_mm_s,
            acceleration_mm_s2,
            deceleration_mm_s2,
        )
        self.send_command(
            f"{channel}-MOVE:CLOS "
            + ",".join(f"{value:.6f}" for value in values),
            log_io=log_io,
        )

    def move_absolute(
        self,
        x_mm: float,
        y_mm: float,
        speed_mm_s: float = DEFAULT_SPEED_MM_S,
        acceleration_mm_s2: float = DEFAULT_ACCELERATION_MM_S2,
        deceleration_mm_s2: float = DEFAULT_DECELERATION_MM_S2,
        *,
        log_io: bool = True,
    ) -> None:
        """Configure both targets, then start X/Y in one SDK multi-channel frame."""
        x = _finite(x_mm, "X 목표")
        y = _finite(y_mm, "Y 목표")
        values = self._motion_values(
            0.0,
            speed_mm_s,
            acceleration_mm_s2,
            deceleration_mm_s2,
        )
        _, speed, acceleration, deceleration = values
        # Keep configuration and simultaneous start atomic with respect to the
        # position poller. RLock allows send_command() to reuse the same lock.
        with self.lock:
            self._configure_closed_loop(
                1, x, speed, acceleration, deceleration, log_io=log_io
            )
            self._configure_closed_loop(
                2, y, speed, acceleration, deceleration, log_io=log_io
            )
            self.send_command("1-MOVE:CLOS;2-MOVE:CLOS", log_io=log_io)

    def move_relative(self, dx_mm: float, dy_mm: float) -> tuple[float, float]:
        """Keep the other axis fixed and issue a vector closed-loop target."""
        dx = _finite(dx_mm, "X 이동 거리")
        dy = _finite(dy_mm, "Y 이동 거리")
        current_x, current_y = self.read_position(log_io=True)
        target = current_x + dx, current_y + dy
        self.move_absolute(*target)
        return target

    def find_reference(self) -> None:
        """Start reference search for both axes. May traverse the full stage."""
        self.send_command("1-MOVE:REF;2-MOVE:REF")

    def stop(self) -> None:
        if self.is_connected:
            self.send_command("1-MOVE:STOP;2-MOVE:STOP")

    def wait_axis_settled(self, axis: str, timeout: float = 2.0) -> bool:
        """Poll STAT:TARG for one axis and report whether it settled.

        Unlike :meth:`wait_until_stopped` this never issues MOVE:STOP and never
        raises on timeout, so it is safe to call speculatively before measuring
        a residual on an axis that may still be travelling.
        """
        channel = self._channel_for_axis(axis)
        deadline = time.monotonic() + max(0.05, float(timeout))
        while time.monotonic() < deadline:
            try:
                on_target = bool(
                    self._query_channel_value(
                        channel, "STAT:TARG", "STAT:TARG", int,
                        timeout=0.25, log_io=False,
                    )
                )
            except MultiFieldError:
                return False
            if on_target:
                return True
            time.sleep(0.01)
        return False

    def wait_until_stopped(
        self,
        timeout: float,
        cancelled: Optional[Callable[[], bool]] = None,
        axes: tuple[str, ...] = ("X", "Y"),
        check_errors: bool = True,
    ) -> None:
        axis_names = tuple(str(axis).strip().upper() for axis in axes)
        channels = tuple(self._channel_for_axis(axis) for axis in axis_names)
        if not channels:
            raise ValueError("완료를 기다릴 축을 하나 이상 지정해야 합니다.")

        def selected_targets() -> tuple[bool, ...]:
            return tuple(
                bool(
                    self._query_channel_value(
                        channel,
                        "STAT:TARG",
                        "STAT:TARG",
                        int,
                        timeout=0.25,
                        log_io=False,
                    )
                )
                for channel in channels
            )

        def selected_errors() -> tuple[int, ...]:
            return tuple(
                self._query_channel_value(
                    channel,
                    "STAT:ERR",
                    "STAT:ERR",
                    int,
                    timeout=0.25,
                    log_io=False,
                )
                for channel in channels
            )

        def raise_for_errors(errors: tuple[int, ...]) -> None:
            if any(errors):
                details = ", ".join(
                    f"{axis}={code}({ERROR_DESCRIPTIONS.get(code, '미등록 오류')})"
                    for axis, code in zip(axis_names, errors)
                )
                raise MultiFieldError(f"컨트롤러 오류: {details}")

        deadline = time.monotonic() + max(0.2, timeout)
        # send_command already gives the controller its SDK-specified
        # command-processing interval.  A short additional delay is enough
        # before the first target query.
        time.sleep(0.01)
        stable_target_reads = 0
        # 0으로 두면 첫 바퀴에서 한 번 확인한다. 즉시 거부된 이동은 그 자리에서
        # 잡히고, 그 뒤로는 ERROR_CHECK_INTERVAL_S 간격으로만 확인한다.
        next_error_check = 0.0
        while time.monotonic() < deadline:
            if cancelled is not None and cancelled():
                self.stop()
                raise MultiFieldError("동작 테스트가 취소되었습니다.")
            # Strict/manual moves retain periodic controller-error checking.
            # Fast mapping moves skip these extra serial round trips and still
            # check errors on completion and on timeout.
            now = time.monotonic()
            if check_errors and now >= next_error_check:
                next_error_check = now + self.ERROR_CHECK_INTERVAL_S
                raise_for_errors(selected_errors())
            # On this V1.5.1 MS2, STAT:MOVE remains 1 while closed-loop control
            # is active even after the trajectory has finished. STAT:TARG is
            # the reliable completion flag (and is what the SDK exposes as
            # "on target"). Require two consecutive reads to avoid accepting
            # a stale flag immediately after a new target is sent.
            if all(selected_targets()):
                stable_target_reads += 1
                if stable_target_reads >= 2:
                    if check_errors:
                        raise_for_errors(selected_errors())
                    return
            else:
                stable_target_reads = 0
            time.sleep(self.TARGET_POLL_INTERVAL_S)
        raise_for_errors(selected_errors())
        self.stop()
        raise MultiFieldError("이동 완료 대기 시간이 초과되었습니다.")

    def _simulate_command(self, command: str) -> str:
        upper = command.upper()
        if upper == "HARD:IDN?":
            return (
                "ControllerPN:MCM-Newton.MS2\r\n"
                "ControllerSN:MCM2604017\r\n"
                "CPU Version:V1.5.1\r\n"
            )

        for part in command.split(";"):
            match = re.fullmatch(r"([12])-(.+)", part.strip(), flags=re.IGNORECASE)
            if not match:
                continue
            channel = int(match.group(1))
            index = channel - 1
            body = match.group(2).strip()
            body_upper = body.upper()
            prefix = f"{channel}-"

            if body_upper == "HARD:IDN?":
                axis = "X" if channel == 1 else "Y"
                return (
                    f"{channel}-HARD:IDN\r\n"
                    "ControllerPN:MCS-Newton.S\r\n"
                    f"ControllerSN:MCS-SIM-{channel}\r\n"
                    f"PositionerPN:Carrier.L1010s-{axis}\r\n"
                    "PositionerSN:SIMULATED\r\n"
                    "CPU1 Version:V1.5.25\r\n"
                    "CPU2 Version:V1.6\r\n"
                )
            if body_upper == "SENS:POS?":
                return f"{prefix}SENS:POS {self._sim_position[index]:.9f}"
            if body_upper == "SENS:SPE?":
                return f"{prefix}SENS:SPE 0.000000"
            if body_upper == "SENS:REF?":
                return f"{prefix}SENS:REF 1"
            if body_upper == "STAT:MOVE?":
                return f"{prefix}STAT:MOVE 0"
            if body_upper == "STAT:TARG?":
                return f"{prefix}STAT:TARG {int(self._sim_target[index])}"
            if body_upper == "STAT:ERR?":
                return f"{prefix}STAT:ERR 0"
            if body_upper == "PAR:RANG?":
                return f"{prefix}PAR:RANG -50,50"
            if body_upper == "MODE:FIN?":
                return f"{prefix}MODE:FIN 1"
            if body_upper == "MODE:STOP?":
                return f"{prefix}MODE:STOP 0"
            if body_upper.startswith("MODE:"):
                continue
            if body_upper.startswith("MOVE:JOG"):
                values = body.partition(" ")[2].split(",") if " " in body else []
                interval = float(values[0]) if values and values[0] else 0.0
                self._sim_position[index] += interval
                self._sim_clos_target[index] = self._sim_position[index]
                self._sim_target[index] = True
                continue
            if body_upper == "PAR:CLOS?":
                return (
                    f"{prefix}PAR:CLOS {self._sim_clos_target[index]:.6f},"
                    "1.000000,1.000000,1.000000"
                )
            if body_upper.startswith("PAR:CLOS "):
                values = body.split(" ", 1)[1].split(",")
                self._sim_clos_target[index] = float(values[0])
                continue
            if body_upper.startswith("MOVE:CLOS"):
                values = body.partition(" ")[2].split(",") if " " in body else []
                target = (
                    float(values[0]) if values and values[0] else self._sim_clos_target[index]
                )
                self._sim_clos_target[index] = target
                self._sim_position[index] = target
                self._sim_target[index] = True
                continue
            if body_upper == "MOVE:REF":
                self._sim_position[index] = 0.0
                self._sim_clos_target[index] = 0.0
                self._sim_target[index] = True
                continue
            if body_upper == "MOVE:STOP":
                continue
        return ""


class PositionPollWorker(QThread):
    position = pyqtSignal(float, float)
    status = pyqtSignal(object)
    communication_error = pyqtSignal(str)

    def __init__(self, stage: MCMNewtonMS2Controller) -> None:
        super().__init__()
        self.stage = stage

    def run(self) -> None:
        count = 0
        while not self.isInterruptionRequested():
            if not self.stage.is_connected:
                self.msleep(200)
                continue
            try:
                count += 1
                self.position.emit(*self.stage.read_position())
                if count % 4 == 0:
                    self.status.emit(self.stage.read_status())
            except Exception as exc:
                self.communication_error.emit(str(exc))
            self.msleep(250)


class MotionTestWorker(QThread):
    progress = pyqtSignal(str)
    succeeded = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(
        self,
        stage: MCMNewtonMS2Controller,
        step_mm: float,
        limits: SoftwareLimits,
    ) -> None:
        super().__init__()
        self.stage = stage
        self.step_mm = step_mm
        self.limits = limits

    def _safe_delta(self, axis: str, x: float, y: float) -> float:
        for delta in (self.step_mm, -self.step_mm):
            target_x = x + delta if axis == "X" else x
            target_y = y + delta if axis == "Y" else y
            try:
                self.limits.check(target_x, target_y)
                return delta
            except MultiFieldError:
                continue
        raise MultiFieldError(f"{axis}축 테스트 스텝을 이동할 안전 공간이 없습니다.")

    def run(self) -> None:
        tolerance = max(0.0001, self.step_mm * 0.20)
        results = []
        try:
            start_x, start_y = self.stage.read_position(log_io=True)
            for axis in ("X", "Y"):
                if self.isInterruptionRequested():
                    raise MultiFieldError("XY 동작 테스트가 취소되었습니다.")
                delta = self._safe_delta(axis, start_x, start_y)
                target_x = start_x + delta if axis == "X" else start_x
                target_y = start_y + delta if axis == "Y" else start_y
                self.progress.emit(f"{axis}축 {delta * 1000:+.3f} µm 이동 중...")
                expected = target_x if axis == "X" else target_y
                self.stage.move_axis_absolute(axis, expected)
                self.stage.wait_until_stopped(
                    timeout=30.0,
                    cancelled=self.isInterruptionRequested,
                    axes=(axis,),
                )
                moved_x, moved_y = self.stage.read_position(log_io=True)
                measured = moved_x if axis == "X" else moved_y
                move_error = abs(measured - expected)

                self.progress.emit(f"{axis}축 시작 위치로 복귀 중...")
                start = start_x if axis == "X" else start_y
                self.stage.move_axis_absolute(axis, start)
                self.stage.wait_until_stopped(
                    timeout=30.0,
                    cancelled=self.isInterruptionRequested,
                    axes=(axis,),
                )
                returned_x, returned_y = self.stage.read_position(log_io=True)
                returned = returned_x if axis == "X" else returned_y
                return_error = abs(returned - start)
                if move_error > tolerance or return_error > tolerance:
                    raise MultiFieldError(
                        f"{axis}축 위치 오차 초과: 이동 {move_error * 1000:.3f} µm, "
                        f"복귀 {return_error * 1000:.3f} µm "
                        f"(허용 {tolerance * 1000:.3f} µm)"
                    )
                results.append(
                    f"{axis}: 이동 오차 {move_error * 1000:.3f} µm, "
                    f"복귀 오차 {return_error * 1000:.3f} µm"
                )
            self.succeeded.emit("\n".join(results))
        except Exception as exc:
            try:
                self.stage.stop()
            except Exception:
                pass
            self.failed.emit(str(exc))


class MultiFieldTestUI(QMainWindow):
    log_message = pyqtSignal(str)

    def __init__(self, simulate: bool = False) -> None:
        super().__init__()
        self.simulate = simulate
        self.setWindowTitle("MultiFields Carrier.L1010s.XY — MCM-Newton.MS2")
        self.setMinimumWidth(850)
        self.stage = MCMNewtonMS2Controller(
            simulate=simulate,
            logger=lambda message: self.log_message.emit(message),
        )
        self.last_position: Optional[tuple[float, float]] = None
        self.test_worker: Optional[MotionTestWorker] = None

        self._build_ui()
        self.log_message.connect(self._append_log)
        self.refresh_ports()

        self.poll_worker = PositionPollWorker(self.stage)
        self.poll_worker.position.connect(self._update_position)
        self.poll_worker.status.connect(self._update_status)
        self.poll_worker.communication_error.connect(self._poll_error)
        self.poll_worker.start()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        connection_group = QGroupBox("1. 단일 2채널 컨트롤러 연결")
        connection = QGridLayout(connection_group)
        self.port_combo = QComboBox()
        self.port_combo.setEditable(True)
        self.connect_button = QPushButton("연결")
        self.connect_button.clicked.connect(self.toggle_connection)
        refresh_button = QPushButton("포트 새로고침")
        refresh_button.clicked.connect(self.refresh_ports)
        self.identity_label = QLabel("연결 안 됨")
        self.identity_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.reference_button = QPushButton("Find Reference (XY)")
        self.reference_button.setEnabled(False)
        self.reference_button.setStyleSheet(
            "background-color: #f9a825; color: black; font-weight: bold;"
        )
        self.reference_button.clicked.connect(self.find_reference)
        connection.addWidget(QLabel("Port"), 0, 0)
        connection.addWidget(self.port_combo, 0, 1)
        connection.addWidget(self.connect_button, 0, 2)
        connection.addWidget(refresh_button, 0, 3)
        connection.addWidget(QLabel("Device"), 1, 0)
        connection.addWidget(self.identity_label, 1, 1, 1, 2)
        connection.addWidget(self.reference_button, 1, 3)
        root.addWidget(connection_group)

        status_group = QGroupBox("2. 실시간 위치 / 상태")
        status = QGridLayout(status_group)
        self.position_x = QLabel("X: -- mm")
        self.position_y = QLabel("Y: -- mm")
        for label in (self.position_x, self.position_y):
            font = label.font()
            font.setPointSize(14)
            font.setBold(True)
            label.setFont(font)
        self.status_x = QLabel("X 상태: 연결 안 됨")
        self.status_y = QLabel("Y 상태: 연결 안 됨")
        read_button = QPushButton("지금 읽기")
        read_button.clicked.connect(self.read_now)
        status.addWidget(self.position_x, 0, 0)
        status.addWidget(self.position_y, 0, 1)
        status.addWidget(self.status_x, 1, 0)
        status.addWidget(self.status_y, 1, 1)
        status.addWidget(read_button, 2, 0, 1, 2)
        root.addWidget(status_group)

        motion_group = QGroupBox("3. 폐루프 XY 이동 (단위: mm)")
        motion = QGridLayout(motion_group)
        self.target_x = self._spin(-1000.0, 1000.0, 0.0, 6, " mm")
        self.target_y = self._spin(-1000.0, 1000.0, 0.0, 6, " mm")
        self.go_button = QPushButton("XY 절대 위치로 이동")
        self.go_button.clicked.connect(self.go_absolute)
        motion.addWidget(QLabel("목표 X"), 0, 0)
        motion.addWidget(self.target_x, 0, 1)
        motion.addWidget(QLabel("목표 Y"), 0, 2)
        motion.addWidget(self.target_y, 0, 3)
        motion.addWidget(self.go_button, 0, 4)

        self.step_spin = self._spin(0.00001, 10.0, 0.001, 5, " mm")
        x_minus = QPushButton("X −")
        x_plus = QPushButton("X +")
        y_minus = QPushButton("Y −")
        y_plus = QPushButton("Y +")
        x_minus.clicked.connect(lambda: self.jog("X", -1))
        x_plus.clicked.connect(lambda: self.jog("X", 1))
        y_minus.clicked.connect(lambda: self.jog("Y", -1))
        y_plus.clicked.connect(lambda: self.jog("Y", 1))
        motion.addWidget(QLabel("Jog 스텝"), 1, 0)
        motion.addWidget(self.step_spin, 1, 1)
        motion.addWidget(x_minus, 1, 2)
        motion.addWidget(x_plus, 1, 3)
        motion.addWidget(y_minus, 2, 2)
        motion.addWidget(y_plus, 2, 3)

        self.stop_button = QPushButton("STOP XY")
        self.stop_button.setStyleSheet(
            "background-color: #c62828; color: white; font-weight: bold;"
        )
        self.stop_button.clicked.connect(self.stop)
        self.test_button = QPushButton("X/Y 1축씩 왕복 테스트")
        self.test_button.setStyleSheet(
            "background-color: #2e7d32; color: white; font-weight: bold;"
        )
        self.test_button.clicked.connect(self.start_test)
        motion.addWidget(self.stop_button, 1, 4)
        motion.addWidget(self.test_button, 2, 4)
        self.motion_widgets = [
            self.go_button,
            x_minus,
            x_plus,
            y_minus,
            y_plus,
            self.test_button,
        ]
        root.addWidget(motion_group)

        limit_group = QGroupBox("4. 소프트웨어 이동 한계")
        limits = QGridLayout(limit_group)
        self.limit_check = QCheckBox("한계 적용")
        self.limit_check.setChecked(True)
        self.x_min = self._spin(-1000.0, 1000.0, -50.0, 6, " mm")
        self.x_max = self._spin(-1000.0, 1000.0, 50.0, 6, " mm")
        self.y_min = self._spin(-1000.0, 1000.0, -50.0, 6, " mm")
        self.y_max = self._spin(-1000.0, 1000.0, 50.0, 6, " mm")
        limits.addWidget(self.limit_check, 0, 0)
        limits.addWidget(QLabel("X min / max"), 0, 1)
        limits.addWidget(self.x_min, 0, 2)
        limits.addWidget(self.x_max, 0, 3)
        limits.addWidget(QLabel("Y min / max"), 1, 1)
        limits.addWidget(self.y_min, 1, 2)
        limits.addWidget(self.y_max, 1, 3)
        limits.addWidget(
            QLabel("정격 이동량은 100 × 100 mm이며 실제 기준점 좌표계에 맞게 조정하세요."),
            2,
            0,
            1,
            4,
        )
        root.addWidget(limit_group)

        log_group = QGroupBox("통신 / 테스트 로그")
        log_layout = QVBoxLayout(log_group)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1000)
        self.log.setMinimumHeight(170)
        log_layout.addWidget(self.log)
        root.addWidget(log_group)

    @staticmethod
    def _spin(
        minimum: float,
        maximum: float,
        value: float,
        decimals: int,
        suffix: str,
    ) -> QDoubleSpinBox:
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setDecimals(decimals)
        widget.setValue(value)
        widget.setSuffix(suffix)
        widget.setKeyboardTracking(False)
        return widget

    def _append_log(self, message: str) -> None:
        self.log.appendPlainText(f"{time.strftime('%H:%M:%S')} {message}")

    def refresh_ports(self) -> None:
        previous = self.port_combo.currentData() or self.port_combo.currentText()
        ports = (
            [("SIM-MS2", "가상 MCM-Newton.MS2")]
            if self.simulate
            else [
                (port.device, port.description or "직렬 장치")
                for port in serial.tools.list_ports.comports()
            ]
        )
        self.port_combo.clear()
        for device, description in ports:
            self.port_combo.addItem(f"{device} — {description}", device)
        wanted = "SIM-MS2" if self.simulate else (previous or "COM3")
        index = self.port_combo.findData(wanted)
        if index < 0 and not self.simulate:
            index = self.port_combo.findData("COM3")
        if index >= 0:
            self.port_combo.setCurrentIndex(index)
        elif wanted:
            self.port_combo.setEditText(str(wanted).split(" — ", 1)[0])

    def _selected_port(self) -> str:
        return str(
            self.port_combo.currentData()
            or self.port_combo.currentText().split(" — ", 1)[0]
        ).strip()

    def toggle_connection(self) -> None:
        if self.stage.is_connected:
            self.stage.disconnect()
            self.connect_button.setText("연결")
            self.identity_label.setText("연결 안 됨")
            self.reference_button.setEnabled(False)
            self.position_x.setText("X: -- mm")
            self.position_y.setText("Y: -- mm")
            return
        try:
            self.stage.connect(self._selected_port())
            self.connect_button.setText("연결 해제")
            self.identity_label.setText(self.stage.identity_summary())
            self.reference_button.setEnabled(True)
            self.read_now()
        except Exception as exc:
            QMessageBox.critical(self, "연결 실패", str(exc))

    def _require_connection(self) -> None:
        if not self.stage.is_connected:
            raise MultiFieldError("먼저 MCM-Newton.MS2를 연결하세요.")

    def _limits(self) -> SoftwareLimits:
        return SoftwareLimits(
            self.limit_check.isChecked(),
            self.x_min.value(),
            self.x_max.value(),
            self.y_min.value(),
            self.y_max.value(),
        )

    def read_now(self) -> None:
        try:
            self._require_connection()
            self._update_position(*self.stage.read_position(log_io=True))
            self._update_status(self.stage.read_status(log_io=True))
        except Exception as exc:
            QMessageBox.critical(self, "상태 읽기 실패", str(exc))

    def _update_position(self, x_mm: float, y_mm: float) -> None:
        first = self.last_position is None
        self.last_position = x_mm, y_mm
        self.position_x.setText(f"X: {x_mm:.6f} mm")
        self.position_y.setText(f"Y: {y_mm:.6f} mm")
        if first:
            self.target_x.setValue(x_mm)
            self.target_y.setValue(y_mm)

    def _update_status(self, details: object) -> None:
        values = dict(details)
        for index, (axis, label) in enumerate(
            (("X", self.status_x), ("Y", self.status_y))
        ):
            target = "도달" if values["target"][index] else "미도달"
            if values["target"][index]:
                motion = "위치 유지"
            elif values["moving"][index]:
                motion = "이동 중"
            else:
                motion = "정지"
            error = int(values["error"][index])
            label.setText(f"{axis} 상태: {motion} / 목표 {target} / 오류 {error}")
            label.setStyleSheet("color: #c62828;" if error else "")

    def _poll_error(self, message: str) -> None:
        self.status_x.setText("통신 오류")
        self.status_y.setText(message)
        self.status_x.setStyleSheet("color: #c62828;")
        self.status_y.setStyleSheet("color: #c62828;")

    def find_reference(self) -> None:
        try:
            self._require_connection()
        except Exception as exc:
            QMessageBox.warning(self, "연결 필요", str(exc))
            return
        answer = QMessageBox.warning(
            self,
            "XY 기준점 탐색 — 큰 이동 주의",
            "MOVE:REF는 X/Y가 기계적 기준점을 찾기 위해 정격 이동 범위의 큰 부분을 "
            "움직일 수 있습니다.\n\n스테이지 전체 이동 공간이 비어 있고 케이블이 걸리지 "
            "않는 것을 확인했습니까?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.stage.find_reference()
            self.log_message.emit("XY 기준점 탐색을 시작했습니다.")
        except Exception as exc:
            QMessageBox.critical(self, "기준점 탐색 실패", str(exc))

    def go_absolute(self) -> None:
        try:
            self._require_connection()
            target = self.target_x.value(), self.target_y.value()
            self._limits().check(*target)
            self.stage.move_absolute(*target)
        except Exception as exc:
            QMessageBox.critical(self, "XY 이동 실패", str(exc))

    def jog(self, axis: str, direction: int) -> None:
        try:
            self._require_connection()
            x_mm, y_mm = self.stage.read_position(log_io=True)
            delta = direction * self.step_spin.value()
            target = (x_mm + delta, y_mm) if axis == "X" else (x_mm, y_mm + delta)
            self._limits().check(*target)
            axis_target = target[0] if axis == "X" else target[1]
            self.stage.move_axis_absolute(axis, axis_target)
        except Exception as exc:
            QMessageBox.critical(self, f"{axis} Jog 실패", str(exc))

    def stop(self) -> None:
        try:
            if self.test_worker is not None and self.test_worker.isRunning():
                self.test_worker.requestInterruption()
            self.stage.stop()
            self.log_message.emit("XY 정지 명령을 전송했습니다.")
        except Exception as exc:
            QMessageBox.critical(self, "정지 실패", str(exc))

    def start_test(self) -> None:
        try:
            self._require_connection()
            if self.test_worker is not None and self.test_worker.isRunning():
                return
            limits = self._limits()
            step = self.step_spin.value()
        except Exception as exc:
            QMessageBox.warning(self, "테스트 준비 실패", str(exc))
            return

        answer = QMessageBox.question(
            self,
            "XY 왕복 테스트",
            f"X와 Y를 한 축씩 {step * 1000:.3f} µm 이동하고 시작점으로 복귀합니다.\n"
            "먼저 Find Reference가 완료되고 이동 공간이 확보됐는지 확인했습니까?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self.test_worker = MotionTestWorker(self.stage, step, limits)
        self.test_worker.progress.connect(self.log_message.emit)
        self.test_worker.succeeded.connect(self._test_succeeded)
        self.test_worker.failed.connect(self._test_failed)
        self.test_worker.finished.connect(lambda: self._set_test_running(False))
        self._set_test_running(True)
        self.test_worker.start()

    def _set_test_running(self, running: bool) -> None:
        for widget in self.motion_widgets:
            widget.setEnabled(not running)
        self.connect_button.setEnabled(not running)
        self.reference_button.setEnabled(not running and self.stage.is_connected)

    def _test_succeeded(self, report: str) -> None:
        self.log_message.emit("XY 왕복 테스트 통과\n" + report)
        QMessageBox.information(self, "테스트 통과", report)

    def _test_failed(self, message: str) -> None:
        self.log_message.emit("XY 왕복 테스트 실패: " + message)
        if self.test_worker is not None and self.test_worker.isInterruptionRequested():
            return
        QMessageBox.critical(self, "테스트 실패", message)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.test_worker is not None and self.test_worker.isRunning():
            self.test_worker.requestInterruption()
            try:
                self.stage.stop()
            except Exception:
                pass
            self.test_worker.wait(1500)
        self.poll_worker.requestInterruption()
        self.poll_worker.wait(1500)
        self.stage.disconnect()
        event.accept()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MCM-Newton.MS2 / Carrier.L1010s.XY test controller"
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="run without hardware using a simulated two-channel controller",
    )
    args = parser.parse_args()

    app = QApplication(sys.argv[:1])
    window = MultiFieldTestUI(simulate=args.simulate)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
