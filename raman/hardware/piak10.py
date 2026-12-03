"""Thorlabs PIAK10 (KIM001/KIM101 K-Cube) 제어 및 step-위치 캘리브레이션.

PIAK10은 개루프(open-loop) 액추에이터이므로 여기서 읽는 위치는 컨트롤러의
step 카운터이며, 실제 변위는 캘리브레이션 계수로 환산한 추정값이다.
"""
import ctypes
import glob
import json
import os
import time
from dataclasses import dataclass

import numpy as np

KINESIS_DIR = r"C:\Program Files\Thorlabs\Kinesis"
KIM_DLL = "Thorlabs.MotionControl.KCube.InertialMotor.dll"
KIM_SERIAL_PREFIXES = ("74", "97")  # 74: KIM001, 97: KIM101
MOVING_BITS = 0x000000F0  # forward/reverse 이동 및 조그 상태
DEFAULT_STEP_RATE = 100

CALIBRATION_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "user", "PIAK10")


class Piak10Error(RuntimeError):
    pass


@dataclass
class Piak10Calibration:
    nm_per_step_x: float
    nm_per_step_y: float
    px_per_step_x: float
    px_per_step_y: float
    min_steps: int
    max_steps: int
    residual_max_nm: float
    source: str

    @property
    def nm_per_step(self):
        """이동 경로를 따른 합성 이동 거리 (nm/step)."""
        return float(np.hypot(self.nm_per_step_x, self.nm_per_step_y))

    def distance_um(self, steps):
        """0점으로부터의 부호 있는 거리 (+step 방향이 양수)."""
        return steps * self.nm_per_step / 1000.0

    def xy_um(self, steps):
        return steps * self.nm_per_step_x / 1000.0, steps * self.nm_per_step_y / 1000.0

    def steps_for_distance(self, distance_um):
        return int(round(distance_um * 1000.0 / self.nm_per_step))


# 캘리브레이션 파일을 읽지 못했을 때 쓰는 측정 계수
FALLBACK_CALIBRATION = Piak10Calibration(
    nm_per_step_x=2.277, nm_per_step_y=-0.062,
    px_per_step_x=0.11546, px_per_step_y=-0.00317,
    min_steps=-4500, max_steps=4500, residual_max_nm=float("nan"),
    source="기본 계수 (파일 없음)",
)


def find_latest_calibration(folder=CALIBRATION_DIR):
    files = glob.glob(os.path.join(folder, "piak10_map_*.json"))
    return max(files, key=os.path.getmtime) if files else None


def load_calibration(path):
    """piak10_laser_map JSON에서 actuator 1의 step-위치 관계를 선형 피팅한다."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("format") != "piak10_laser_map":
        raise ValueError("piak10_laser_map 형식의 파일이 아닙니다.")

    points = [p for p in data.get("points", [])]
    steps = np.array([p["act1_steps"] for p in points], dtype=float)
    if len(steps) < 2 or np.ptp(steps) == 0:
        raise ValueError("actuator 1의 step이 변하는 측정점이 2개 이상 필요합니다.")

    x_nm = np.array([p["x_mm"] for p in points], dtype=float) * 1e6
    y_nm = np.array([p["y_mm"] for p in points], dtype=float) * 1e6
    x_px = np.array([p["x_px"] for p in points], dtype=float)
    y_px = np.array([p["y_px"] for p in points], dtype=float)

    fit_x = np.polyfit(steps, x_nm, 1)
    return Piak10Calibration(
        nm_per_step_x=float(fit_x[0]),
        nm_per_step_y=float(np.polyfit(steps, y_nm, 1)[0]),
        px_per_step_x=float(np.polyfit(steps, x_px, 1)[0]),
        px_per_step_y=float(np.polyfit(steps, y_px, 1)[0]),
        min_steps=int(steps.min()),
        max_steps=int(steps.max()),
        residual_max_nm=float(np.max(np.abs(x_nm - np.polyval(fit_x, steps)))),
        source=os.path.basename(path),
    )


class Piak10Controller:
    def __init__(self):
        self._dll = None
        self._serial = None
        self.channel = 1
        self.step_rate = DEFAULT_STEP_RATE
        self.is_connected = False

    def _load_dll(self):
        if self._dll is not None:
            return self._dll
        path = os.path.join(KINESIS_DIR, KIM_DLL)
        if not os.path.exists(path):
            raise Piak10Error(f"Kinesis DLL을 찾을 수 없습니다: {path}")
        os.add_dll_directory(KINESIS_DIR)
        dll = ctypes.CDLL(path)

        sn, ch, i32 = ctypes.c_char_p, ctypes.c_uint16, ctypes.c_int32
        for name, restype, argtypes in [
            ("TLI_BuildDeviceList", ctypes.c_short, []),
            ("TLI_GetDeviceListExt", ctypes.c_short, [ctypes.c_char_p, ctypes.c_uint32]),
            ("KIM_Open", ctypes.c_short, [sn]),
            ("KIM_Close", None, [sn]),
            ("KIM_Enable", ctypes.c_short, [sn]),
            ("KIM_EnableChannel", ctypes.c_short, [sn, ch]),
            ("KIM_StartPolling", ctypes.c_bool, [sn, ctypes.c_int]),
            ("KIM_StopPolling", None, [sn]),
            ("KIM_ClearMessageQueue", None, [sn]),
            ("KIM_ZeroPosition", ctypes.c_short, [sn, ch]),
            ("KIM_MoveAbsolute", ctypes.c_short, [sn, ch, i32]),
            ("KIM_MoveRelative", ctypes.c_short, [sn, ch, i32]),
            ("KIM_MoveStop", ctypes.c_short, [sn, ch]),
            ("KIM_RequestCurrentPosition", ctypes.c_short, [sn, ch]),
            ("KIM_GetCurrentPosition", i32, [sn, ch]),
            ("KIM_GetStatusBits", ctypes.c_uint32, [sn, ch]),
            ("KIM_RequestDriveOPParameters", ctypes.c_short, [sn, ch]),
            ("KIM_GetDriveOPParameters", ctypes.c_short,
             [sn, ch, ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(i32), ctypes.POINTER(i32)]),
        ]:
            func = getattr(dll, name)
            func.restype = restype
            func.argtypes = argtypes
        self._dll = dll
        return dll

    @staticmethod
    def _check(code, action):
        if code != 0:
            raise Piak10Error(f"{action} 실패 (Kinesis 오류 코드 {code})")

    def list_devices(self):
        dll = self._load_dll()
        self._check(dll.TLI_BuildDeviceList(), "장치 검색")
        buffer = ctypes.create_string_buffer(1024)
        self._check(dll.TLI_GetDeviceListExt(buffer, len(buffer)), "장치 목록 읽기")
        serials = buffer.value.decode("ascii").split(",")
        return [s for s in serials if s.startswith(KIM_SERIAL_PREFIXES)]

    def connect(self, serial, channel=1):
        dll = self._load_dll()
        dll.TLI_BuildDeviceList()
        encoded = str(serial).encode("ascii")
        code = dll.KIM_Open(encoded)
        if code != 0:
            raise Piak10Error(
                f"{serial} 연결 실패 (Kinesis 오류 코드 {code}). Kinesis 프로그램이 열려 있으면 닫고 다시 시도하세요.")
        self._serial = encoded
        self.channel = int(channel)
        try:
            if not dll.KIM_StartPolling(encoded, 100):
                raise Piak10Error("위치 폴링을 시작하지 못했습니다.")
            time.sleep(0.3)
            dll.KIM_ClearMessageQueue(encoded)
            dll.KIM_Enable(encoded)
            if str(serial).startswith("97"):  # 다채널 KIM101만 채널 선택 필요
                dll.KIM_EnableChannel(encoded, self.channel)
            self.step_rate = self._read_step_rate()
        except Exception:
            dll.KIM_StopPolling(encoded)
            dll.KIM_Close(encoded)
            self._serial = None
            raise
        self.is_connected = True

    def _read_step_rate(self):
        self._check(self._dll.KIM_RequestDriveOPParameters(self._serial, self.channel), "구동 파라미터 요청")
        time.sleep(0.3)
        voltage, rate, acceleration = ctypes.c_int16(), ctypes.c_int32(), ctypes.c_int32()
        self._check(self._dll.KIM_GetDriveOPParameters(
            self._serial, self.channel, ctypes.byref(voltage), ctypes.byref(rate), ctypes.byref(acceleration)),
            "구동 파라미터 읽기")
        return rate.value if rate.value > 0 else DEFAULT_STEP_RATE

    def disconnect(self):
        if not self.is_connected:
            return
        self._dll.KIM_StopPolling(self._serial)
        self._dll.KIM_Close(self._serial)
        self.is_connected = False
        self._serial = None

    def position(self):
        return int(self._dll.KIM_GetCurrentPosition(self._serial, self.channel))

    def is_moving(self):
        return bool(self._dll.KIM_GetStatusBits(self._serial, self.channel) & MOVING_BITS)

    def zero(self):
        """현재 위치의 step 카운터를 0으로 설정한다 (액추에이터는 움직이지 않음)."""
        self._check(self._dll.KIM_ZeroPosition(self._serial, self.channel), "0점 설정")
        time.sleep(0.25)
        self._check(self._dll.KIM_RequestCurrentPosition(self._serial, self.channel), "위치 요청")

    def stop(self):
        if self.is_connected:
            self._dll.KIM_MoveStop(self._serial, self.channel)

    def move_relative(self, steps):
        self._check(self._dll.KIM_MoveRelative(self._serial, self.channel, int(steps)), "상대 이동")

    def start_move_absolute(self, target):
        self._check(self._dll.KIM_MoveAbsolute(self._serial, self.channel, int(target)), "절대 이동")

    def move_to(self, target, is_cancelled=None):
        """target step까지 이동 후 완료를 기다린다. 취소되면 False를 반환한다."""
        start = self.position()
        if start == target and not self.is_moving():
            return True

        self.start_move_absolute(target)
        expected = abs(target - start) / self.step_rate
        started = time.monotonic()
        deadline = started + expected * 3 + 5.0
        stable_reads = 0
        while True:
            if is_cancelled is not None and is_cancelled():
                self.stop()
                return False
            time.sleep(0.05)
            now = time.monotonic()
            # 폴링 값이 갱신되기 전의 오래된 값을 완료로 오인하지 않도록 예상 시간은 반드시 기다린다.
            if now - started >= expected and self.position() == target and not self.is_moving():
                stable_reads += 1
                if stable_reads >= 3:
                    return True
            else:
                stable_reads = 0
            if now > deadline:
                self.stop()
                raise Piak10Error(f"이동 시간 초과: 목표 {target} step, 현재 {self.position()} step")
