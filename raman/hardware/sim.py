"""시뮬레이션 장비: 장비 없이 맵핑 엔진·UI 전체를 돌리고 시험한다.

- SimStage : Precibeo와 같은 인터페이스. 시간에 따라 실제 속도로 움직이고,
             set_trigger_out(축, 간격)이 걸린 축이 움직이면 간격마다 트리거 펄스를 낸다.
- SimCamera: DcamCamera와 같은 인터페이스. INTERNAL/SOFTWARE/EXTERNAL 트리거를 흉내 낸다.
             EXTERNAL에서 펄스가 최소 트리거 간격보다 빨리 오면 프레임을 놓친다
             (행마다 프레임 수 검증 로직을 시험하기 위해).
- 시료    : 위치마다 다른 신호. 불투명(Si 520, 표면에서 최대)과 투명(776, 표면 아래로 들어가면 상승)
             두 성분을 함께 넣어 표면 찾기 규칙 두 가지를 모두 시험할 수 있다.
             Z+ = 시료가 올라와 대물렌즈에 가까워지는 방향 = 초점이 시료 안으로 들어간다.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

HC_K = 1.4388


@dataclass
class SimWorld:
    n_pix: int = 1024
    rows: int = 16
    shift_axis: np.ndarray = field(default_factory=lambda: np.linspace(-700.0, 1150.0, 1024))
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    thickness_um: float = 6.0
    time_scale: float = 1.0
    pulses: list = field(default_factory=list)   # (시각, (x, y, z)) 외부 트리거 펄스
    lock: threading.Lock = field(default_factory=threading.Lock)
    stage: "SimStage" = None

    @staticmethod
    def surface_z(x, y):
        return 1.5 + 0.02 * x - 0.015 * y + 0.0008 * (x * x + y * y)

    @staticmethod
    def pattern(x, y):
        blob = math.exp(-(((x - 12.0) / 18.0) ** 2 + ((y + 6.0) / 14.0) ** 2))
        return 0.6 + blob + 0.25 * math.sin(x / 7.0) * math.cos(y / 9.0)

    def temperature_c(self, x, y):
        return 30.0 + 25.0 * (self.pattern(x, y) - 0.6) / 1.2

    def spectrum(self, x, y, z):
        s = self.shift_axis
        p = self.pattern(x, y)
        zs = self.surface_z(x, y)
        opaque = 1.0 / (1.0 + ((z - zs) / 1.5) ** 2)                 # 표면에서 최대
        inside = 1.0 / (1.0 + math.exp(-(z - zs) / 0.6))              # 시료 안으로 들어가면 상승
        # 계면 아래(기판)에 초점이 들어가면 950–1000 밴드의 피크가 964 → 985 cm⁻¹로 옮겨 간다
        # (기존 Homoepi가 계면을 이 밴드의 무게중심 변화로 찾는 것과 같은 상황).
        sub = 1.0 / (1.0 + math.exp(-(z - zs - self.thickness_um * (0.9 + 0.1 * p)) / 0.8))
        tk = self.temperature_c(x, y) + 273.15
        v0 = 1e7 / 532.0
        ratio = ((v0 + 520.7) / (v0 - 520.7)) ** 4 * math.exp(-HC_K * 520.7 / tk)

        def lor(c, w, a):
            return a / (1.0 + ((s - c) / w) ** 2)

        amp = 3000.0 * p * opaque
        y_ = (150.0 + 0.005 * (s + 700.0)
              + lor(520.7, 3.2, amp) + lor(-520.7, 3.2, amp * ratio)
              + lor(776.0, 4.0, 1800.0 * inside)
              + lor(964.0, 6.0, 600.0 * inside * (1.0 - sub)) + lor(985.0, 6.0, 600.0 * inside * sub)
              + lor(960.0, 22.0, 150.0 * p * opaque))
        return y_ + self.rng.normal(0.0, 8.0, s.size)

    def frame(self, x, y, z):
        spec = self.spectrum(x, y, z)
        prof = np.exp(-0.5 * ((np.arange(self.rows) - self.rows / 2) / 2.0) ** 2)
        img = np.outer(prof / prof.sum(), spec) + self.rng.normal(0.0, 1.0, (self.rows, spec.size))
        return np.clip(img + 100.0 / self.rows, 0, 65535).astype(np.uint16)


# ====================================================================== 스테이지
class SimStage:
    simulate = True
    BLOCKING_MOVES = False
    XY_TOLERANCE_UM = 0.2

    def __init__(self, world: SimWorld, port="SIM", max_speed=20000.0):
        self.world = world
        world.stage = self
        self.port = port
        self.is_connected = False
        self.last_error = ""
        self.max_speed = max_speed
        self.speed = 1000.0
        self.offset_x = self.offset_y = self.offset_z = 0.0
        self._lock = threading.RLock()
        self._start = (0.0, 0.0, 0.0)   # 하드웨어 좌표
        self._target = (0.0, 0.0, 0.0)
        self._t0 = time.monotonic()
        self._dur = (0.0, 0.0, 0.0)
        self._trig = {"x": 0.0, "y": 0.0, "z": 0.0}
        self._trig_origin = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.logical_x = self.logical_y = self.logical_z = 0.0
        self.commands = 0

    # 연결 --------------------------------------------------------------
    def connect(self, port_name=None):
        self.is_connected = True
        return True

    def disconnect(self):
        self.is_connected = False

    # 내부 운동 모델 ----------------------------------------------------
    def _hard_pos(self, t=None):
        t = time.monotonic() if t is None else t
        out = []
        for a in range(3):
            d = self._dur[a]
            f = 1.0 if d <= 0 else min(1.0, max(0.0, (t - self._t0) / d))
            out.append(self._start[a] + (self._target[a] - self._start[a]) * f)
        return tuple(out)

    def _offsets(self):
        return (self.offset_x, self.offset_y, self.offset_z)

    def _start_move(self, hard_target):
        with self._lock:
            now = time.monotonic()
            cur = self._hard_pos(now)
            self._start = cur
            self._target = tuple(hard_target)
            self._t0 = now
            sp = max(1e-6, min(self.speed, self.max_speed))
            self._dur = tuple(abs(t - c) / sp for t, c in zip(hard_target, cur))
            self.commands += 1
            # 위치 트리거: TO를 설정한 위치를 기준으로 간격마다 격자를 잡고, 그 축이 간격의 부호
            # 방향으로 움직이며 격자점을 지날 때마다 펄스. 새 이동이 오면 아직 안 난 펄스는 다시 계산한다.
            with self.world.lock:
                self.world.pulses = [p for p in self.world.pulses if p[0] <= now]
                for a, ax in enumerate("xyz"):
                    step = self._trig[ax]
                    dist = hard_target[a] - cur[a]
                    if step == 0 or dist == 0 or math.copysign(1, step) != math.copysign(1, dist):
                        continue
                    origin = self._trig_origin[ax]
                    k0 = math.floor((cur[a] - origin) / step + 1e-9) + 1
                    k1 = math.floor((hard_target[a] - origin) / step + 1e-9)
                    for k in range(k0, k1 + 1):
                        p = origin + k * step
                        self.world.pulses.append((now + abs(p - cur[a]) / sp, a))

    # 공개 인터페이스 (Precibeo와 같음) ---------------------------------
    def set_speed(self, speed):
        self.speed = float(speed)

    def move_to_logical(self, x, y, z, wait_ack=False):
        self.logical_x, self.logical_y, self.logical_z = float(x), float(y), float(z)
        off = self._offsets()
        self._start_move((x + off[0], y + off[1], z + off[2]))

    def move_absolute(self, x, y, z):
        self.move_to_logical(x, y, z)

    def move_relative(self, dx, dy, dz):
        x, y, z = self.get_position()
        self.move_to_logical(x + dx, y + dy, z + dz)

    def move_axis_to_logical(self, axis, target, timeout=0.5):
        x, y, z = self.target_logical()
        vals = {"x": x, "y": y, "z": z}
        vals[axis] = float(target)
        self.move_to_logical(vals["x"], vals["y"], vals["z"])
        return "SIM"

    def command_z_fast(self, z):
        x, y, _ = self.target_logical()
        self.move_to_logical(x, y, z)

    def prepare_homoepi(self):
        pass

    def start_homoepi_point(self, x, y, z):
        self.move_to_logical(x, y, z)

    def target_logical(self):
        off = self._offsets()
        return tuple(t - o for t, o in zip(self._target, off))

    def read_position(self):
        return self.get_position()

    def get_position(self):
        off = self._offsets()
        p = self._hard_pos()
        return tuple(v - o for v, o in zip(p, off))

    def get_logical_position(self):
        return self.get_position()

    def position_at(self, t):
        off = self._offsets()
        return tuple(v - o for v, o in zip(self._hard_pos(t), off))

    def query_axis_position(self, axis, timeout=0.5):
        i = "xyz".index(str(axis).lower())
        return self.get_position()[i], "SIM"

    def is_moving(self):
        return time.monotonic() < self._t0 + max(self._dur)

    def set_trigger_out(self, axis="x", value="0.0"):
        ax = str(axis).lower()
        self._trig[ax] = float(value)
        self._trig_origin[ax] = self._hard_pos()["xyz".index(ax)]
        return "SIM"

    def stop_motion(self):
        with self._lock:
            p = self._hard_pos()
            self._start = self._target = p
            self._dur = (0.0, 0.0, 0.0)
        with self.world.lock:
            now = time.monotonic()
            self.world.pulses = [q for q in self.world.pulses if q[0] <= now]

    def set_zero(self):
        p = self._hard_pos()
        self.offset_x, self.offset_y, self.offset_z = p
        self.logical_x = self.logical_y = self.logical_z = 0.0

    @property
    def hard_x(self):
        return self._hard_pos()[0]

    @property
    def hard_y(self):
        return self._hard_pos()[1]

    @property
    def hard_z(self):
        return self._hard_pos()[2]

    def check_is_indexed(self):
        return True

    def find_index(self):
        pass


# ====================================================================== 카메라
class SimCamera:
    name = "시뮬레이션 카메라"
    simulated = True

    def __init__(self, world: SimWorld, readout_s=0.002):
        self.world = world
        self.is_connected = False
        self.trigger_mode = "INTERNAL"
        self.exposure = 0.01
        self.readout_s = readout_s
        self.last_error = ""
        self._lock = threading.RLock()
        self._owner = None
        self._capturing = False
        self._buffers = 0
        self._count = 0
        self._ring = {}
        self._pending = []      # (준비 시각, (x, y, z)) — 아직 완료되지 않은 프레임
        self._t_cap = 0.0
        self._internal_emitted = 0
        self._last_accept = -1e9
        self.dropped = 0
        self.roi = (0, world.rows)
        self.binning = 1

    def connect(self):
        self.is_connected = True
        return True

    def disconnect(self):
        self.stop_capture()
        self.is_connected = False

    def claim(self):
        me = threading.get_ident()
        if self._owner not in (None, me):
            raise RuntimeError("다른 작업이 카메라를 쓰고 있습니다.")
        self._owner = me

    def release(self):
        if self._owner == threading.get_ident():
            self._owner = None

    def _foreign(self):
        return self._owner is not None and self._owner != threading.get_ident()

    @property
    def is_capturing(self):
        return self._capturing

    @property
    def buffer_count(self):
        return self._buffers

    def start_capture(self, buffer_count=None):
        with self._lock:
            if self._foreign() or not self.is_connected:
                return False
            if self._capturing:
                return True
            self._buffers = max(3, int(buffer_count or 8))
            self._capturing = True
            self._count = 0
            self._ring.clear()
            self._pending.clear()
            self._t_cap = time.monotonic()
            self._internal_emitted = 0
            with self.world.lock:
                # 캡처 시작 전에 난 펄스는 버린다 (실장비도 arm 전 펄스는 버퍼에 들어오지 않는다).
                self.world.pulses = [p for p in self.world.pulses if p[0] > self._t_cap]
            return True

    def stop_capture(self):
        with self._lock:
            self._capturing = False
            self._buffers = 0
            return True

    def set_exposure(self, s):
        self.exposure = float(s)
        return True

    def get_exposure(self):
        return self.exposure

    def set_binning(self, n):
        self.binning = int(n)
        return True

    def set_sensor_mode(self, name):
        return True

    def set_roi(self, y0, h):
        self.roi = (int(y0), int(h))
        return True

    def set_cooler(self, on):
        return True

    def get_temperature(self):
        return -20.0 + 0.05 * math.sin(time.monotonic() / 7)

    def geometry(self):
        return {"BINNING": float(self.binning), "SUBARRAYVPOS": float(self.roi[0]),
                "SUBARRAYVSIZE": float(self.roi[1])}

    def min_trigger_interval(self):
        return self.exposure + self.readout_s

    def set_trigger_mode(self, mode):
        with self._lock:
            self.trigger_mode = str(mode).upper()
            self._pending.clear()
            return True

    # 프레임 생성 --------------------------------------------------------
    def _stage_pos(self, t):
        st = self.world.stage
        return st.position_at(t) if st is not None else (0.0, 0.0, 0.0)

    def _update(self):
        """지금까지 완료된 프레임을 링 버퍼에 넣는다."""
        if not self._capturing:
            return
        now = time.monotonic()
        mode = self.trigger_mode
        if mode == "INTERNAL":
            period = max(self.exposure + self.readout_s, 0.001)
            n_total = int((now - self._t_cap) / period)
            while self._internal_emitted < n_total:
                k = self._internal_emitted
                t_mid = self._t_cap + k * period + self.exposure / 2
                self._push(self._stage_pos(t_mid))
                self._internal_emitted += 1
        elif mode == "EXTERNAL":
            with self.world.lock:
                ready = [p for p in self.world.pulses if p[0] <= now]
                self.world.pulses = [p for p in self.world.pulses if p[0] > now]
            for tp, _axis in sorted(ready):
                if tp < self._t_cap:
                    continue
                if tp - self._last_accept < self.exposure + self.readout_s - 1e-6:
                    self.dropped += 1   # 너무 빠른 트리거는 무시된다
                    continue
                self._last_accept = tp
                self._pending.append((tp + self.exposure + self.readout_s, self._stage_pos(tp + self.exposure / 2)))
        done = [p for p in self._pending if p[0] <= now]
        self._pending = [p for p in self._pending if p[0] > now]
        for _t, pos in sorted(done, key=lambda q: q[0]):
            self._push(pos)

    def _push(self, pos):
        self._count += 1
        idx = (self._count - 1) % self._buffers
        self._ring[idx] = self.world.frame(*pos)

    def _next_ready(self):
        if self.trigger_mode == "INTERNAL":
            period = max(self.exposure + self.readout_s, 0.001)
            return self._t_cap + (self._internal_emitted + 1) * period
        times = [p[0] for p in self._pending]
        if self.trigger_mode == "EXTERNAL":
            with self.world.lock:
                times += [p[0] + self.exposure + self.readout_s for p in self.world.pulses]
        return min(times) if times else None

    def wait_frame_ready(self, timeout_ms):
        deadline = time.monotonic() + timeout_ms / 1000.0
        with self._lock:
            start = self._count
        while time.monotonic() < deadline:
            with self._lock:
                self._update()
                if self._count > start:
                    return True
                nxt = self._next_ready()
            wait = 0.002 if nxt is None else max(0.0005, min(nxt - time.monotonic(), 0.01))
            time.sleep(min(wait, max(0.0, deadline - time.monotonic())))
        return False

    def wait_exposure_end(self, timeout_ms):
        time.sleep(self.exposure)
        return True

    def transfer_info(self):
        with self._lock:
            if not self._capturing:
                return None
            self._update()
            if self._count == 0:
                return (-1, 0)
            return ((self._count - 1) % self._buffers, self._count)

    def frame_at(self, index):
        with self._lock:
            f = self._ring.get(int(index))
            return None if f is None else f.copy()

    def fire_software_trigger(self):
        with self._lock:
            now = time.monotonic()
            self._pending.append((now + self.exposure + self.readout_s, self._stage_pos(now + self.exposure / 2)))
            return True

    def trigger_start(self):
        with self._lock:
            info = self.transfer_info()
            if info is None:
                raise RuntimeError("캡처 중이 아닙니다.")
            if self.trigger_mode == "SOFTWARE":
                self.fire_software_trigger()
            return info[1]

    def grab_fresh(self, timeout_ms=1000, count_before=None):
        if count_before is None:
            count_before = self.trigger_start()
        deadline = time.monotonic() + timeout_ms / 1000.0
        while time.monotonic() < deadline:
            info = self.transfer_info()
            if info and info[1] > count_before:
                return self.frame_at(info[0])
            self.wait_frame_ready(max(1, int((deadline - time.monotonic()) * 1000)))
        raise RuntimeError("새 프레임 대기 시간 초과")

    def grab_latest(self, timeout_ms=100):
        if self._foreign():
            return None
        if not self._capturing:
            return None
        if self.wait_frame_ready(timeout_ms):
            info = self.transfer_info()
            return self.frame_at(info[0]) if info else None
        return None
