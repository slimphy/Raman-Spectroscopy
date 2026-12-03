"""맵핑 엔진: ScanPlan을 장비로 실행한다. 기존 4개 탭의 측정 루프를 하나로 합쳤다.

취득 방식
- fly   : 빠른 축 등속 이동 + 스테이지 위치 트리거(TO) → 카메라 EXTERNAL.
          RTsetup ZCorrectedMappingWorker의 검증된 절차를 축에 무관하게 옮겼다:
          SP 속도 실측 보정, 줄마다 카메라 arm, 받은 프레임 수 검증, 트리거 재무장.
- hwstep: 한 칸씩 이동하고 이동 끝에 위치 트리거로 촬영 (SP가 속도를 못 바꾸는 컨트롤러).
- sw    : 이동 → (설정한 만큼 대기) → 소프트웨어 트리거 → 새 프레임 번호 확인.
- zfly  : Z 우선 스캔에서 Z를 등속으로 움직이며 Z 위치 트리거.
새로 넣은 것
- 프레임 수가 모자라거나 도착 실패한 줄은 retries 번까지 다시 찍는다. fly는 다시 찍을 때마다
  속도를 15%씩 낮추고, 낮춘 속도를 이후 줄에도 쓴다 (오류가 안 나는 최대 속도로 수렴).
- pipeline: SW 스텝에서 노출이 끝나면 판독을 기다리지 않고 다음 이동을 시작한다.

Qt와 무관하다. 워커(QThread)는 콜백으로 결과를 받는다.
"""

from __future__ import annotations

import logging
import math
import threading
import time

import numpy as np

from ..analysis.spectral import frame_to_spectrum
from ..analysis.zprofile import analyze_sweep
from .plan import ScanPlan, resolve_mode, xy_lines, z_first_points
from .zsurface import ZSurfaceModel

_LOG = logging.getLogger(__name__)


class ScanError(RuntimeError):
    pass


class ScanStopped(Exception):
    pass


class UnitFailed(RuntimeError):
    """한 줄/포인트를 다시 찍어야 하는 실패 (프레임 수 불일치, 도착 실패 등)."""

    def __init__(self, msg, received=None, expected=None):
        super().__init__(msg)
        self.received = received
        self.expected = expected


class ScanEngine:
    AXIS_REAPPROACH_BACKOFF_UM = 20.0

    def __init__(self, plan: ScanPlan, camera, stage, store, setup, waves,
                 on_unit=None, on_status=None, on_progress=None, stop_event=None):
        self.plan = plan
        self.cam = camera
        self.stage = stage
        self.store = store
        self.caps = setup["caps"]
        self.limits = setup["limits"]
        self.waves = np.asarray(waves, dtype=float)
        self.on_unit = on_unit or (lambda *a: None)
        self.on_status = on_status or (lambda s: None)
        self.on_progress = on_progress or (lambda done, total: None)
        self.stop_event = stop_event or threading.Event()
        self.mode, problem = resolve_mode(plan, self.caps)
        if problem:
            raise ScanError(problem)
        self.surface = (ZSurfaceModel.from_dict(plan.surface_model)
                        if plan.z_ref == "surface" and plan.surface_model else None)
        self.clamped = 0
        self.speed_factor = 1.0        # fly 재측정 때 낮춘 속도 비율
        self.fly_cmd_ratio = None      # 보정된 SP 명령값 / 원하는 속도
        self.fly_unavailable = False   # SP가 속도를 못 바꾸면 hwstep으로
        self.camera_mode = None
        self.timing = []

    # ================================================================ 공통
    def _check_stop(self):
        if self.stop_event.is_set():
            raise ScanStopped()

    def _sleep(self, s):
        end = time.monotonic() + max(0.0, s)
        while True:
            self._check_stop()
            left = end - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(0.02, left))

    def _speed(self, v):
        v = max(0.01, min(float(v), float(self.limits.get("max_speed_um_s", 1e9))))
        self.stage.set_speed(v)
        return v

    def _base_z(self, x, y, track_center=None):
        if self.plan.z_ref == "surface" and self.surface is not None:
            return self.surface.evaluate_scalar(x, y)
        if self.plan.z_ref == "track":
            return track_center
        return self.plan.z_fixed

    def _z(self, x, y, rel, track_center=None):
        z = self._base_z(x, y, track_center) + rel
        if self.plan.z_ref == "surface":
            q = float(self.limits.get("z_command_quantum_um", 0.1))
            if q > 0:
                z = round(z / q) * q
        lo, hi = self.plan.z_limits
        if z < lo or z > hi:
            self.clamped += 1
            z = min(max(z, lo), hi)
        return float(z)

    def _spectrum(self, frame):
        s = frame_to_spectrum(frame)
        if s.size != self.waves.size:
            raise ScanError(f"카메라 스펙트럼 폭({s.size})이 파수축({self.waves.size})과 다릅니다. "
                            "ROI·비닝 또는 보정을 확인하세요.")
        return s.astype(np.float32)

    # ================================================================ 실행
    def run(self):
        plan = self.plan
        cam, stage = self.cam, self.stage
        outcome = "error"
        start_pos = None
        cam.claim()
        self.store.acquire()
        try:
            try:
                start_pos = stage.get_position()
            except Exception:
                start_pos = None
            self._prepare_camera()
            self.store.status("running", mode=self.mode, camera_mode=self.camera_mode)
            self.on_status(f"취득 방식: {self.mode} · 카메라 {self.camera_mode}")
            if plan.order == "z":
                self._run_z_first()
            else:
                self._run_xy_first()
            outcome = "completed"
        except ScanStopped:
            outcome = "stopped"
        finally:
            self._cleanup(outcome, start_pos)
        return outcome

    def _prepare_camera(self):
        cam = self.cam
        cam.stop_capture()
        if not cam.set_exposure(self.plan.exposure):
            raise ScanError("카메라 노출 시간 설정 실패")
        if self.mode in ("fly", "zfly", "hwstep"):
            if not cam.set_trigger_mode("EXTERNAL"):
                raise ScanError("카메라를 외부 트리거 모드로 바꾸지 못했습니다.")
            self.camera_mode = "EXTERNAL"
        else:
            if cam.set_trigger_mode("SOFTWARE"):
                self.camera_mode = "SOFTWARE"
            elif cam.set_trigger_mode("INTERNAL"):
                # 소프트웨어 트리거가 안 되면 연속 취득에서 '새 프레임'만 쓴다. 이동 중 시작된 노출이
                # 섞일 수 있으므로 settle 대기를 노출 시간 이상으로 둔다.
                self.camera_mode = "INTERNAL"
                self.plan.settle_s = max(self.plan.settle_s, self.plan.exposure)
            else:
                raise ScanError("카메라 트리거 모드 설정 실패")
            if not cam.start_capture(16):
                raise ScanError("카메라 캡처 시작 실패")

    def _cleanup(self, outcome, start_pos):
        cam, stage = self.cam, self.stage

        def safe(label, fn):
            try:
                fn()
            except Exception as exc:
                _LOG.warning("정리 실패 (%s): %s", label, exc)

        if outcome != "completed":
            safe("이동 정지", stage.stop_motion)
        for ax in ("x", "y", "z"):
            if self.caps.get(f"{ax}_trigger_out"):
                safe("트리거 끄기", lambda a=ax: stage.set_trigger_out(axis=a, value="0"))
        safe("속도 복원", lambda: self._speed(self.plan.travel_speed))
        safe("캡처 정지", cam.stop_capture)
        safe("내부 트리거 복귀", lambda: cam.set_trigger_mode("INTERNAL"))
        safe("카메라 반환", cam.release)
        if outcome == "completed" and self.plan.return_home and start_pos is not None:
            safe("시작 위치 복귀", lambda: stage.move_to_logical(*start_pos, wait_ack=True))
        extra = {"clamped": self.clamped}
        safe("상태 저장", lambda: self.store.status(outcome, **extra))
        safe("잠금 해제", self.store.release)
        if self.clamped:
            self.on_status(f"⚠ Z 안전 범위로 제한한 지점 {self.clamped}개")

    # ================================================================ XY 우선
    def _run_xy_first(self):
        plan = self.plan
        xs, ys, zrel = plan.xs, plan.ys, plan.z_rel
        lines = xy_lines(plan)
        done = set(self.store.completed())
        total = len(lines)
        self.on_progress(len(done), total)
        self._speed(plan.travel_speed)
        for line in lines:
            if line.index in done:
                continue
            self._check_stop()
            lx, ly = xs[line.ix], ys[line.iy]
            lz = np.array([self._z(x, y, zrel[line.iz]) for x, y in zip(lx, ly)])
            t0 = time.monotonic()
            frames, attempts, how = self._with_retries(lambda: self._acquire_line(line, lx, ly, lz),
                                                       f"{line.index + 1}번째 줄")
            spectra = np.stack([self._spectrum(f) for f in frames])
            dt = time.monotonic() - t0
            arrays = {"ix": line.ix, "iy": line.iy, "iz": np.full(line.ix.size, line.iz),
                      "x": lx, "y": ly, "z": lz, "spectra": spectra}
            meta = {"unit": line.index, "forward": line.forward, "attempts": attempts, "how": how,
                    "seconds": dt, "ms_per_point": dt / len(frames) * 1000.0}
            self.store.commit(line.index, arrays, meta)
            self.timing.append(meta["ms_per_point"])
            self.on_unit(line.index, arrays, meta)
            self.on_progress(len(done) + 1, total)
            done.add(line.index)

    def _with_retries(self, fn, label):
        last = None
        for attempt in range(1, self.plan.retries + 2):
            self._check_stop()
            try:
                frames, how = fn()
                return frames, attempt, how
            except UnitFailed as exc:
                last = exc
                self.on_status(f"⚠ {label} 다시 찍기 ({attempt}/{self.plan.retries + 1}): {exc}")
                _LOG.warning("%s 재측정 %d: %s", label, attempt, exc)
                if self.mode in ("fly", "zfly") and exc.expected:
                    # 받은 프레임 비율만큼(여유 10%) 속도를 낮춘다. 낮춘 속도는 이후 줄에도 쓴다.
                    frac = (exc.received or 0) / exc.expected
                    self.speed_factor *= min(0.85, 0.9 * frac) if frac > 0 else 0.5
                    self.on_status(f"fly 속도를 {self.speed_factor * 100:.0f}%로 낮춥니다.")
        raise ScanError(f"{label}: {self.plan.retries + 1}번 시도했지만 실패했습니다. 마지막 오류: {last}")

    def _acquire_line(self, line, lx, ly, lz):
        if self.mode == "sw":
            return self._line_sw(lx, ly, lz), "sw"
        return self._line_triggered(line, lx, ly, lz)

    # ---------------------------------------------------------------- SW 스텝
    def _grab(self, timeout_ms, count_before=None):
        try:
            return self.cam.grab_fresh(timeout_ms, count_before)
        except Exception as exc:
            raise UnitFailed(f"카메라: {exc}") from exc

    def _grab_avg(self, timeout_ms):
        n = max(1, int(self.plan.n_avg))
        if n == 1:
            return self._grab(timeout_ms)
        acc = None
        for _ in range(n):
            f = self._grab(timeout_ms).astype(np.float64)
            acc = f if acc is None else acc + f
        return acc / n

    def _line_sw(self, lx, ly, lz):
        plan = self.plan
        timeout = int(max(1000, plan.exposure * 3000 + 500))
        self._goto_verified(lx[0], ly[0], lz[0])
        frames = []
        n = len(lx)
        settle = float(plan.settle_s)
        pipelined = plan.pipeline and plan.n_avg == 1 and hasattr(self.cam, "wait_exposure_end")
        for k in range(n):
            self._check_stop()
            if k > 0 and not pipelined:
                self._move(lx[k], ly[k], lz[k])
            if settle > 0 and (k > 0 or not pipelined):
                self._sleep(settle)
            if pipelined:
                # 노출이 끝나면 곧바로 다음 위치로 출발하고, 그동안 이 프레임을 받는다.
                try:
                    before = self.cam.trigger_start()
                except Exception as exc:
                    raise UnitFailed(f"카메라: {exc}") from exc
                self.cam.wait_exposure_end(timeout)
                if k + 1 < n:
                    self._move(lx[k + 1], ly[k + 1], lz[k + 1])
                frames.append(self._grab(timeout, before))
            else:
                frames.append(self._grab_avg(timeout))
        return frames

    def _move(self, x, y, z):
        last = None
        for attempt in range(2):
            try:
                self.stage.move_to_logical(float(x), float(y), float(z), wait_ack=False)
                return
            except Exception as exc:
                last = exc
                reconnect = getattr(self.stage, "reconnect", None)
                if not getattr(self.stage, "is_connected", True) and reconnect is not None:
                    reconnect("맵핑 이동")
                self._sleep(0.1)
        raise UnitFailed(f"이동 실패: {last}")

    # ---------------------------------------------------------------- 위치 트리거 (fly / hwstep)
    def _trigger_period(self):
        exp = self.plan.exposure
        margin = float(self.limits.get("fly_margin_s", 0.02))
        cam_min = self.cam.min_trigger_interval() if hasattr(self.cam, "min_trigger_interval") else None
        period = exp + margin
        if cam_min:
            period = max(period, cam_min + margin / 2)
        return period / max(0.05, self.speed_factor)

    def _line_triggered(self, line, lx, ly, lz):
        plan, stage, cam = self.plan, self.stage, self.cam
        ax = plan.fast_axis
        ai = "xyz".index(ax)
        pos = lx if ax == "x" else ly
        n = len(pos)
        step = abs(float(plan.x[2] if ax == "x" else plan.y[2]))
        d = 1.0 if line.forward else -1.0
        other = (ly[0] if ax == "x" else lx[0])

        def xyz(p, z):
            return (p, other, z) if ax == "x" else (other, p, z)

        period = self._trigger_period()
        frame_timeout = int(max(1000, (period + 1.0) * 1000))
        buffers = n + 8

        # 줄 사이 이동 중에는 트리거를 끈다. 단방향에서는 반대 방향 펄스를 한 번 내서 재무장한다.
        if plan.unidirectional and line.index > 0 and n > 1:
            cx, cy, cz = stage.get_position()
            stage.set_trigger_out(axis=ax, value=f"{-d * step:.3f}")
            self._speed(plan.travel_speed)
            kick = [cx, cy, cz]
            kick[ai] -= d * step
            stage.move_to_logical(*kick, wait_ack=True)
            self._sleep(step / max(plan.travel_speed, 1.0) + 0.05)
        stage.set_trigger_out(axis=ax, value="0")
        self._speed(plan.travel_speed)
        prep = pos[0] - d * step
        self._goto_verified(*xyz(prep, lz[0]))

        use_fly = (self.mode == "fly" and not self.fly_unavailable and n > 1)
        if use_fly and self.fly_cmd_ratio is None:
            self._calibrate_fly(ax, prep, pos[-1], xyz, lz[0], step / period, step)
            use_fly = not self.fly_unavailable

        stage.set_trigger_out(axis=ax, value=f"{-d * step:.3f}")
        self._sleep(0.02)
        if not cam.start_capture(buffers):
            raise UnitFailed("카메라 외부 트리거 arm 실패")
        try:
            self._sleep(0.05)
            info = cam.transfer_info()
            if info is None:
                raise UnitFailed("카메라 프레임 번호 읽기 실패")
            base = info[1]
            stage.set_trigger_out(axis=ax, value=f"{d * step:.3f}")
            received = 0
            if use_fly:
                want = step / period
                self._speed(want * self.fly_cmd_ratio)
                stage.move_to_logical(*xyz(pos[-1], lz[0]), wait_ack=False)
                while received < n:
                    self._check_stop()
                    if not cam.wait_frame_ready(frame_timeout):
                        break
                    info = cam.transfer_info()
                    if info is None:
                        break
                    received = max(0, info[1] - base)
                    # 다음 촬영 지점의 Z로 갱신 (보정면 따라가기)
                    if 0 < received < n and abs(lz[received] - lz[received - 1]) > 1e-9:
                        stage.move_to_logical(*xyz(pos[-1], lz[received]), wait_ack=False)
                how = "fly"
            else:
                cur = prep
                for k in range(n):
                    self._check_stop()
                    if k > 0 and abs(lz[k] - lz[k - 1]) > 1e-9:
                        stage.move_to_logical(*xyz(cur, lz[k]), wait_ack=True)
                        self._sleep(max(self.plan.settle_s, 0.02))
                    stage.move_to_logical(*xyz(pos[k], lz[k]), wait_ack=False)
                    if not cam.wait_frame_ready(frame_timeout):
                        break
                    info = cam.transfer_info()
                    if info is None:
                        break
                    received = max(0, info[1] - base)
                    cur = pos[k]
                how = "hwstep"
            info = cam.transfer_info()
            if info is not None:
                received = max(0, info[1] - base)
            if received != n or info is None:
                raise UnitFailed(f"트리거 프레임 {received}/{n}", received, n)
            newest = info[0]
            first = (newest - n + 1) % buffers
            frames = [cam.frame_at((first + k) % buffers) for k in range(n)]
            if any(f is None for f in frames):
                raise UnitFailed("프레임 버퍼 읽기 실패")
            return frames, how
        finally:
            cam.stop_capture()
            stage.set_trigger_out(axis=ax, value="0")
            self._speed(self.plan.travel_speed)

    def _calibrate_fly(self, ax, start, end, xyz, z, desired, step):
        """RP 도달 시간으로 SP 명령값을 보정한다 (RTsetup _calibrate_fly_speed를 축 일반화).

        컨트롤러의 SP 명령과 실제 속도가 비례하지 않을 수 있어서, 실제로 움직여 재고 고친다.
        명령을 5배 줄여도 실제 속도가 그대로면 SP가 듣지 않는 것으로 보고 hwstep으로 바꾼다.
        """
        span = abs(end - start)
        if span < max(200.0, step * 3.0) or getattr(self.stage, "simulate", False) and span < 1000:
            self.fly_cmd_ratio = 1.0
            return
        dist = min(span, max(step * 10.0, min(5000.0, span * 0.5)))
        d = 1.0 if end >= start else -1.0
        test = start + d * dist
        cmd = desired
        prev = None
        last_safe = None
        for attempt in range(6):
            self._speed(cmd)
            t0 = time.monotonic()
            self.stage.move_to_logical(*xyz(test, z), wait_ack=False)
            ok, _ = self._wait_target(xyz(test, z), max(10.0, min(120.0, dist / desired * 5 + 5)),
                                      max(0.2, min(1.0, step * 0.01)))
            el = time.monotonic() - t0
            measured = dist / el if ok and el > 0 else None
            self._speed(self.plan.travel_speed)
            self.stage.move_to_logical(*xyz(start, z), wait_ack=True)
            back, actual = self._wait_target(xyz(start, z), 60.0, max(0.2, min(1.0, step * 0.01)))
            if not back:
                raise UnitFailed(f"속도 보정 후 시작점 복귀 실패: {actual}")
            _LOG.info("fly 속도 보정 %d: SP=%.4f, 측정=%s", attempt + 1, cmd, measured)
            if not measured:
                break
            if prev is not None and cmd <= prev[0] * 0.2 and measured >= prev[1] * 0.8:
                self.fly_unavailable = True
                self.on_status("⚠ SP로 속도가 바뀌지 않아 HW 트리거 스텝으로 바꿉니다.")
                return
            prev = (cmd, measured)
            ratio = measured / desired
            if measured <= desired * 1.05:
                last_safe = cmd
            if 0.5 <= ratio <= 1.05:
                self.fly_cmd_ratio = cmd / desired
                self.on_status(f"fly 속도 보정: 목표 {desired:.1f} µm/s, 측정 {measured:.1f} µm/s")
                return
            cmd = max(0.001, min(8000.0, cmd * max(0.02, min(4.0, 1.0 / ratio))))
        if last_safe is not None:
            self.fly_cmd_ratio = last_safe / desired
        else:
            self.fly_unavailable = True
            self.on_status("⚠ fly 속도 보정 실패 → HW 트리거 스텝으로 바꿉니다.")

    # ---------------------------------------------------------------- 도착 확인
    def _wait_target(self, target, timeout, xy_tol, z_tol=None):
        z_tol = float(self.limits.get("z_tolerance_um", 0.1)) if z_tol is None else z_tol
        deadline = time.monotonic() + max(1.0, timeout)
        last = None
        while time.monotonic() < deadline:
            self._check_stop()
            try:
                p = self.stage.read_position()
                if p is not None and len(p) == 3 and all(map(math.isfinite, p)):
                    last = tuple(map(float, p))
                    if (abs(last[0] - target[0]) <= xy_tol and abs(last[1] - target[1]) <= xy_tol
                            and abs(last[2] - target[2]) <= z_tol):
                        return True, last
            except Exception as exc:
                _LOG.debug("위치 조회 실패: %s", exc)
            time.sleep(0.05)
        return False, last

    def _goto_verified(self, x, y, z):
        """줄(포인트) 시작점으로 이동하고 축마다 실측으로 도착을 확인한다.

        RTsetup Z 보정 맵핑의 절차: 셋 축을 함께 보내고, 실측이 허용치 밖인 축만 다시 보낸다.
        스틱슬립 축은 상대 스텝 보정 → 물러났다가 같은 방향으로 재진입 순서로 잔차를 없앤다.
        """
        stage = self.stage
        xy_tol = float(getattr(stage, "XY_TOLERANCE_UM", self.limits.get("xy_tolerance_um", 0.5)))
        z_tol = float(self.limits.get("z_tolerance_um", 0.1))
        try:
            frm = stage.get_position()
        except Exception:
            frm = (x, y, z)
        self._speed(self.plan.travel_speed)
        self._move(x, y, z)
        for axis, target, start, tol in (("x", x, frm[0], xy_tol), ("y", y, frm[1], xy_tol),
                                         ("z", z, frm[2], z_tol)):
            dist = abs(float(target) - float(start))
            timeout = max(5.0, min(180.0, dist / max(self.plan.travel_speed, 1.0) * 3.0 + 5.0))
            ok, actual = self._move_axis_with_retry(axis, float(target), timeout, tol)
            if not ok:
                raise UnitFailed(f"{axis.upper()}축 시작점 미도달: 목표 {target:.3f}, 실측 {actual}")

    def _move_axis_with_retry(self, axis, target, timeout, tol, retries=2):
        stage = self.stage
        eps = float(getattr(stage, "JOG_MIN_STEP_UM", 0.01))
        last = None
        for attempt in range(1, retries + 1):
            if attempt > 1:
                stage.move_axis_to_logical(axis, target, timeout=0.5)
            deadline = time.monotonic() + timeout
            prev, stable = None, 0
            while time.monotonic() < deadline:
                self._check_stop()
                try:
                    pos, _raw = stage.query_axis_position(axis, timeout=0.5)
                except Exception:
                    pos = None
                if pos is not None:
                    last = float(pos)
                    if abs(last - target) <= tol:
                        return True, last
                    # 목표 밖인데 위치가 멈췄으면 남은 시간을 기다리지 않고 보정으로 넘어간다.
                    if prev is not None and abs(last - prev) < eps:
                        stable += 1
                        if stable >= 3:
                            break
                    else:
                        stable = 0
                    prev = last
                time.sleep(0.05)
            corrector = getattr(stage, "correct_axis_residual", None)
            if corrector is not None and axis in ("x", "y"):
                try:
                    ok, p = corrector(axis, target, tol)
                    if p is not None:
                        last = p
                    if ok:
                        return True, last
                except Exception as exc:
                    _LOG.warning("잔차 보정 실패: %s", exc)
            if axis in ("x", "y") and getattr(stage, "BLOCKING_MOVES", False):
                ok, p = self._reapproach(axis, target, tol)
                if p is not None:
                    last = p
                if ok:
                    return True, last
        return False, last

    def _reapproach(self, axis, target, tol):
        """목표에서 물러났다가 같은 방향으로 재진입 (스틱슬립 잔차 제거)."""
        back = self.AXIS_REAPPROACH_BACKOFF_UM
        for direction in (-1.0, 1.0):
            try:
                self.stage.move_axis_to_logical(axis, target + direction * back, timeout=0.5)
                self._sleep(0.25)
                self.stage.move_axis_to_logical(axis, target, timeout=0.5)
                self._sleep(0.25)
                pos, _ = self.stage.query_axis_position(axis, timeout=0.75)
            except Exception as exc:
                _LOG.warning("재진입 실패: %s", exc)
                return False, None
            if pos is not None and abs(float(pos) - target) <= tol:
                return True, float(pos)
        return False, None

    # ================================================================ Z 우선
    def _run_z_first(self):
        plan, stage = self.plan, self.stage
        xs, ys, zrel = plan.xs, plan.ys, plan.z_rel
        points = z_first_points(plan)
        done = set(self.store.completed())
        total = len(points)
        self.on_progress(len(done), total)
        prepare = getattr(stage, "prepare_homoepi", None)
        if prepare is not None:
            prepare()  # Precibeo: Z Reference가 잡혀 있는지 확인
        self._speed(plan.travel_speed)

        center, forward = float(plan.track_start), True
        if done:
            _a, meta = self.store.load(max(done))
            center = float(meta.get("next_center", center))
            forward = bool(meta.get("next_forward", forward))
        want_interface = plan.track_update == "surface+interface" or plan.interface_band is not None

        for k, ix, iy in points:
            if k in done:
                continue
            self._check_stop()
            x, y = float(xs[ix]), float(ys[iy])
            ref = self._base_z(x, y, center)
            zs = np.array([ref + r for r in zrel])
            lo, hi = plan.z_limits
            if zs.min() < lo - 1e-9 or zs.max() > hi + 1e-9:
                raise ScanError(f"X={x:.3f}, Y={y:.3f}의 Z 스윕 [{zs.min():.3f}, {zs.max():.3f}]이 "
                                f"안전 범위 [{lo}, {hi}]를 벗어납니다. 기준 Z·범위·안전 범위를 확인하세요.")
            sweep = zs if forward else zs[::-1]
            t0 = time.monotonic()
            frames, attempts, how = self._with_retries(lambda: self._acquire_sweep(x, y, sweep),
                                                       f"X={x:.2f}, Y={y:.2f} Z 스윕")
            spectra = np.stack([self._spectrum(f) for f in frames])
            order = np.argsort(sweep)
            z_sorted, spectra = sweep[order], spectra[order]
            res = analyze_sweep(z_sorted, spectra, self.waves, plan.surface_rule,
                                plan.interface_band if want_interface else None)
            updated = False
            if plan.z_ref == "track":
                cand = res["surface_z"]
                ok = res["surface_ok"] and (plan.track_update != "surface+interface" or res["interface_ok"])
                if ok and abs(cand - center) <= plan.track_max_jump:
                    center, updated = float(cand), True
            forward = not forward
            dt = time.monotonic() - t0
            arrays = {"ix": np.array([ix]), "iy": np.array([iy]), "x": np.array([x]), "y": np.array([y]),
                      "z": z_sorted, "spectra": spectra, "signal": np.asarray(res["signal"], dtype=np.float32)}
            meta = {"unit": k, "ref_z": ref, "surface_z": res["surface_z"], "surface_ok": res["surface_ok"],
                    "surface_reason": res["surface_reason"], "interface_z": res["interface_z"],
                    "thickness": res["thickness"], "track_updated": updated, "next_center": center,
                    "next_forward": forward, "attempts": attempts, "how": how, "seconds": dt,
                    "ms_per_point": dt / len(frames) * 1000.0}
            self.store.commit(k, arrays, meta)
            self.timing.append(meta["ms_per_point"])
            self.on_unit(k, arrays, meta)
            self.on_progress(len(done) + 1, total)
            done.add(k)

    def _acquire_sweep(self, x, y, zs):
        if self.mode == "zfly" and len(zs) > 1:
            return self._sweep_zfly(x, y, zs), "zfly"
        return self._sweep_sw(x, y, zs), "sw"

    def _sweep_sw(self, x, y, zs):
        plan, stage = self.plan, self.stage
        timeout = int(max(1000, plan.exposure * 3000 + 500))
        self._goto_verified(x, y, zs[0])
        fast_z = getattr(stage, "command_z_fast", None)
        frames = []
        for i, z in enumerate(zs):
            self._check_stop()
            if i:
                # 기존 Homoepi 고속 경로: Z 명령만 보내고 도착 조회 없이 바로 촬영 (저장 Z는 명령값)
                if fast_z is not None:
                    try:
                        fast_z(float(z))
                    except Exception as exc:
                        raise UnitFailed(f"Z 명령 실패: {exc}") from exc
                else:
                    self._move(x, y, z)
                if plan.settle_s > 0:
                    self._sleep(plan.settle_s)
            frames.append(self._grab_avg(timeout))
        return frames

    def _sweep_zfly(self, x, y, zs):
        plan, stage, cam = self.plan, self.stage, self.cam
        n = len(zs)
        step = abs(float(plan.z_sweep[2]))
        d = 1.0 if zs[-1] >= zs[0] else -1.0
        period = self._trigger_period()
        timeout = int(max(1000, (period + 1.0) * 1000))
        buffers = n + 8
        stage.set_trigger_out(axis="z", value="0")
        self._goto_verified(x, y, zs[0] - d * step)
        stage.set_trigger_out(axis="z", value=f"{-d * step:.3f}")
        self._sleep(0.02)
        if not cam.start_capture(buffers):
            raise UnitFailed("카메라 외부 트리거 arm 실패")
        try:
            self._sleep(0.05)
            info = cam.transfer_info()
            if info is None:
                raise UnitFailed("카메라 프레임 번호 읽기 실패")
            base = info[1]
            stage.set_trigger_out(axis="z", value=f"{d * step:.3f}")
            self._speed(step / period)
            stage.move_to_logical(x, y, float(zs[-1]), wait_ack=False)
            received = 0
            while received < n:
                self._check_stop()
                if not cam.wait_frame_ready(timeout):
                    break
                info = cam.transfer_info()
                if info is None:
                    break
                received = max(0, info[1] - base)
            info = cam.transfer_info()
            if info is not None:
                received = max(0, info[1] - base)
            if received != n or info is None:
                raise UnitFailed(f"Z 트리거 프레임 {received}/{n}", received, n)
            first = (info[0] - n + 1) % buffers
            frames = [cam.frame_at((first + k) % buffers) for k in range(n)]
            if any(f is None for f in frames):
                raise UnitFailed("프레임 버퍼 읽기 실패")
            return frames
        finally:
            cam.stop_capture()
            stage.set_trigger_out(axis="z", value="0")
            self._speed(plan.travel_speed)

    # ================================================================ 기준점 초점 (보정면·시험 스윕)
    def focus_points(self, points, start_z, on_point=None, track=True):
        """points: [(x, y), ...]. 각 점에서 start_z(추적 시 직전 표면) + z_sweep 범위를 스윕해 표면을 찾는다.

        저장소 없이 돈다. 결과: [(x, y, z배열, 신호, analyze_sweep 결과), ...]
        """
        plan = self.plan
        out = []
        self.cam.claim()
        try:
            self._prepare_camera()
            self._speed(plan.travel_speed)
            center = float(start_z)
            zrel = plan.z_rel
            for i, (x, y) in enumerate(points):
                self._check_stop()
                zs = np.array([center + r for r in zrel])
                lo, hi = plan.z_limits
                zs = np.clip(zs, lo, hi)
                frames, _a, _how = self._with_retries(lambda: self._acquire_sweep(x, y, zs), f"기준점 {i + 1}")
                spectra = np.stack([self._spectrum(f) for f in frames])
                o = np.argsort(zs)
                res = analyze_sweep(zs[o], spectra[o], self.waves, plan.surface_rule, None)
                out.append((x, y, zs[o], res["signal"], res))
                if on_point is not None:
                    on_point(i, x, y, zs[o], res)
                if track and res["surface_ok"]:
                    center = float(res["surface_z"])
        except ScanStopped:
            pass
        finally:
            for ax in ("x", "y", "z"):
                if self.caps.get(f"{ax}_trigger_out"):
                    try:
                        self.stage.set_trigger_out(axis=ax, value="0")
                    except Exception:
                        pass
            try:
                self._speed(plan.travel_speed)
            except Exception:
                pass
            self.cam.stop_capture()
            self.cam.set_trigger_mode("INTERNAL")
            self.cam.release()
        return out
