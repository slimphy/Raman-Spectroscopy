"""맵핑 계획(ScanPlan)과 경로 계산. Qt·장비와 무관한 순수 코드라 단위 테스트로 고정한다.

좌표 규칙
- 모든 좌표는 스테이지 논리 좌표(µm).
- Z 값은 '기준 Z 대비' 상대값으로 받는다. 기준 Z는 z_ref로 정한다:
    fixed   : 고정 절대 Z
    surface : 보정면 (기준점에서 표면을 찾아 맞춘 면)
    track   : 포인트마다 표면 추적 (Z 우선 스캔에서만)
- 저장 배열은 항상 (Z평면, Y, X) 인덱스를 쓴다. 빠른 축이 무엇이든 같다.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

MODES = ("auto", "fly", "hwstep", "sw")


def axis_values(start, end, step):
    if step <= 0 or end < start - 1e-12:
        return np.array([], dtype=float)
    n = int(math.floor((end - start) / step + 1e-9)) + 1
    return start + step * np.arange(n)


@dataclass
class ScanPlan:
    x: tuple = (-20.0, 20.0, 1.0)            # 시작, 끝, 간격
    y: tuple = (-15.0, 15.0, 1.0)
    order: str = "xy"                        # "xy" (XY 우선) | "z" (Z 우선, 포인트마다 Z 스윕)
    z_ref: str = "fixed"                     # "fixed" | "surface" | "track"
    z_fixed: float = 0.0
    z_offset: float = 0.0                    # XY 우선 단일 평면: 기준 대비 Z
    z_stack: Optional[tuple] = None          # XY 우선 Z-stack: (시작, 끝, 간격) 기준 대비
    z_sweep: tuple = (-5.0, 15.0, 0.5)       # Z 우선: (시작, 끝, 간격) 기준 대비
    track_start: float = 0.0
    track_update: str = "surface"            # "surface" | "surface+interface"
    track_max_jump: float = 2.0
    surface_rule: dict = field(default_factory=lambda: {"method": "peak", "band": [520.7, 14.0],
                                                        "min_contrast": 0.2})
    surface_model: Optional[dict] = None     # ZSurfaceModel.to_dict()
    mode: str = "auto"
    fast_axis: str = "x"
    unidirectional: bool = False
    retries: int = 2
    exposure: float = 0.01
    n_avg: int = 1
    pipeline: bool = False                   # SW 스텝: 노출이 끝나면 판독을 기다리지 않고 다음 이동
    z_limits: tuple = (-50.0, 50.0)
    travel_speed: float = 1000.0             # 행 사이 이동·복귀 속도 (µm/s)
    settle_s: float = 0.005
    return_home: bool = False
    save_raw: bool = True
    name: str = "scan"
    interface_band: tuple = (975.0, 50.0)    # 두께(계면) 분석용 밴드 — 기존 Homoepi 950–1000

    # ------------------------------------------------------------ 축
    @property
    def xs(self):
        return axis_values(*self.x)

    @property
    def ys(self):
        return axis_values(*self.y)

    @property
    def z_rel(self):
        """XY 우선: 평면들의 기준 대비 Z. Z 우선: 스윕 Z."""
        if self.order == "z":
            return axis_values(*self.z_sweep)
        if self.z_stack:
            return axis_values(*self.z_stack)
        return np.array([float(self.z_offset)])

    @property
    def shape(self):
        nz = 1 if self.order == "z" else len(self.z_rel)
        return (nz, len(self.ys), len(self.xs))

    def n_spectra(self):
        nz, ny, nx = self.shape
        return nx * ny * (len(self.z_rel) if self.order == "z" else nz)

    def validate(self):
        problems = []
        if len(self.xs) == 0 or len(self.ys) == 0:
            problems.append("X·Y의 시작·끝·간격을 확인하세요 (끝이 시작보다 커야 합니다).")
        if len(self.z_rel) == 0:
            problems.append("Z의 끝이 시작보다 커야 합니다 (기준 대비 값).")
        if self.order == "z" and len(self.z_rel) < 4:
            problems.append("Z 스윕 지점이 최소 4개 필요합니다.")
        if self.z_ref == "track" and self.order != "z":
            problems.append("표면 추적은 Z 우선 스캔에서만 쓸 수 있습니다.")
        if self.z_ref == "surface" and not self.surface_model:
            problems.append("보정면이 없습니다. 기준점을 측정하거나 파일에서 불러오세요.")
        if self.exposure <= 0:
            problems.append("노출 시간을 확인하세요.")
        if self.z_limits[0] >= self.z_limits[1]:
            problems.append("Z 안전 범위를 확인하세요.")
        return problems

    # ------------------------------------------------------------ 직렬화
    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        for k in ("x", "y", "z_sweep", "z_limits", "interface_band"):
            if k in known and known[k] is not None:
                known[k] = tuple(known[k])
        if known.get("z_stack") is not None:
            known["z_stack"] = tuple(known["z_stack"])
        return cls(**known)


# ====================================================================== 취득 방식
def resolve_mode(plan: ScanPlan, caps: dict):
    """(실제 방식, 문제 설명 또는 None). 방식: fly | zfly | hwstep | sw"""
    if plan.order == "z":
        has = caps.get("z_trigger_out", False)
        if plan.mode == "auto":
            return ("zfly" if has else "sw"), None
        if plan.mode in ("fly", "hwstep"):
            return ("zfly", None) if has else ("zfly", "이 셋업은 Z축 위치 트리거 출력이 없습니다.")
        return "sw", None
    fast = plan.fast_axis
    has = caps.get(f"{fast}_trigger_out", False)
    if plan.mode == "auto":
        return ("fly" if has else "sw"), None
    if plan.mode in ("fly", "hwstep") and not has:
        return plan.mode, f"이 셋업은 {fast.upper()}축 위치 트리거 출력이 없습니다."
    return plan.mode, None


# ====================================================================== 경로
@dataclass
class Line:
    """XY 우선 스캔의 한 줄 (빠른 축을 따라 측정)."""
    index: int        # 실행 순서 (재개 기준)
    iz: int           # Z 평면 인덱스
    outer: int        # 느린 축 인덱스
    forward: bool     # 빠른 축 + 방향이면 True
    ix: np.ndarray    # 측정 순서대로의 X 인덱스
    iy: np.ndarray


def xy_lines(plan: ScanPlan):
    nx, ny = len(plan.xs), len(plan.ys)
    lines = []
    k = 0
    for iz in range(len(plan.z_rel) if plan.order == "xy" else 1):
        n_outer = ny if plan.fast_axis == "x" else nx
        n_inner = nx if plan.fast_axis == "x" else ny
        for o in range(n_outer):
            # 단방향이면 모든 줄을 + 방향으로. 아니면 줄마다 방향을 바꾼다 (평면마다 이어서).
            forward = True if plan.unidirectional else (k % 2 == 0)
            inner = np.arange(n_inner) if forward else np.arange(n_inner)[::-1]
            if plan.fast_axis == "x":
                ix, iy = inner, np.full(n_inner, o)
            else:
                ix, iy = np.full(n_inner, o), inner
            lines.append(Line(k, iz, o, forward, ix, iy))
            k += 1
    return lines


def z_first_points(plan: ScanPlan):
    """Z 우선 스캔의 XY 방문 순서: [(순서, ix, iy), ...] (ㄹ자 또는 단방향)."""
    out = []
    k = 0
    for line in xy_lines(ScanPlan.from_dict({**plan.to_dict(), "order": "z"})):
        for ix, iy in zip(line.ix, line.iy):
            out.append((k, int(ix), int(iy)))
            k += 1
    return out


def estimate_seconds(plan: ScanPlan, caps: dict, limits: dict):
    """대략적인 예상 시간 (초). 실측 타이밍이 쌓이면 그 값으로 바꾼다."""
    mode, _ = resolve_mode(plan, caps)
    exp = plan.exposure
    blocking = caps.get("blocking_moves", False)
    margin = limits.get("fly_margin_s", 0.02)
    if mode in ("fly", "zfly"):
        per_pt = exp + margin + 0.004
        per_line = 0.6
    elif mode == "hwstep":
        per_pt = exp + 0.03
        per_line = 0.4
    else:
        per_pt = exp * plan.n_avg + (0.06 if blocking else 0.02) + plan.settle_s
        per_line = 0.3
    nz, ny, nx = plan.shape
    if plan.order == "z":
        n_lines = nx * ny
        per_line = 0.15 if not blocking else 0.3
    else:
        n_lines = (ny if plan.fast_axis == "x" else nx) * nz
    return plan.n_spectra() * per_pt + n_lines * per_line, per_pt
