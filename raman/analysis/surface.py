"""Z 스윕 결과에서 기준 Z(표면)를 찾는 규칙.

보정면 기준점 측정(자동 초점)과 '포인트마다 표면 추적'이 같은 규칙을 쓴다.

- peak : 신호가 가장 큰 Z. 불투명 시료(Si 등) — 초점이 표면에 맞을 때 신호가 최대.
- rise : 신호가 계단처럼 올라가는 지점(50% 교차). 투명 시료(SiC·Ga2O3 에피 등) —
         초점이 시료 안으로 들어가면 신호가 올라가 유지된다. 기존 Homoepi의 sigmoid 중점과 같은 의미.
- fall : 신호가 내려가는 지점. Z 방향이 반대인 장비나 위에서 빠져나오는 경우.

Qt나 장비에 의존하지 않는 순수 함수라 단위 테스트로 고정한다.
"""

from dataclasses import dataclass

import numpy as np

METHODS = ("peak", "rise", "fall")


@dataclass
class SurfaceResult:
    z: float          # 찾은 기준 Z (실패하면 nan)
    ok: bool
    contrast: float   # 0~1, 신호 변화가 얼마나 뚜렷한가
    reason: str = ""  # 실패 이유 (사용자에게 보여 줌)


def _smooth(y, n=3):
    if y.size < n:
        return y
    k = np.ones(n) / n
    pad = n // 2
    return np.convolve(np.pad(y, pad, mode="edge"), k, mode="valid")


def detect_surface(z, signal, method="peak", min_contrast=0.2, edge_margin=0.1):
    """z, signal: 같은 길이의 1D 배열 (순서 무관). edge_margin: 스윕 양 끝 몇 %를 '창 끝'으로 볼지."""
    if method not in METHODS:
        raise ValueError(f"알 수 없는 방식: {method}")
    z = np.asarray(z, dtype=float)
    s = np.asarray(signal, dtype=float)
    good = np.isfinite(z) & np.isfinite(s)
    z, s = z[good], s[good]
    if z.size < 4:
        return SurfaceResult(float("nan"), False, 0.0, "유효한 Z 지점이 4개 미만")
    order = np.argsort(z)
    z, s = z[order], _smooth(s[order])
    span = z[-1] - z[0]
    # 평활한 신호의 최솟값·최댓값을 바닥·꼭대기로 쓴다. 백분위수를 쓰면 표면이 스윕 한쪽 끝에
    # 가까울 때(예: -5~+15에서 표면 -2) 바닥 구간 점이 적어 바닥값이 상승 구간으로 끌려간다.
    lo, hi = float(s.min()), float(s.max())
    contrast = (hi - lo) / hi if hi > 0 else 0.0

    if method == "peak":
        k = int(np.argmax(s))
        zf = float(z[k])
        if 0 < k < z.size - 1:
            y0, y1, y2 = s[k - 1], s[k], s[k + 1]
            den = y0 - 2 * y1 + y2
            if den != 0:
                d = 0.5 * (y0 - y2) / den
                if abs(d) <= 1:
                    zf = float(z[k] + d * (z[k + 1] - z[k]))
        contrast = (float(s.max()) - float(np.median(s))) / float(s.max()) if s.max() > 0 else 0.0
    else:
        half = (lo + hi) / 2.0
        above = s >= half
        want = (~above[:-1] & above[1:]) if method == "rise" else (above[:-1] & ~above[1:])
        idx = np.flatnonzero(want)
        if idx.size == 0:
            return SurfaceResult(float("nan"), False, contrast,
                                 "신호가 " + ("올라가는" if method == "rise" else "내려가는") + " 지점이 없음")
        i = int(idx[0])
        t = (half - s[i]) / (s[i + 1] - s[i]) if s[i + 1] != s[i] else 0.5
        zf = float(z[i] + t * (z[i + 1] - z[i]))

    if contrast < min_contrast:
        return SurfaceResult(zf, False, contrast, f"신호 변화가 작음 (대비 {contrast:.0%} < {min_contrast:.0%})")
    if span > 0 and (zf - z[0] < edge_margin * span or z[-1] - zf < edge_margin * span):
        return SurfaceResult(zf, False, contrast, "찾은 표면이 스윕 범위 끝에 걸림 → 범위를 넓히세요")
    return SurfaceResult(zf, True, contrast)


def demo_profile(z, method, surface=0.0, rng=None):
    """화면 예시용 가짜 Z 프로파일."""
    rng = rng or np.random.default_rng(1)
    z = np.asarray(z, dtype=float)
    if method == "peak":
        y = 0.15 + 1.0 / (1.0 + ((z - surface) / 2.0) ** 2)
    elif method == "rise":
        y = 0.15 + 1.0 / (1.0 + np.exp(-(z - surface) / 0.8))
    else:
        y = 0.15 + 1.0 / (1.0 + np.exp((z - surface) / 0.8))
    return y + rng.normal(0, 0.025, z.size)
