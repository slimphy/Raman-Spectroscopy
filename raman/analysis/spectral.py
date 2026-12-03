"""스펙트럼 계산: 전처리, 파수축 보정, 채널·수식·온도 값.

계산식은 RTsetup main.py의 VirtualChannel / CustomFormula / TempPair, raman_math.py를 그대로 따른다.
분석 항목(item)은 dict로 주고받는다 (UI·저장·처리 스레드가 같은 형식을 쓴다):
    {"uid": 1, "kind": "temp",    "name": "T1", "center": 520.7, "width": 20,
     "bg": [25.0, 50.0], "c_factor": 1.0}
    {"uid": 2, "kind": "channel", "name": "Si 520", "center": 520.7, "width": 14, "mode": "integrate"}
    {"uid": 3, "kind": "formula", "name": "비", "expr": "{Si 520} / {960 밴드}"}
"""

from __future__ import annotations

import ast
import math
import operator
import re

import numpy as np

CHANNEL_MODES = {"integrate": "적분", "max": "최대값", "position": "피크 위치", "com": "무게중심", "mean": "평균"}


# ====================================================================== 기본
def frame_to_spectrum(frame):
    """카메라 프레임(행×열)을 열 방향으로 합쳐 1D 스펙트럼으로."""
    a = np.asarray(frame)
    if a.ndim == 2:
        return a.sum(axis=0, dtype=np.float64)
    return a.astype(np.float64)


def gaussian(y, sigma=1.5):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(y, dtype=float), sigma=sigma)


def als_baseline_removed(y, lam=1e4, p=0.01, niter=5):
    """ALS 배경 제거 (raman_math.remove_als_baseline와 같은 식)."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    if n < 3:
        return np.zeros_like(y)
    d = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    dtd = lam * (d.T @ d)
    w = np.ones(n)
    z = y
    for _ in range(int(niter)):
        wm = sparse.spdiags(w, 0, n, n)
        z = spsolve((wm + dtd).tocsc(), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return y - z


def preprocess(y, opts):
    out = np.asarray(y, dtype=float)
    if opts.get("gaussian"):
        out = gaussian(out, 1.5)
    if opts.get("als"):
        out = als_baseline_removed(out)
    return out


# ====================================================================== 파수축 보정
def quadratic_axis(pixels, wavelengths_nm, laser_nm, n_pix):
    """3점 2차 보정: 픽셀 → 파장 → Raman shift (cm⁻¹)."""
    if len(pixels) != 3 or len(wavelengths_nm) != 3 or len(set(pixels)) != 3:
        raise ValueError("서로 다른 픽셀 3개와 파장 3개가 필요합니다.")
    poly = np.poly1d(np.polyfit(pixels, wavelengths_nm, 2))
    wl = poly(np.arange(n_pix, dtype=float))
    if np.any(wl <= 0):
        raise ValueError("보정 결과 파장이 0 이하입니다. 입력값을 확인하세요.")
    return 1e7 / laser_nm - 1e7 / wl


def si_auto_axis(spectrum, si_shift=520.45):
    """Si Stokes/anti-Stokes 두 피크로 선형 축을 만든다 (RTsetup '자동 보정'과 같은 방식)."""
    from scipy.signal import find_peaks
    y = np.asarray(spectrum, dtype=float)
    mid = y.size // 2
    margin = min(50, max(1, y.size // 10))
    left, right = y[:mid - margin], y[mid + margin:]
    if left.size < 3 or right.size < 3:
        raise ValueError("스펙트럼이 너무 짧습니다.")
    pl, _ = find_peaks(left, prominence=np.max(left) * 0.05)
    pr, _ = find_peaks(right, prominence=np.max(right) * 0.05)
    if len(pl) == 0 or len(pr) == 0:
        raise ValueError("양쪽에서 Si 피크를 찾지 못했습니다.")
    px_l = int(pl[np.argmax(left[pl])])
    px_r = int(pr[np.argmax(right[pr])]) + mid + margin
    if y[px_l] > y[px_r]:
        stokes, anti = px_l, px_r
    else:
        stokes, anti = px_r, px_l
    slope = (2 * si_shift) / (stokes - anti)
    intercept = si_shift - slope * stokes
    return np.arange(y.size) * slope + intercept


# ====================================================================== 값
def _mask(x, center, width):
    return (x >= center - width / 2.0) & (x <= center + width / 2.0)


def channel_value(x, y, center, width, mode="integrate"):
    m = _mask(x, center, width)
    if not np.any(m):
        return float("nan")
    seg, sx = y[m], x[m]
    if mode == "max":
        return float(np.max(seg))
    if mode == "mean":
        return float(np.mean(seg))
    if mode == "position":
        return float(sx[int(np.argmax(seg))])
    if mode == "com":
        b = seg - np.min(seg)
        s = np.sum(b)
        return float(np.sum(b * sx) / s) if s > 0 else float("nan")
    return float(np.sum(seg))


def temperature(x, y, center, width, bg=(25.0, 50.0), c_factor=1.0, laser_nm=532.0):
    """Stokes/anti-Stokes 비 온도 (℃). RTsetup TempPair.update_temperature와 같은 식."""
    sm = _mask(x, abs(center), width)
    am = _mask(x, -abs(center), width)
    bm = _mask(x, bg[0], bg[1])
    if not (np.any(sm) and np.any(am) and np.any(bm)):
        return float("nan")
    base = float(np.median(y[bm]))
    anti = float(np.mean(y[am])) - base
    stokes = float(np.mean(y[sm])) - base
    if anti <= 0 or stokes <= 0:
        return float("nan")
    v0 = 1e7 / laser_nm
    vm = abs(center)
    k = ((v0 + vm) / (v0 - vm)) ** 4
    ln_term = (c_factor * k) / (anti / stokes)
    if ln_term <= 1.0:
        return float("nan")
    return float(1.43877 * vm / math.log(ln_term) - 273.15)


# ------------------------------------------------------------------ 안전한 수식
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"abs": abs, "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp,
          "min": min, "max": max}


def eval_formula(expr, values):
    """'{채널 이름}'을 값으로 바꿔 사칙연산만 계산한다. 실패하면 nan."""
    names = {}

    def sub(m):
        key = f"_v{len(names)}"
        names[key] = values.get(m.group(1).strip(), float("nan"))
        return key
    try:
        code = re.sub(r"\{([^}]+)\}", sub, str(expr))
        tree = ast.parse(code, mode="eval")
        return float(_eval(tree.body, names))
    except Exception:
        return float("nan")


def _eval(node, names):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _eval(node.left, names), _eval(node.right, names)
        if isinstance(node.op, ast.Pow) and abs(b) > 100:
            raise ValueError("거듭제곱이 너무 큽니다.")
        return _OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand, names))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a, names) for a in node.args])
    raise ValueError("허용되지 않는 식")


def compute_values(items, x, y, laser_nm=532.0):
    """분석 항목 전부의 값을 {uid: 값}으로. 수식은 채널 값을 이름으로 참조한다."""
    out, by_name = {}, {}
    for it in items:
        if it["kind"] == "channel":
            v = channel_value(x, y, it["center"], it["width"], it.get("mode", "integrate"))
            out[it["uid"]] = v
            by_name[it["name"]] = v
        elif it["kind"] == "temp":
            v = temperature(x, y, it["center"], it["width"], it.get("bg", (25.0, 50.0)),
                            it.get("c_factor", 1.0), laser_nm)
            out[it["uid"]] = v
            by_name[it["name"]] = v
    for it in items:
        if it["kind"] == "formula":
            out[it["uid"]] = eval_formula(it.get("expr", ""), by_name)
    return out


def band_signal(x, spectra, center, width):
    """여러 스펙트럼(행)의 밴드 면적 (양 끝을 잇는 직선 배경 제거). 표면 찾기 신호."""
    m = _mask(x, center, width)
    if not np.any(m):
        return np.full(len(spectra), np.nan)
    seg = np.asarray(spectra, dtype=float)[:, m]
    base = np.linspace(0, 1, seg.shape[1])[None, :] * (seg[:, -1:] - seg[:, :1]) + seg[:, :1]
    return np.sum(seg - base, axis=1)
