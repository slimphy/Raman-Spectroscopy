"""Z 보정면 모델 (RTsetup의 Z-Corrected Mapping에서 그대로 가져옴).

기준점들의 (X, Y, Z_표면)으로 평면 / 등방 휨 / 완전 2차면을 최소자승으로 맞춘다.
점 개수가 모자라거나 배치가 특이하면 한 단계씩 단순한 모델로 내려간다.
"""

import json
import os

import numpy as np
import pandas as pd

ZC_MODEL_PLANE = 'plane'
ZC_MODEL_BOWING = 'bowing'
ZC_MODEL_QUAD = 'quad'

# Z 보정 맵핑에서는 보정면의 연속 Z를 이 절대 격자에 맞춰 명령한다.
# 단위는 um이며, 0.1 um = 100 nm이다. 고정된 0점 기준으로 반올림하므로
# 동일한 XY 좌표는 스캔 방향이나 이전 이동 이력과 관계없이 동일한 Z를 사용한다.
ZC_Z_COMMAND_QUANTUM_UM = 0.1

# 모델별 필요한 최소 기준점 수 (= 계수 개수)
ZC_MODEL_NPARAM = {ZC_MODEL_PLANE: 3, ZC_MODEL_BOWING: 5, ZC_MODEL_QUAD: 6}
# 계수가 부족하거나 배치가 특이할 때 강등되는 순서
ZC_MODEL_FALLBACK = {ZC_MODEL_QUAD: ZC_MODEL_BOWING,
                     ZC_MODEL_BOWING: ZC_MODEL_PLANE,
                     ZC_MODEL_PLANE: None}


class ZSurfaceModel:
    """기준점들의 (X, Y, Z_focus)로 표면 형상을 피팅한다.

    plane  : z = a0 + a1x + a2y                              (기울기만, 최소 3점)
    bowing : z = a0 + a1x + a2y + a3xy + a4(x²+y²)           (등방 보윙, 최소 5점)
    quad   : z = a0 + a1x + a2y + a3xy + a4x² + a5y²         (완전 2차, 최소 6점)
             → 25점(5×5)에서 과결정 최소자승이 되어 초점 노이즈가 평균화되고
               X/Y 방향 곡률을 각각 독립적으로 잡아낸다.
    """

    def __init__(self, model=ZC_MODEL_QUAD):
        self.model = model
        self.coeffs = None
        self.x0 = 0.0
        self.y0 = 0.0
        self.rms = float('nan')
        self.residuals = None
        self.n_points = 0

    @staticmethod
    def _design(model, x, y):
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        ones = np.ones_like(x)
        if model == ZC_MODEL_PLANE:
            return np.column_stack([ones, x, y])
        if model == ZC_MODEL_QUAD:
            return np.column_stack([ones, x, y, x * y, x * x, y * y])
        return np.column_stack([ones, x, y, x * y, x * x + y * y])

    def fit(self, xs, ys, zs):
        xs = np.asarray(xs, dtype=float).ravel()
        ys = np.asarray(ys, dtype=float).ravel()
        zs = np.asarray(zs, dtype=float).ravel()

        valid = ~(np.isnan(xs) | np.isnan(ys) | np.isnan(zs))
        xs, ys, zs = xs[valid], ys[valid], zs[valid]
        if len(zs) < 3:
            raise ValueError("보정면 계산에는 최소 3개의 유효한 기준점이 필요합니다.")

        self.x0 = float(np.mean(xs))
        self.y0 = float(np.mean(ys))

        # 점 개수가 모자라면 한 단계씩 자동 강등
        model = self.model
        while model is not None and len(zs) < ZC_MODEL_NPARAM[model]:
            model = ZC_MODEL_FALLBACK[model]
        if model is None:
            raise ValueError("보정면 계산에는 최소 3개의 유효한 기준점이 필요합니다.")

        # 배치가 특이(일직선·격자 퇴화 등)해서 rank가 모자라도 자동 강등
        while True:
            A = self._design(model, xs - self.x0, ys - self.y0)
            coeffs, _res, rank, _sv = np.linalg.lstsq(A, zs, rcond=None)
            if rank >= A.shape[1] or ZC_MODEL_FALLBACK[model] is None:
                break
            model = ZC_MODEL_FALLBACK[model]

        self.model = model
        self.coeffs = coeffs
        self.n_points = int(len(zs))
        fit_z = A @ coeffs
        self.residuals = zs - fit_z
        self.rms = float(np.sqrt(np.mean(self.residuals ** 2)))
        return self

    def is_ready(self):
        return self.coeffs is not None

    def evaluate(self, x, y):
        if self.coeffs is None:
            return np.zeros_like(np.atleast_1d(np.asarray(x, dtype=float)))
        A = self._design(self.model,
                         np.atleast_1d(np.asarray(x, dtype=float)) - self.x0,
                         np.atleast_1d(np.asarray(y, dtype=float)) - self.y0)
        return A @ self.coeffs

    def evaluate_scalar(self, x, y):
        if self.coeffs is None:
            return 0.0
        return float(np.atleast_1d(self.evaluate(x, y))[0])

    def describe(self):
        if self.coeffs is None:
            return "보정면 미계산"
        c = self.coeffs
        if self.model == ZC_MODEL_PLANE:
            body = (f"Z = {c[0]:+.4f} {c[1]:+.5f}·x' {c[2]:+.5f}·y'")
            name = "Plane (기울기)"
        elif self.model == ZC_MODEL_QUAD:
            body = (f"Z = {c[0]:+.4f} {c[1]:+.5f}·x' {c[2]:+.5f}·y' "
                    f"{c[3]:+.6f}·x'y' {c[4]:+.6f}·x'² {c[5]:+.6f}·y'²")
            name = "Quadratic (완전 2차)"
        else:
            body = (f"Z = {c[0]:+.4f} {c[1]:+.5f}·x' {c[2]:+.5f}·y' "
                    f"{c[3]:+.6f}·x'y' {c[4]:+.6f}·(x'²+y'²)")
            name = "Bowing (등방 보윙)"
        dof = max(0, self.n_points - ZC_MODEL_NPARAM[self.model])
        dof_txt = f", 자유도 {dof}" if dof > 0 else ", 정확보간(잔차=0)"
        return (f"[{name}] 기준점 {self.n_points}개{dof_txt} | RMS 잔차 {self.rms:.4f} μm\n"
                f"{body}\n(x' = x−{self.x0:.2f}, y' = y−{self.y0:.2f})")


    # ------------------------- 보정면 파일 입출력 -------------------------
    def to_dict(self):
        """계수만으로 보정면을 재현할 수 있는 직렬화 형태를 만든다."""
        if self.coeffs is None:
            raise ValueError("보정면이 아직 계산되지 않았습니다.")
        return {
            'tag': ZC_SURFACE_FILE_TAG,
            'version': ZC_SURFACE_FILE_VERSION,
            'model': self.model,
            'coeffs': [float(c) for c in np.asarray(self.coeffs, dtype=float).ravel()],
            'x0': float(self.x0),
            'y0': float(self.y0),
            'rms': (float(self.rms) if np.isfinite(self.rms) else None),
            'n_points': int(self.n_points),
            'describe': self.describe(),
        }

    @classmethod
    def from_dict(cls, payload):
        """to_dict() 결과에서 보정면을 복원한다. 기준점은 필요하지 않다."""
        if not isinstance(payload, dict):
            raise ValueError("보정면 파일 형식이 올바르지 않습니다.")
        tag = str(payload.get('tag', '')).strip()
        if tag and tag != ZC_SURFACE_FILE_TAG:
            raise ValueError(f"보정면 파일이 아닙니다 (tag={tag!r}).")
        model = str(payload.get('model', ZC_MODEL_QUAD)).strip().lower()
        if model not in ZC_MODEL_NPARAM:
            raise ValueError(f"알 수 없는 보정면 모델입니다: {model!r}")
        coeffs = np.asarray(payload.get('coeffs', []), dtype=float).ravel()
        expected = ZC_MODEL_NPARAM[model]
        if coeffs.size != expected:
            raise ValueError(
                f"{model} 모델은 계수 {expected}개가 필요하지만 "
                f"{coeffs.size}개가 들어 있습니다.")
        if not np.all(np.isfinite(coeffs)):
            raise ValueError("보정면 계수에 유한하지 않은 값이 있습니다.")
        obj = cls(model)
        obj.coeffs = coeffs
        obj.x0 = float(payload.get('x0', 0.0))
        obj.y0 = float(payload.get('y0', 0.0))
        rms = payload.get('rms', None)
        obj.rms = float(rms) if rms is not None else float('nan')
        obj.n_points = int(payload.get('n_points', expected))
        obj.residuals = None
        return obj


# 보정면 단독 파일(.json)의 식별자. 기준점 CSV와 달리 계수만 담고 있어
# Homoepi 같은 다른 스캔 탭에서 기준점을 다시 측정하지 않고 바로 불러쓸 수 있다.
ZC_SURFACE_FILE_TAG = 'raman-z-surface'
ZC_SURFACE_FILE_VERSION = 1


def zc_save_surface_plane(path, surface, meta=None):
    """보정면 계수를 .json 한 개로 저장한다."""
    payload = surface.to_dict()
    if meta:
        payload['meta'] = dict(meta)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def _zc_refit_surface_from_csv(path):
    """기준점 CSV(save_surface_info 출력)에서 보정면을 다시 피팅한다."""
    header_comment = ''
    skip = 0
    with open(path, 'r', encoding='utf-8-sig') as f:
        for line in f:
            if line.lstrip().startswith('#'):
                header_comment += ' ' + line.strip().lstrip('#').strip()
                skip += 1
            else:
                break
    df = pd.read_csv(path, skiprows=skip, encoding='utf-8-sig')
    cols = {str(c).strip(): c for c in df.columns}

    def _col(*names):
        for name in names:
            if name in cols:
                return cols[name]
        raise ValueError(
            f"보정면 CSV에 '{names[0]}' 열이 없습니다. "
            "Z 보정 스캔 탭의 '기준점/보정면 저장' 파일을 사용하세요.")

    cx, cy, cz = _col('X(um)'), _col('Y(um)'), _col('Z_focus(um)')

    mask = None
    for flag in ('InFit', 'Used'):
        if flag in cols:
            mask = df[cols[flag]].astype(str).str.strip().str.lower().isin(
                ('true', '1', 'yes', 'y', 't'))
            break
    sub = df if mask is None else df[mask]

    low = header_comment.lower()
    if 'plane' in low:
        model = ZC_MODEL_PLANE
    elif 'bowing' in low:
        model = ZC_MODEL_BOWING
    else:
        model = ZC_MODEL_QUAD

    surface = ZSurfaceModel(model).fit(
        pd.to_numeric(sub[cx], errors='coerce'),
        pd.to_numeric(sub[cy], errors='coerce'),
        pd.to_numeric(sub[cz], errors='coerce'))
    return surface, {'source': 'csv', 'header': header_comment.strip()}


def zc_load_surface_plane(path):
    """보정면 파일을 읽어 (ZSurfaceModel, payload)를 돌려준다.

    .json : 계수를 그대로 복원한다 (권장).
    .csv  : 기준점 표에서 보정면을 다시 피팅한다 (하위 호환).
    """
    ext = os.path.splitext(str(path))[1].lower()
    if ext == '.csv':
        return _zc_refit_surface_from_csv(path)
    with open(path, 'r', encoding='utf-8-sig') as f:
        payload = json.load(f)
    return ZSurfaceModel.from_dict(payload), payload


