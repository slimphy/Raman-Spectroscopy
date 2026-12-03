"""Numerical backend for reference-free MoS2 Raman mapping.

The module intentionally depends only on NumPy and pandas.  It is designed for
the wide CSV files produced by this project: the first three columns are map
coordinates and every remaining column name is a Raman shift.

The analysis is reference-free.  Layer labels are therefore *candidates*, not
metrology-grade assignments.  The physically measured result is the fitted
peak separation and its uncertainty.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd


ProgressCallback = Callable[[float, str], None]


class AnalysisCancelled(RuntimeError):
    """Raised when a background analysis is cancelled by the user."""


@dataclass(frozen=True)
class AnalysisConfig:
    """Settings shared by loading, preprocessing, fitting and classification."""

    load_min: float = 335.0
    load_max: float = 465.0
    fit_min: float = 365.0
    fit_max: float = 425.0
    left_baseline: tuple[float, float] = (340.0, 355.0)
    right_baseline: tuple[float, float] = (445.0, 460.0)
    e_bounds: tuple[float, float] = (375.0, 397.0)
    a_bounds: tuple[float, float] = (397.0, 423.0)
    delta_bounds: tuple[float, float] = (17.0, 28.0)
    fwhm_bounds: tuple[float, float] = (3.0, 25.0)
    spatial_bin: int = 3
    top_percent: float = 5.0
    despike: bool = True
    despike_sigma: float = 8.0
    axis_offset: float = 0.0
    min_snr: float = 3.0
    min_r2: float = 0.60
    max_delta_se: float = 0.80
    uncertainty_floor: float = 0.35
    # Literature-oriented midpoints for reference-free *candidate* labels.
    # Typical centroids are about 20, 23 and 24 cm-1 for 1L, 2L and 3L;
    # these decision edges must be calibrated when a local reference exists.
    layer_thresholds: tuple[float, float, float] = (21.5, 23.5, 24.5)
    batch_size: int = 768
    fit_iterations: int = 12

    def validate(self) -> None:
        if not self.load_min < self.load_max:
            raise ValueError("불러오기 파수 범위가 올바르지 않습니다.")
        if not self.fit_min < self.fit_max:
            raise ValueError("피팅 파수 범위가 올바르지 않습니다.")
        if self.spatial_bin not in (1, 3, 5, 7):
            raise ValueError("공간 평균 크기는 1, 3, 5, 7 중 하나여야 합니다.")
        if not (0.1 <= self.top_percent <= 50.0):
            raise ValueError("대표 스펙트럼 비율은 0.1~50%여야 합니다.")
        if not self.e_bounds[0] < self.e_bounds[1] <= self.a_bounds[1]:
            raise ValueError("E 피크 탐색 범위가 올바르지 않습니다.")
        if not self.a_bounds[0] < self.a_bounds[1]:
            raise ValueError("A 피크 탐색 범위가 올바르지 않습니다.")
        if not self.delta_bounds[0] < self.delta_bounds[1]:
            raise ValueError("피크 간격 범위가 올바르지 않습니다.")
        if not self.fwhm_bounds[0] < self.fwhm_bounds[1]:
            raise ValueError("FWHM 범위가 올바르지 않습니다.")
        t1, t2, t3 = self.layer_thresholds
        if not self.delta_bounds[0] < t1 < t2 < t3 < self.delta_bounds[1]:
            raise ValueError("층수 경계값은 Δ 범위 안에서 증가해야 합니다.")


@dataclass
class LoadedMap:
    path: str
    coordinate_names: tuple[str, str, str]
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    shifts: np.ndarray
    spectra: np.ndarray
    x_values: np.ndarray
    y_values: np.ndarray
    row_grid_y: np.ndarray
    row_grid_x: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.y_values), len(self.x_values)

    @property
    def point_count(self) -> int:
        return len(self.x)

    def grid(self, values: np.ndarray, fill: float = np.nan) -> np.ndarray:
        values = np.asarray(values)
        grid = np.full(self.shape, fill, dtype=np.result_type(values.dtype, float))
        grid[self.row_grid_y, self.row_grid_x] = values
        return grid


@dataclass
class GlobalPeakFit:
    center_e: float
    center_a: float
    fwhm_e: float
    fwhm_a: float
    eta: float
    baseline: float
    slope: float
    amplitude_e: float
    amplitude_a: float
    sse: float
    model: np.ndarray

    @property
    def delta(self) -> float:
        return self.center_a - self.center_e


@dataclass
class PreparedMap:
    loaded: LoadedMap
    config: AnalysisConfig
    fit_x: np.ndarray
    fit_spectra: np.ndarray
    noise_sigma: np.ndarray
    signal_score: np.ndarray
    representative: np.ndarray
    global_fit: GlobalPeakFit


LAYER_NAMES = np.array(
    ["미분류", "1L 후보", "2L 후보", "3L 후보", "4L+ 후보", "경계/불확실"],
    dtype=object,
)


@dataclass
class AnalysisResult:
    prepared: PreparedMap
    center_e: np.ndarray
    center_a: np.ndarray
    delta: np.ndarray
    delta_se: np.ndarray
    amplitude_e: np.ndarray
    amplitude_a: np.ndarray
    baseline: np.ndarray
    slope: np.ndarray
    rmse: np.ndarray
    r2: np.ndarray
    snr: np.ndarray
    valid: np.ndarray
    layer_code: np.ndarray
    fit_models: np.ndarray = field(repr=False)

    def layer_names(self) -> np.ndarray:
        return LAYER_NAMES[self.layer_code]

    def metric(self, name: str) -> np.ndarray:
        metrics = {
            "layer": self.layer_code,
            "delta": self.delta,
            "center_e": self.center_e,
            "center_a": self.center_a,
            "amplitude_e": self.amplitude_e,
            "amplitude_a": self.amplitude_a,
            "snr": self.snr,
            "r2": self.r2,
            "delta_se": self.delta_se,
            "rmse": self.rmse,
            "valid": self.valid.astype(float),
            "signal": self.prepared.signal_score,
        }
        if name not in metrics:
            raise KeyError(name)
        return metrics[name]

    def grid(self, name: str, mask_invalid: bool = False) -> np.ndarray:
        values = np.asarray(self.metric(name)).copy()
        if mask_invalid and name not in ("layer", "valid", "signal"):
            values = values.astype(float)
            values[~self.valid] = np.nan
        return self.prepared.loaded.grid(values)


def _emit(callback: Optional[ProgressCallback], fraction: float, message: str) -> None:
    if callback is not None:
        callback(float(np.clip(fraction, 0.0, 1.0)), message)


def _check_cancel(cancel_event: Optional[Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise AnalysisCancelled("사용자가 분석을 취소했습니다.")


def read_wide_csv_header(path: str | os.PathLike[str]) -> tuple[list[str], np.ndarray, list[int]]:
    """Return the header, numeric spectral shifts, and their absolute columns."""

    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle))
    if len(header) < 5:
        raise ValueError("CSV에 좌표 3열과 Raman 스펙트럼 열이 필요합니다.")

    shifts: list[float] = []
    columns: list[int] = []
    for index, value in enumerate(header[3:], start=3):
        try:
            shifts.append(float(value))
            columns.append(index)
        except (TypeError, ValueError):
            continue
    if len(shifts) < 10:
        raise ValueError("열 이름에서 충분한 Raman shift 값을 찾지 못했습니다.")
    return header, np.asarray(shifts, dtype=float), columns


def _count_data_rows(
    path: str | os.PathLike[str],
    callback: Optional[ProgressCallback],
    cancel_event: Optional[Event],
) -> int:
    file_size = max(os.path.getsize(path), 1)
    seen = 0
    lines = 0
    with open(path, "rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            seen += len(block)
            lines += block.count(b"\n")
            _check_cancel(cancel_event)
            _emit(callback, 0.08 * seen / file_size, "데이터 행 수 확인 중…")
    return max(lines - 1, 0)


def load_mapping_csv(
    path: str | os.PathLike[str],
    config: AnalysisConfig,
    callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[Event] = None,
    chunksize: int = 2048,
) -> LoadedMap:
    """Load only the requested spectral window from a potentially huge CSV."""

    config.validate()
    path = str(Path(path).resolve())
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    _emit(callback, 0.0, "CSV 헤더 확인 중…")
    header, all_shifts, spectral_columns = read_wide_csv_header(path)
    calibrated = all_shifts - config.axis_offset
    keep = (calibrated >= config.load_min) & (calibrated <= config.load_max)
    if np.count_nonzero(keep) < 20:
        raise ValueError("선택한 불러오기 범위에 스펙트럼 점이 너무 적습니다.")

    kept_columns = [spectral_columns[i] for i in np.flatnonzero(keep)]
    kept_shifts = calibrated[keep]
    usecols = [0, 1, 2, *kept_columns]
    total_rows = _count_data_rows(path, callback, cancel_event)

    coordinates: list[np.ndarray] = []
    spectra: list[np.ndarray] = []
    reader = pd.read_csv(
        path,
        usecols=usecols,
        chunksize=chunksize,
        low_memory=False,
        encoding="utf-8-sig",
    )
    rows = 0
    for chunk in reader:
        _check_cancel(cancel_event)
        values = chunk.to_numpy(dtype=np.float64, copy=False)
        coordinates.append(values[:, :3].copy())
        spectra.append(values[:, 3:].astype(np.float32, copy=True))
        rows += len(chunk)
        fraction = rows / total_rows if total_rows else 0.0
        _emit(callback, 0.08 + 0.37 * fraction, f"스펙트럼 불러오는 중… {rows:,}개")

    if not coordinates:
        raise ValueError("CSV에 데이터 행이 없습니다.")
    coord = np.concatenate(coordinates, axis=0)
    spectral_data = np.concatenate(spectra, axis=0)

    # pandas preserves the source-column order, which is often descending.
    order = np.argsort(kept_shifts)
    kept_shifts = kept_shifts[order]
    spectral_data = spectral_data[:, order]

    x = coord[:, 0]
    y = coord[:, 1]
    z = coord[:, 2]
    x_values, row_x = np.unique(x, return_inverse=True)
    y_values, row_y = np.unique(y, return_inverse=True)
    linear_index = row_y.astype(np.int64) * len(x_values) + row_x
    if len(np.unique(linear_index)) != len(linear_index):
        raise ValueError(
            "동일한 X,Y 좌표가 여러 번 존재합니다. 이 분석기는 XY당 스펙트럼 1개인 맵을 대상으로 합니다."
        )

    _emit(callback, 0.45, f"{len(x_values)}×{len(y_values)} 맵을 불러왔습니다.")
    return LoadedMap(
        path=path,
        coordinate_names=(header[0], header[1], header[2]),
        x=x,
        y=y,
        z=z,
        shifts=kept_shifts,
        spectra=spectral_data,
        x_values=x_values,
        y_values=y_values,
        row_grid_y=row_y,
        row_grid_x=row_x,
    )


def _spatial_box_average(loaded: LoadedMap, size: int) -> np.ndarray:
    if size == 1:
        return loaded.spectra.astype(np.float32, copy=True)

    ny, nx = loaded.shape
    bands = loaded.spectra.shape[1]
    cube = np.full((ny, nx, bands), np.nan, dtype=np.float32)
    cube[loaded.row_grid_y, loaded.row_grid_x] = loaded.spectra
    accum = np.zeros_like(cube, dtype=np.float32)
    count = np.zeros((ny, nx, 1), dtype=np.float32)
    radius = size // 2

    for dy in range(-radius, radius + 1):
        src_y = slice(max(0, -dy), min(ny, ny - dy))
        dst_y = slice(max(0, dy), min(ny, ny + dy))
        for dx in range(-radius, radius + 1):
            src_x = slice(max(0, -dx), min(nx, nx - dx))
            dst_x = slice(max(0, dx), min(nx, nx + dx))
            part = cube[src_y, src_x]
            valid = np.isfinite(part[..., :1])
            accum[dst_y, dst_x] += np.nan_to_num(part, nan=0.0)
            count[dst_y, dst_x] += valid

    averaged = accum / np.maximum(count, 1.0)
    return averaged[loaded.row_grid_y, loaded.row_grid_x]


def _despike_spectra(spectra: np.ndarray, sigma: float) -> np.ndarray:
    if spectra.shape[1] < 5:
        return spectra
    padded = np.pad(spectra, ((0, 0), (1, 1)), mode="edge")
    median3 = np.median(
        np.stack((padded[:, :-2], padded[:, 1:-1], padded[:, 2:]), axis=0),
        axis=0,
    )
    difference = spectra - median3
    mad = 1.4826 * np.median(np.abs(difference), axis=1, keepdims=True)
    threshold = sigma * np.maximum(mad, 1.0)
    return np.where(np.abs(difference) > threshold, median3, spectra)


def _linear_baseline_correct(
    x: np.ndarray,
    spectra: np.ndarray,
    left_range: tuple[float, float],
    right_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    left = (x >= left_range[0]) & (x <= left_range[1])
    right = (x >= right_range[0]) & (x <= right_range[1])
    if np.count_nonzero(left) < 3 or np.count_nonzero(right) < 3:
        raise ValueError("baseline anchor 범위마다 최소 3개의 파수 점이 필요합니다.")

    xl = float(np.mean(x[left]))
    xr = float(np.mean(x[right]))
    yl = np.mean(spectra[:, left], axis=1)
    yr = np.mean(spectra[:, right], axis=1)
    slope = (yr - yl) / max(xr - xl, 1e-9)
    baseline = yl[:, None] + slope[:, None] * (x[None, :] - xl)
    corrected = spectra - baseline

    anchor_values = np.concatenate((corrected[:, left], corrected[:, right]), axis=1)
    center = np.median(anchor_values, axis=1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(anchor_values - center), axis=1)
    noise = np.maximum(noise, 1.0)
    return corrected.astype(np.float32), noise.astype(np.float32)


def pseudo_voigt(
    x: np.ndarray,
    center: np.ndarray | float,
    fwhm: float,
    eta: float,
) -> np.ndarray:
    """Unit-height pseudo-Voigt profile."""

    distance = np.asarray(x) - np.asarray(center)
    fwhm = max(float(fwhm), 1e-6)
    lorentz = 1.0 / (1.0 + 4.0 * (distance / fwhm) ** 2)
    gaussian = np.exp(-4.0 * math.log(2.0) * (distance / fwhm) ** 2)
    return float(eta) * lorentz + (1.0 - float(eta)) * gaussian


def _pseudo_voigt_center_derivative(
    x: np.ndarray,
    center: np.ndarray,
    fwhm: float,
    eta: float,
) -> np.ndarray:
    distance = x - center
    f2 = max(float(fwhm), 1e-6) ** 2
    denominator = 1.0 + 4.0 * distance**2 / f2
    d_lorentz = 8.0 * distance / f2 / denominator**2
    gaussian = np.exp(-4.0 * math.log(2.0) * distance**2 / f2)
    d_gaussian = 8.0 * math.log(2.0) * distance / f2 * gaussian
    return eta * d_lorentz + (1.0 - eta) * d_gaussian


def _linear_peak_solution(
    x: np.ndarray,
    y: np.ndarray,
    center_e: float,
    center_a: float,
    fwhm_e: float,
    fwhm_a: float,
    eta: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    scaled_x = (x - np.mean(x)) / max(float(np.ptp(x)) / 2.0, 1e-9)
    p_e = pseudo_voigt(x, center_e, fwhm_e, eta)
    p_a = pseudo_voigt(x, center_a, fwhm_a, eta)
    design = np.column_stack((np.ones_like(x), scaled_x, p_e, p_a))
    coeff, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    if coeff[2] <= 0.0 or coeff[3] <= 0.0:
        return float("inf"), coeff, design @ coeff
    model = design @ coeff
    sse = float(np.sum((y - model) ** 2))
    return sse, coeff, model


def fit_global_spectrum(x: np.ndarray, y: np.ndarray, config: AnalysisConfig) -> GlobalPeakFit:
    """Fit peak centers, widths and common pseudo-Voigt mixing by coordinate search."""

    smooth_width = min(7, max(3, (len(x) // 30) * 2 + 1))
    kernel = np.ones(smooth_width, dtype=float) / smooth_width
    smooth = np.convolve(y, kernel, mode="same")
    e_mask = (x >= config.e_bounds[0]) & (x <= config.e_bounds[1])
    a_mask = (x >= config.a_bounds[0]) & (x <= config.a_bounds[1])
    if np.count_nonzero(e_mask) < 3 or np.count_nonzero(a_mask) < 3:
        raise ValueError("피크 탐색 범위에 파수 점이 부족합니다.")

    center_e = float(x[np.flatnonzero(e_mask)[np.argmax(smooth[e_mask])]])
    center_a = float(x[np.flatnonzero(a_mask)[np.argmax(smooth[a_mask])]])
    delta = center_a - center_e
    if not config.delta_bounds[0] <= delta <= config.delta_bounds[1]:
        midpoint = 0.5 * (center_e + center_a)
        default_delta = float(np.clip(20.0, *config.delta_bounds))
        center_e = midpoint - default_delta / 2.0
        center_a = midpoint + default_delta / 2.0

    best: Optional[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = None
    for width_e in (6.0, 10.0, 14.0):
        for width_a in (6.0, 10.0, 14.0):
            for eta in (0.15, 0.50, 0.85):
                params = np.array([center_e, center_a, width_e, width_a, eta], dtype=float)
                sse, coeff, model = _linear_peak_solution(x, y, *params)
                if best is None or sse < best[0]:
                    best = (sse, params, coeff, model)
    assert best is not None

    sse, params, coeff, model = best
    steps = np.array([1.5, 1.5, 2.0, 2.0, 0.15], dtype=float)
    bounds = np.array(
        [
            config.e_bounds,
            config.a_bounds,
            config.fwhm_bounds,
            config.fwhm_bounds,
            (0.0, 1.0),
        ],
        dtype=float,
    )

    for _ in range(70):
        improved = False
        for parameter_index in range(len(params)):
            for direction in (-1.0, 1.0):
                trial = params.copy()
                trial[parameter_index] = np.clip(
                    trial[parameter_index] + direction * steps[parameter_index],
                    bounds[parameter_index, 0],
                    bounds[parameter_index, 1],
                )
                trial_delta = trial[1] - trial[0]
                if not config.delta_bounds[0] <= trial_delta <= config.delta_bounds[1]:
                    continue
                trial_sse, trial_coeff, trial_model = _linear_peak_solution(x, y, *trial)
                if trial_sse + 1e-9 < sse:
                    sse, params, coeff, model = trial_sse, trial, trial_coeff, trial_model
                    improved = True
        if not improved:
            steps *= 0.65
        if np.max(steps[:4]) < 0.025 and steps[4] < 0.005:
            break

    return GlobalPeakFit(
        center_e=float(params[0]),
        center_a=float(params[1]),
        fwhm_e=float(params[2]),
        fwhm_a=float(params[3]),
        eta=float(params[4]),
        baseline=float(coeff[0]),
        slope=float(coeff[1]),
        amplitude_e=float(coeff[2]),
        amplitude_a=float(coeff[3]),
        sse=float(sse),
        model=model.astype(np.float32),
    )


def _trapezoid_rows(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    if y.shape[1] < 2:
        return np.zeros(len(y), dtype=float)
    dx = np.diff(x)
    return np.sum(0.5 * (y[:, :-1] + y[:, 1:]) * dx[None, :], axis=1)


def prepare_map(
    loaded: LoadedMap,
    config: AnalysisConfig,
    callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[Event] = None,
) -> PreparedMap:
    """Spatially average, despike, subtract baseline, and fit a global profile."""

    config.validate()
    _check_cancel(cancel_event)
    _emit(callback, 0.46, f"{config.spatial_bin}×{config.spatial_bin} 공간 평균 중…")
    spectra = _spatial_box_average(loaded, config.spatial_bin)
    if config.despike:
        _emit(callback, 0.49, "cosmic spike 억제 중…")
        spectra = _despike_spectra(spectra, config.despike_sigma)

    _check_cancel(cancel_event)
    corrected, noise = _linear_baseline_correct(
        loaded.shifts,
        spectra,
        config.left_baseline,
        config.right_baseline,
    )
    fit_mask = (loaded.shifts >= config.fit_min) & (loaded.shifts <= config.fit_max)
    if np.count_nonzero(fit_mask) < 25:
        raise ValueError("피팅 범위에 최소 25개의 파수 점이 필요합니다.")
    fit_x = loaded.shifts[fit_mask]
    fit_spectra = corrected[:, fit_mask]

    signal_mask = (fit_x >= max(config.fit_min, 370.0)) & (fit_x <= min(config.fit_max, 425.0))
    score = _trapezoid_rows(np.maximum(fit_spectra[:, signal_mask], 0.0), fit_x[signal_mask])
    cutoff = np.percentile(score[np.isfinite(score)], 100.0 - config.top_percent)
    selected = np.isfinite(score) & (score >= cutoff)
    if np.count_nonzero(selected) < 10:
        selected[np.argsort(np.nan_to_num(score))[-min(10, len(score)):]] = True
    representative = np.median(fit_spectra[selected], axis=0).astype(float)

    _check_cancel(cancel_event)
    _emit(callback, 0.54, f"상위 {config.top_percent:g}% 대표 스펙트럼 피팅 중…")
    global_fit = fit_global_spectrum(fit_x, representative, config)
    _emit(
        callback,
        0.58,
        f"대표 피크: E={global_fit.center_e:.2f}, A={global_fit.center_a:.2f}, Δ={global_fit.delta:.2f} cm⁻¹",
    )
    return PreparedMap(
        loaded=loaded,
        config=config,
        fit_x=fit_x,
        fit_spectra=fit_spectra,
        noise_sigma=noise,
        signal_score=score.astype(np.float32),
        representative=representative.astype(np.float32),
        global_fit=global_fit,
    )


def _enforce_center_bounds(
    center_e: np.ndarray,
    center_a: np.ndarray,
    config: AnalysisConfig,
) -> tuple[np.ndarray, np.ndarray]:
    center_e = np.clip(center_e, *config.e_bounds)
    center_a = np.clip(center_a, *config.a_bounds)
    midpoint = 0.5 * (center_e + center_a)
    delta = np.clip(center_a - center_e, *config.delta_bounds)
    center_e = np.clip(midpoint - delta / 2.0, *config.e_bounds)
    center_a = np.clip(midpoint + delta / 2.0, *config.a_bounds)
    return center_e, center_a


def _initial_peak_centers(
    y: np.ndarray,
    x: np.ndarray,
    global_fit: GlobalPeakFit,
    config: AnalysisConfig,
) -> tuple[np.ndarray, np.ndarray]:
    padded = np.pad(y, ((0, 0), (2, 2)), mode="edge")
    smooth = sum(padded[:, offset:offset + y.shape[1]] for offset in range(5)) / 5.0
    e_mask = (x >= config.e_bounds[0]) & (x <= config.e_bounds[1])
    a_mask = (x >= config.a_bounds[0]) & (x <= config.a_bounds[1])
    e_indices = np.flatnonzero(e_mask)
    a_indices = np.flatnonzero(a_mask)
    local_e = x[e_indices[np.argmax(smooth[:, e_mask], axis=1)]]
    local_a = x[a_indices[np.argmax(smooth[:, a_mask], axis=1)]]
    # Blend local maxima with the stable high-SNR global estimate.
    center_e = 0.65 * local_e + 0.35 * global_fit.center_e
    center_a = 0.65 * local_a + 0.35 * global_fit.center_a
    return _enforce_center_bounds(center_e, center_a, config)


def _fit_batch(
    y: np.ndarray,
    noise: np.ndarray,
    x: np.ndarray,
    global_fit: GlobalPeakFit,
    config: AnalysisConfig,
) -> dict[str, np.ndarray]:
    count, point_count = y.shape
    scaled_x = (x - np.mean(x)) / max(float(np.ptp(x)) / 2.0, 1e-9)
    center_e, center_a = _initial_peak_centers(y, x, global_fit, config)
    baseline = np.median(y[:, : min(5, point_count)], axis=1)
    slope = np.zeros(count, dtype=float)
    e_mask = (x >= config.e_bounds[0]) & (x <= config.e_bounds[1])
    a_mask = (x >= config.a_bounds[0]) & (x <= config.a_bounds[1])
    amplitude_e = np.maximum(np.max(y[:, e_mask], axis=1) - baseline, noise)
    amplitude_a = np.maximum(np.max(y[:, a_mask], axis=1) - baseline, noise)

    for _ in range(config.fit_iterations):
        c_e = center_e[:, None]
        c_a = center_a[:, None]
        p_e = pseudo_voigt(x[None, :], c_e, global_fit.fwhm_e, global_fit.eta)
        p_a = pseudo_voigt(x[None, :], c_a, global_fit.fwhm_a, global_fit.eta)
        dp_e = _pseudo_voigt_center_derivative(
            x[None, :], c_e, global_fit.fwhm_e, global_fit.eta
        )
        dp_a = _pseudo_voigt_center_derivative(
            x[None, :], c_a, global_fit.fwhm_a, global_fit.eta
        )
        model = (
            baseline[:, None]
            + slope[:, None] * scaled_x[None, :]
            + amplitude_e[:, None] * p_e
            + amplitude_a[:, None] * p_a
        )
        residual = y - model
        huber_limit = 2.5 * np.maximum(noise[:, None], 1.0)
        weights = np.minimum(1.0, huber_limit / np.maximum(np.abs(residual), 1e-9))
        sqrt_weights = np.sqrt(weights)

        jacobian = np.stack(
            (
                np.ones_like(p_e),
                np.broadcast_to(scaled_x, p_e.shape),
                p_e,
                p_a,
                amplitude_e[:, None] * dp_e,
                amplitude_a[:, None] * dp_a,
            ),
            axis=2,
        )
        weighted_j = jacobian * sqrt_weights[:, :, None]
        weighted_r = residual * sqrt_weights
        jtj = np.einsum("bnc,bnd->bcd", weighted_j, weighted_j, optimize=True)
        jtr = np.einsum("bnc,bn->bc", weighted_j, weighted_r, optimize=True)
        diagonal = np.diagonal(jtj, axis1=1, axis2=2)
        damping = 1e-4 * np.maximum(diagonal, 1.0)
        jtj[:, np.arange(6), np.arange(6)] += damping
        try:
            # Keep the right-hand side explicitly column-shaped.  This works
            # consistently across NumPy 1.x and 2.x batched solve semantics.
            step = np.linalg.solve(jtj, jtr[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = np.zeros_like(jtr)
            for row in range(count):
                step[row] = np.linalg.lstsq(jtj[row], jtr[row], rcond=None)[0]

        step[:, 4:6] = np.clip(step[:, 4:6], -1.25, 1.25)
        baseline += step[:, 0]
        slope += step[:, 1]
        amplitude_e = np.maximum(amplitude_e + step[:, 2], 0.0)
        amplitude_a = np.maximum(amplitude_a + step[:, 3], 0.0)
        center_e += step[:, 4]
        center_a += step[:, 5]
        center_e, center_a = _enforce_center_bounds(center_e, center_a, config)

    c_e = center_e[:, None]
    c_a = center_a[:, None]
    p_e = pseudo_voigt(x[None, :], c_e, global_fit.fwhm_e, global_fit.eta)
    p_a = pseudo_voigt(x[None, :], c_a, global_fit.fwhm_a, global_fit.eta)
    dp_e = _pseudo_voigt_center_derivative(x[None, :], c_e, global_fit.fwhm_e, global_fit.eta)
    dp_a = _pseudo_voigt_center_derivative(x[None, :], c_a, global_fit.fwhm_a, global_fit.eta)
    model = (
        baseline[:, None]
        + slope[:, None] * scaled_x[None, :]
        + amplitude_e[:, None] * p_e
        + amplitude_a[:, None] * p_a
    )
    residual = y - model
    rss = np.sum(residual**2, axis=1)
    tss = np.sum((y - np.mean(y, axis=1, keepdims=True)) ** 2, axis=1)
    rmse = np.sqrt(rss / max(point_count, 1))
    r2 = 1.0 - rss / np.maximum(tss, 1e-12)
    snr = np.minimum(amplitude_e, amplitude_a) / np.maximum(noise, 1e-9)

    jacobian = np.stack(
        (
            np.ones_like(p_e),
            np.broadcast_to(scaled_x, p_e.shape),
            p_e,
            p_a,
            amplitude_e[:, None] * dp_e,
            amplitude_a[:, None] * dp_a,
        ),
        axis=2,
    )
    jtj = np.einsum("bnc,bnd->bcd", jacobian, jacobian, optimize=True)
    tiny = 1e-9 * np.maximum(np.mean(np.diagonal(jtj, axis1=1, axis2=2), axis=1), 1.0)
    jtj[:, np.arange(6), np.arange(6)] += tiny[:, None]
    try:
        inverse = np.linalg.inv(jtj)
    except np.linalg.LinAlgError:
        inverse = np.stack([np.linalg.pinv(matrix) for matrix in jtj], axis=0)
    variance = rss / max(point_count - 6, 1)
    var_delta = variance * (inverse[:, 4, 4] + inverse[:, 5, 5] - 2.0 * inverse[:, 4, 5])
    statistical_se = np.sqrt(np.maximum(var_delta, 0.0))
    delta_se = np.sqrt(statistical_se**2 + config.uncertainty_floor**2)

    return {
        "center_e": center_e,
        "center_a": center_a,
        "delta": center_a - center_e,
        "delta_se": delta_se,
        "amplitude_e": amplitude_e,
        "amplitude_a": amplitude_a,
        "baseline": baseline,
        "slope": slope,
        "rmse": rmse,
        "r2": r2,
        "snr": snr,
        "model": model,
    }


def classify_layers(
    delta: np.ndarray,
    delta_se: np.ndarray,
    snr: np.ndarray,
    r2: np.ndarray,
    amplitude_e: np.ndarray,
    amplitude_a: np.ndarray,
    config: AnalysisConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify only when a 95% separation interval stays inside one layer bin."""

    valid = (
        np.isfinite(delta)
        & np.isfinite(delta_se)
        & (snr >= config.min_snr)
        & (r2 >= config.min_r2)
        & (delta_se <= config.max_delta_se)
        & (amplitude_e > 0.0)
        & (amplitude_a > 0.0)
        & (delta >= config.delta_bounds[0])
        & (delta <= config.delta_bounds[1])
    )
    layer = np.zeros(len(delta), dtype=np.int8)
    lower = delta - 1.96 * delta_se
    upper = delta + 1.96 * delta_se
    edges = (
        config.delta_bounds[0],
        config.layer_thresholds[0],
        config.layer_thresholds[1],
        config.layer_thresholds[2],
        config.delta_bounds[1],
    )
    for code in range(1, 5):
        inside = valid & (lower >= edges[code - 1]) & (upper < edges[code])
        layer[inside] = code
    layer[valid & (layer == 0)] = 5
    return layer, valid


def fit_map(
    prepared: PreparedMap,
    callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[Event] = None,
) -> AnalysisResult:
    """Fit the constrained two-peak model to every map pixel in batches."""

    config = prepared.config
    spectra = prepared.fit_spectra
    total = len(spectra)
    names = (
        "center_e",
        "center_a",
        "delta",
        "delta_se",
        "amplitude_e",
        "amplitude_a",
        "baseline",
        "slope",
        "rmse",
        "r2",
        "snr",
    )
    values = {name: np.full(total, np.nan, dtype=np.float32) for name in names}
    models = np.full_like(spectra, np.nan, dtype=np.float32)

    for start in range(0, total, config.batch_size):
        _check_cancel(cancel_event)
        stop = min(total, start + config.batch_size)
        batch = _fit_batch(
            spectra[start:stop].astype(np.float64, copy=False),
            prepared.noise_sigma[start:stop].astype(np.float64, copy=False),
            prepared.fit_x,
            prepared.global_fit,
            config,
        )
        for name in names:
            values[name][start:stop] = batch[name].astype(np.float32)
        models[start:stop] = batch["model"].astype(np.float32)
        fraction = stop / total
        _emit(callback, 0.58 + 0.40 * fraction, f"픽셀 피팅 중… {stop:,}/{total:,}")

    layer, valid = classify_layers(
        values["delta"],
        values["delta_se"],
        values["snr"],
        values["r2"],
        values["amplitude_e"],
        values["amplitude_a"],
        config,
    )
    _emit(callback, 1.0, "MoS₂ 맵 분석 완료")
    return AnalysisResult(
        prepared=prepared,
        center_e=values["center_e"],
        center_a=values["center_a"],
        delta=values["delta"],
        delta_se=values["delta_se"],
        amplitude_e=values["amplitude_e"],
        amplitude_a=values["amplitude_a"],
        baseline=values["baseline"],
        slope=values["slope"],
        rmse=values["rmse"],
        r2=values["r2"],
        snr=values["snr"],
        valid=valid,
        layer_code=layer,
        fit_models=models,
    )


def result_dataframe(result: AnalysisResult) -> pd.DataFrame:
    loaded = result.prepared.loaded
    lower = result.delta - 1.96 * result.delta_se
    upper = result.delta + 1.96 * result.delta_se
    return pd.DataFrame(
        {
            loaded.coordinate_names[0]: loaded.x,
            loaded.coordinate_names[1]: loaded.y,
            loaded.coordinate_names[2]: loaded.z,
            "E_peak_cm-1": result.center_e,
            "A_peak_cm-1": result.center_a,
            "Delta_cm-1": result.delta,
            "Delta_SE_cm-1": result.delta_se,
            "Delta_95CI_low_cm-1": lower,
            "Delta_95CI_high_cm-1": upper,
            "E_amplitude": result.amplitude_e,
            "A_amplitude": result.amplitude_a,
            "FWHM_E_global_cm-1": result.prepared.global_fit.fwhm_e,
            "FWHM_A_global_cm-1": result.prepared.global_fit.fwhm_a,
            "Peak_SNR_min": result.snr,
            "Fit_R2": result.r2,
            "Fit_RMSE": result.rmse,
            "Fit_valid": result.valid,
            "Layer_code": result.layer_code,
            "Layer_candidate": result.layer_names(),
            "Signal_score": result.prepared.signal_score,
        }
    )


def export_result_csv(result: AnalysisResult, path: str | os.PathLike[str]) -> None:
    result_dataframe(result).to_csv(path, index=False, encoding="utf-8-sig")


def selected_spectrum_dataframe(result: AnalysisResult, row: int) -> pd.DataFrame:
    loaded = result.prepared.loaded
    return pd.DataFrame(
        {
            "Raman_shift_cm-1": result.prepared.fit_x,
            "Baseline_corrected_intensity": result.prepared.fit_spectra[row],
            "Two_peak_fit": result.fit_models[row],
            "Residual": result.prepared.fit_spectra[row] - result.fit_models[row],
        }
    )


def summary_text(result: AnalysisResult) -> str:
    valid = result.valid
    lines = [
        f"파일: {Path(result.prepared.loaded.path).name}",
        f"맵: {result.prepared.loaded.shape[1]} × {result.prepared.loaded.shape[0]} ({len(valid):,} spectra)",
        (
            "대표 피팅: "
            f"E={result.prepared.global_fit.center_e:.2f}, "
            f"A={result.prepared.global_fit.center_a:.2f}, "
            f"Δ={result.prepared.global_fit.delta:.2f} cm⁻¹"
        ),
        (
            "전역 선폭: "
            f"FWHM(E)={result.prepared.global_fit.fwhm_e:.2f}, "
            f"FWHM(A)={result.prepared.global_fit.fwhm_a:.2f} cm⁻¹"
        ),
        f"유효 피팅: {np.count_nonzero(valid):,}/{len(valid):,} ({100*np.mean(valid):.1f}%)",
    ]
    if np.any(valid):
        q = np.percentile(result.delta[valid], [5, 25, 50, 75, 95])
        lines.append(
            "Δ 분포(5/25/50/75/95%): " + ", ".join(f"{value:.2f}" for value in q) + " cm⁻¹"
        )
    for code in range(1, 6):
        count = int(np.count_nonzero(result.layer_code == code))
        lines.append(f"{LAYER_NAMES[code]}: {count:,}")
    lines.append("주의: AFM/reference가 없으므로 층수 표기는 후보 분류입니다.")
    return "\n".join(lines)
