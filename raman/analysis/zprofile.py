"""Z 프로파일 분석: 표면·계면·두께 (기존 Homoepi 계산을 함수로 분리).

- 표면: '표면 찾기' 규칙(surface.detect_surface)으로 찾는다.
- 계면: 계면 밴드(기본 950–1000 cm⁻¹)의 무게중심이 sigmoid로 바뀌는 지점 (기존 Homoepi와 같음).
         표면 근처(ignore_dist 이내)는 빼고 맞춘다.
- 두께 = |계면 − 표면|
"""

from __future__ import annotations

import numpy as np

from .spectral import band_signal
from .surface import detect_surface


def _sigmoid(z, a, b, z0, k):
    return a + (b - a) / (1 + np.exp(-(z - z0) / (np.abs(k) + 1e-3)))


def find_interface(z, spectra, waves, band=(975.0, 50.0), surface_z=np.nan, ignore_dist=1.0, crop_dist=1.5):
    from scipy.optimize import curve_fit
    z = np.asarray(z, dtype=float)
    order = np.argsort(z)
    z, spectra = z[order], np.asarray(spectra, dtype=float)[order]
    keep = z >= z[0] + crop_dist
    if np.count_nonzero(keep) >= 4:
        z, spectra = z[keep], spectra[keep]
    c, w = band
    m = (waves >= c - w / 2) & (waves <= c + w / 2)
    if np.count_nonzero(m) < 3:
        return np.nan, "계면 밴드가 파수축 밖에 있음"
    seg = spectra[:, m]
    seg = seg - seg.min(axis=1, keepdims=True)
    wsq = seg ** 2
    com = np.sum(wsq * waves[m], axis=1) / (np.sum(wsq, axis=1) + 1e-9)
    norm = (com - com.min()) / (np.ptp(com) + 1e-9)
    valid = np.abs(z - surface_z) >= ignore_dist if np.isfinite(surface_z) else np.ones_like(z, bool)
    if np.count_nonzero(valid) < 4:
        return np.nan, "계면 맞춤에 쓸 점이 부족함"
    try:
        bounds = ([-0.2, 0.8, z.min(), 0.01], [0.2, 1.2, z.max(), 5.0])
        p, _ = curve_fit(_sigmoid, z[valid], norm[valid], p0=[0, 1, float(np.mean(z)), 0.5],
                         bounds=bounds, maxfev=1000)
        return float(p[2]), ""
    except Exception as exc:
        return np.nan, f"계면 맞춤 실패: {exc}"


def analyze_sweep(z, spectra, waves, rule, interface_band=None):
    """한 포인트의 Z 스윕 결과 → 표면, 계면, 두께, 신호 곡선."""
    c, w = rule["band"]
    sig = band_signal(waves, spectra, c, w)
    r = detect_surface(z, sig, rule["method"], rule.get("min_contrast", 0.2))
    out = {"surface_z": r.z if r.ok else np.nan, "surface_ok": bool(r.ok), "surface_reason": r.reason,
           "contrast": r.contrast, "signal": sig, "interface_z": np.nan, "interface_ok": False,
           "thickness": np.nan}
    if interface_band is not None:
        zi, why = find_interface(z, spectra, waves, interface_band, out["surface_z"])
        out["interface_z"] = zi
        out["interface_ok"] = bool(np.isfinite(zi))
        out["interface_reason"] = why
        if r.ok and np.isfinite(zi):
            out["thickness"] = abs(zi - r.z)
    return out
