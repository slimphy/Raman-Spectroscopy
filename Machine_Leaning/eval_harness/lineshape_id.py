"""
실측 peak의 lineshape 판정.
고립된 강한 peak에 여러 lineshape를 fit하고 '잔차 RMS / 노이즈'로 랭킹.
가장 낮은 것이 실제 lineshape. 비대칭(EMG/Fano)이 대칭(Gaussian/Voigt)보다 확실히 낮으면
=> 비대칭 모델을 fitting에 써야 함(안 그러면 하나의 peak을 둘로 쪼갬).
"""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import voigt_profile
from scipy.stats import exponnorm
from scipy.signal import find_peaks
import methods as M
from real_proxy import load_spectrum


def gaussian(x, a, c, fwhm):
    s = fwhm / 2.3548
    return a * np.exp(-0.5 * ((x - c) / s) ** 2)


def lorentz(x, a, c, fwhm):
    g = fwhm / 2.0
    return a / (1 + ((x - c) / g) ** 2)


def voigt(x, a, c, fg, fl):
    sigma = max(fg, 1e-6) / 2.3548
    gamma = max(fl, 1e-6) / 2.0
    v = voigt_profile(x - c, sigma, gamma)
    v0 = voigt_profile(np.array([0.0]), sigma, gamma)[0]
    return a * v / max(v0, 1e-12)


def emg(x, a, c, scale, K):          # 비대칭(skew)
    p = exponnorm.pdf(x, max(K, 1e-3), loc=c, scale=max(scale, 1e-3))
    return a * p / max(p.max(), 1e-12)


def fano(x, a, c, fwhm, q):          # 비대칭(공명)
    eps = (x - c) / (fwhm / 2.0)
    f = (q + eps) ** 2 / (1 + eps ** 2)
    return a * f / (1 + q ** 2)


MODELS = {
    "Gaussian(3)":   (gaussian, lambda a, c, w: [a, c, w],        ([0, -np.inf, 1], [np.inf, np.inf, 200])),
    "Lorentzian(3)": (lorentz,  lambda a, c, w: [a, c, w],        ([0, -np.inf, 1], [np.inf, np.inf, 200])),
    "Voigt(4)":      (voigt,    lambda a, c, w: [a, c, w, w],     ([0, -np.inf, 0.5, 0.5], [np.inf, np.inf, 200, 200])),
    "EMG-skew(4)":   (emg,      lambda a, c, w: [a, c, w / 2, 1.5], ([0, -np.inf, 0.5, 0.05], [np.inf, np.inf, 200, 20])),
    "Fano(4)":       (fano,     lambda a, c, w: [a, c, w, -5.0],  ([0, -np.inf, 1, -50], [np.inf, np.inf, 200, 50])),
}


def isolated_peaks(x, y, noise, iso_cm=45.0, k=12.0, n=6):
    idx, _ = find_peaks(y, prominence=max(k * noise, 0.04 * y.max()))
    c = x[idx]
    keep = []
    for i, ci in enumerate(c):
        others = np.delete(c, i)
        if len(others) == 0 or np.min(np.abs(others - ci)) > iso_cm:
            keep.append(idx[i])
    keep = sorted(keep, key=lambda j: -y[j])[:n]
    return np.array(keep)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "Ga2O3__with_anti_Stokes_100ms_5.csv"
    x, y = load_spectrum(path)
    base = M.arpls_baseline(y, lam=1e5)
    yb = np.clip(y - base, 0, None)                 # baseline만 제거(모양 보존, savgol 안 씀)
    noise = M._est_noise(y)

    peaks = isolated_peaks(x, yb, noise)
    print(f"\n=== Lineshape ID: {path} ===")
    print(f"noise~{noise:.2e}, 고립 강한 peak {len(peaks)}개 분석 (잔차RMS/노이즈, 낮을수록 잘맞음)\n")

    dx = np.median(np.diff(x))
    agg = {k: [] for k in MODELS}
    header = "  peak(cm-1)  " + "".join(f"{k:>15s}" for k in MODELS)
    print(header)
    for j in peaks:
        c0 = x[j]
        half = 40
        m = (x > c0 - half) & (x < c0 + half)
        xw, yw = x[m], yb[m]
        w0 = 15.0
        row = f"  {c0:9.1f}   "
        for name, (fn, init, bnds) in MODELS.items():
            try:
                p0 = init(yw.max(), c0, w0)
                popt, _ = curve_fit(fn, xw, yw, p0=p0, bounds=bnds, maxfev=8000)
                rms = np.sqrt(np.mean((yw - fn(xw, *popt)) ** 2)) / noise
            except Exception:
                rms = np.nan
            agg[name].append(rms)
            row += f"{rms:15.2f}"
        print(row)

    print("\n  " + "-" * 60)
    print("  평균        " + "".join(f"{np.nanmean(agg[k]):15.2f}" for k in MODELS))
    best = min(MODELS, key=lambda k: np.nanmean(agg[k]))
    sym = min(["Gaussian(3)", "Lorentzian(3)", "Voigt(4)"], key=lambda k: np.nanmean(agg[k]))
    print(f"\n  최적 lineshape       : {best}")
    print(f"  최적 '대칭' lineshape : {sym}")
    gain = np.nanmean(agg[sym]) / max(np.nanmean(agg[best]), 1e-9)
    if best in ("EMG-skew(4)", "Fano(4)") and gain > 1.3:
        print(f"  => 비대칭 모델이 대칭보다 {gain:.1f}배 잘 맞음: 비대칭 fitting 필수 (쪼갬 방지)")
    else:
        print(f"  => 대칭 모델로 충분해 보임 (비대칭 이득 {gain:.2f}배)")
