"""
[과거 진단용, 전역 PSF 교정값으로 사용 금지]

Si 520.7cm-1 peak으로 장비 PSF(Gaussian 성분)를 추정했던 코드.
Si 고유 Lorentzian은 RT에서 ~3.5cm-1로 매우 좁아, 측정 폭은 사실상 장비 응답.
free Voigt fit -> Gaussian FWHM = 장비 PSF, Lorentzian FWHM = 고유(참고).

후속 확인에서 Si보다 좁은 시료 peak과 tilted-notch Ga2O3 레이저 누설선의 취득군별
폭 변화가 확인됐다. 최신 near-zero 유효 선모양 측정은 measure_laser_psf.py를 사용한다.
"""
import glob
import os
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import voigt_profile
from scipy.signal import find_peaks
import methods as M

_FWHM = 2.3548200450309493
SPEC_DIR = os.path.join("spectrum")


def load(path):
    df = pd.read_csv(path)
    x = df.iloc[:, 0].values.astype(float)
    y = df.iloc[:, 1].values.astype(float)
    o = np.argsort(x)
    return x[o], y[o]


def voigt(x, a, c, sg, gl):
    v = voigt_profile(x - c, max(sg, 1e-6), max(gl, 1e-6))
    v0 = voigt_profile(np.array([0.0]), max(sg, 1e-6), max(gl, 1e-6))[0]
    return a * v / v0


def measure_one(x, y, near=520.7, half=45):
    yb = np.clip(y - M.arpls_baseline(y, lam=1e5), 0, None)
    # 520 근처 최대
    win = (x > near - 60) & (x < near + 60)
    if win.sum() < 10:
        return None
    j = np.argmax(np.where(win, yb, -1))
    c0 = x[j]
    m = (x > c0 - half) & (x < c0 + half)
    xw, yw = x[m], yb[m]
    try:
        p, _ = curve_fit(voigt, xw, yw, p0=[yw.max(), c0, 5, 2],
                         bounds=([0, c0 - 8, 0.3, 0.05], [np.inf, c0 + 8, 40, 40]), maxfev=12000)
    except Exception:
        return None
    fwhm_g = p[2] * _FWHM       # 장비 Gaussian
    fwhm_l = p[3] * 2.0         # 고유 Lorentzian
    fwhm_meas = 0.5346 * fwhm_l + np.sqrt(0.2166 * fwhm_l ** 2 + fwhm_g ** 2)
    return p[1], fwhm_meas, fwhm_g, fwhm_l


if __name__ == "__main__":
    for expo in ["100ms", "50ms", "20ms"]:
        files = sorted(glob.glob(os.path.join(SPEC_DIR, f"Si-{expo}-*.csv")))
        rows = []
        for f in files:
            x, y = load(f)
            r = measure_one(x, y)
            if r:
                rows.append(r)
        if not rows:
            print(f"{expo}: no fit"); continue
        arr = np.array(rows)
        print(f"\n=== Si-{expo}  ({len(rows)} spectra) ===")
        print(f"  peak center : {np.median(arr[:,0]):.2f} cm-1")
        print(f"  measured FWHM : {np.median(arr[:,1]):.2f} cm-1  (std {np.std(arr[:,1]):.2f})")
        print(f"  instrument Gaussian PSF : {np.median(arr[:,2]):.2f} cm-1  (std {np.std(arr[:,2]):.2f})  <== 이 값")
        print(f"  intrinsic Lorentzian    : {np.median(arr[:,3]):.2f} cm-1  (Si RT 기대 ~3-4)")
