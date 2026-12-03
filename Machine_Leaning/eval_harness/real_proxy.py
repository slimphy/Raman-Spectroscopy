"""
실측 데이터용 '정답 없는(GT-free)' 프록시 지표.

합성 데이터로는 못 잡는 것들을 실측에서 검증한다. 특히:
  - scale_linearity : f(c*y) == c*f(y) 인가? (비선형 -> 세기비 왜곡, 문제4)
  - blank_spurious  : 신호 없는 영역에 가짜 peak을 만드는가? (문제1)
  - recon_residual  : 대칭 Gaussian 합으로 실측(비대칭) peak을 재현할 때 남는 잔차.
                      큰 잔차 = 비대칭 misfit -> 하나의 비대칭 peak을 둘로 쪼갤 위험(사용자 지적).
사용:
  python eval_harness/real_proxy.py "<csv경로>"
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import methods as M


def load_spectrum(path):
    df = pd.read_csv(path)
    x = df.iloc[:, 0].values.astype(float)
    y = df.iloc[:, 1].values.astype(float)
    o = np.argsort(x)
    return x[o], y[o]


def scale_linearity(method, x, y, factors=(0.5, 2.0, 4.0)):
    """method가 진폭에 대해 선형인지. 0에 가까울수록 세기비 보존."""
    base = method(x, y)
    denom_ref = np.max(np.abs(base)) or 1.0
    devs = []
    for c in factors:
        yc = method(x, c * y)
        devs.append(np.median(np.abs(yc - c * base)) / (c * denom_ref))
    return float(np.mean(devs))


def blank_spurious(x, y_clean, y_out, frac=0.05, k=2.0):
    """정답 없이 '배경'을 y_clean 하위영역으로 잡고, 거기서 출력 peak 수/거칠기."""
    thr = frac * (y_clean.max() if y_clean.max() > 0 else 1.0)
    bg = y_clean < thr
    noise = M._est_noise(y_clean)
    idx, _ = find_peaks(y_out, prominence=max(k * noise, 1e-12))
    spur = int(np.sum(bg[idx])) if len(idx) else 0
    rough = float(np.mean(np.abs(np.diff(y_out[bg])))) if bg.sum() > 1 else np.nan
    return spur, rough


def recon_residual(x, y_clean):
    """대칭 Gaussian fit의 잔차 = 비대칭 misfit 지표.
    각 fitted peak 창에서 max|resid|/peak height 의 중앙값.
    또한 '한 실측 peak에 몇 개의 Gaussian이 올라갔나'(splitting) 추정."""
    amp, cen, sig = M.fit_peaks(x, y_clean, noise=M._est_noise(y_clean))
    if len(amp) == 0:
        return np.nan, 0, 0
    model = M._multi_gauss(np.concatenate([amp, cen, sig]), x)
    resid = y_clean - model
    dx = np.median(np.diff(x))
    rel = []
    for a, c, s in zip(amp, cen, sig):
        m = (x > c - 2 * s) & (x < c + 2 * s)
        if m.sum() > 2 and a > 0:
            rel.append(np.max(np.abs(resid[m])) / a)
    med_rel = float(np.median(rel)) if rel else np.nan

    # splitting 추정: 실측에서 robust하게 검출한 peak 대비 fit이 더 많은 Gaussian을 썼나
    idx, _ = find_peaks(y_clean, prominence=max(5 * M._est_noise(y_clean),
                                                0.01 * y_clean.max()))
    n_robust = len(idx)
    n_fit = len(amp)
    return med_rel, n_fit, n_robust


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "Ga2O3__with_anti_Stokes_100ms_5.csv"
    x, y = load_spectrum(path)
    y_clean = np.clip(M.m_savgol_arpls(x, y), 0, None)
    y_fit = M.m_fit_resynth(x, y)

    print(f"\n=== Real-data proxy: {path} ===")
    print(f"n={len(x)}, x[{x.min():.0f},{x.max():.0f}], y_max={y.max():.4g}\n")

    lin_fit = scale_linearity(M.m_fit_resynth, x, y)
    lin_lin = scale_linearity(M.m_savgol_arpls, x, y)
    print(f"scale_linearity (0이 이상적, 낮을수록 비율보존)")
    print(f"   savgol+arpls (선형기준) : {lin_lin:.4f}")
    print(f"   fit_resynth            : {lin_fit:.4f}")

    spur, rough = blank_spurious(x, y_clean, y_fit)
    print(f"\nblank_spurious (배경 가짜 peak 수) : {spur}   background roughness={rough:.2e}")

    med_rel, n_fit, n_robust = recon_residual(x, y_clean)
    print(f"\nrecon_residual (대칭 Gaussian misfit, 클수록 비대칭) : {med_rel:.3f}")
    print(f"   robust 검출 peak 수 = {n_robust}, fit이 쓴 Gaussian 수 = {n_fit}"
          f"   {'<-- 과다: 비대칭 peak을 쪼갰을 가능성' if n_fit > n_robust * 1.3 else ''}")
