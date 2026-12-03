"""실측 단일 peak에 Gaussian vs Voigt fit을 겹쳐 그려 시각 비교 (+잔차, +semilog 꼬리)."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import methods as M
from lineshape_id import gaussian, voigt
from real_proxy import load_spectrum


def load_column(path, col=None):
    df = pd.read_csv(path)
    x = df.iloc[:, 0].values.astype(float)
    if df.shape[1] > 2:              # 여러 컬럼(맵/스캔): 총세기 최대 컬럼
        Y = df.iloc[:, 1:].values.astype(float)
        j = int(np.argmax(Y.sum(0)))
        y = Y[:, j]
    else:
        y = df.iloc[:, 1].values.astype(float)
    o = np.argsort(x)
    return x[o], y[o]


def fit_one(path, c0, half=45):
    x, y = load_column(path)
    yb = np.clip(y - M.arpls_baseline(y, lam=1e5), 0, None)
    noise = M._est_noise(y)
    m = (x > c0 - half) & (x < c0 + half)
    xw, yw = x[m], yb[m]
    pg, _ = curve_fit(gaussian, xw, yw, p0=[yw.max(), c0, 15],
                      bounds=([0, c0 - 15, 1], [np.inf, c0 + 15, 200]), maxfev=8000)
    pv, _ = curve_fit(voigt, xw, yw, p0=[yw.max(), c0, 15, 15],
                      bounds=([0, c0 - 15, 0.5, 0.5], [np.inf, c0 + 15, 200, 200]), maxfev=8000)
    rg = np.sqrt(np.mean((yw - gaussian(xw, *pg)) ** 2)) / noise
    rv = np.sqrt(np.mean((yw - voigt(xw, *pv)) ** 2)) / noise
    return xw, yw, gaussian(xw, *pg), voigt(xw, *pv), rg, rv, noise


cases = [("SiC_linear_scan_cross.csv", 783.0, "SiC  TO peak @783"),
         ("Ga2O3__with_anti_Stokes_100ms_5.csv", 477.0, "Ga2O3  peak @477")]

fig, ax = plt.subplots(2, 3, figsize=(16, 9))
for r, (path, c0, ttl) in enumerate(cases):
    xw, yw, yg, yv, rg, rv, noise = fit_one(path, c0)
    # 1) 선형 overlay
    a = ax[r, 0]
    a.plot(xw, yw, "o", ms=2.5, color="0.4", label="real data")
    a.plot(xw, yg, color="tab:orange", lw=1.8, label=f"Gaussian  (resid {rg:.1f}σ)")
    a.plot(xw, yv, color="crimson", lw=1.8, label=f"Voigt  (resid {rv:.1f}σ)")
    a.set_title(f"{ttl}  — linear"); a.legend(fontsize=8); a.set_xlabel("Raman shift (cm-1)")
    # 2) semilog: 꼬리에서 Lorentzian vs Gaussian 차이
    a = ax[r, 1]
    a.semilogy(xw, np.clip(yw, noise * 0.3, None), "o", ms=2.5, color="0.4", label="real data")
    a.semilogy(xw, np.clip(yg, noise * 0.3, None), color="tab:orange", lw=1.8, label="Gaussian")
    a.semilogy(xw, np.clip(yv, noise * 0.3, None), color="crimson", lw=1.8, label="Voigt")
    a.set_title("log-y (peak WINGS: Gaussian decays too fast)"); a.legend(fontsize=8)
    a.set_xlabel("Raman shift (cm-1)")
    # 3) 잔차
    a = ax[r, 2]
    a.axhline(0, color="k", lw=0.6)
    a.axhspan(-noise, noise, color="0.85", label="±noise")
    a.plot(xw, yw - yg, color="tab:orange", lw=1.5, label="Gaussian residual")
    a.plot(xw, yw - yv, color="crimson", lw=1.5, label="Voigt residual")
    a.set_title("residual (Gaussian: W-shape wing misfit)"); a.legend(fontsize=8)
    a.set_xlabel("Raman shift (cm-1)")

fig.suptitle("Real peaks are Voigt/Lorentzian, NOT Gaussian — Gaussian misses the wings", fontsize=13)
fig.tight_layout()
fig.savefig("eval_harness/_gauss_vs_voigt.png", dpi=125)
print("saved eval_harness/_gauss_vs_voigt.png")
