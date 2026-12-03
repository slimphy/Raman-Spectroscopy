"""Ga2O3 ``only_Stokes``의 0 cm-1 부근 레이저 누설선 재측정.

이 선은 tilted notch filter를 통과한 *유효 선모양*이다. 따라서 결과는 해당 설정의
near-zero effective LSF 확인용이며, 전 파수 범위의 필터 비의존 spectrograph PSF로
간주하지 않는다.

산출물
  - 260813-ML_results/laser_psf_ga2o3_only_stokes.csv
  - 260813-ML_results/laser_psf_ga2o3_only_stokes_summary.csv
  - 260813-ML_results/laser_psf_ga2o3_only_stokes.png
"""
from __future__ import annotations

import glob
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import voigt_profile

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "260813-ML_results"
FWHM = 2.3548200450309493


def _gaussian(x, p):
    b0, b1, b2, amp, cen, sig = p
    return b0 + b1 * x + b2 * x * x + amp * np.exp(-0.5 * ((x - cen) / sig) ** 2)


def _split_gaussian(x, p):
    b0, b1, b2, amp, cen, sig_l, sig_r = p
    sig = np.where(x < cen, sig_l, sig_r)
    return b0 + b1 * x + b2 * x * x + amp * np.exp(-0.5 * ((x - cen) / sig) ** 2)


def _voigt(x, p):
    b0, b1, b2, amp, cen, sig_g, gam_l = p
    v = voigt_profile(x - cen, max(sig_g, 1e-8), max(gam_l, 1e-8))
    v0 = voigt_profile(0.0, max(sig_g, 1e-8), max(gam_l, 1e-8))
    return b0 + b1 * x + b2 * x * x + amp * v / v0


def _aic(residual, n_param):
    n = len(residual)
    rss = max(float(np.sum(residual ** 2)), 1e-30)
    return n * np.log(rss / n) + 2 * n_param


def fit_line(x, y, search=(-25.0, 25.0), fit_half=30.0):
    """Gaussian, split-Gaussian, free-Voigt를 같은 quadratic baseline에서 비교."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    sm = (x >= search[0]) & (x <= search[1])
    if sm.sum() < 12:
        return None
    c0 = float(x[sm][int(np.argmax(y[sm]))])
    m = (x >= c0 - fit_half) & (x <= c0 + fit_half)
    xx, yy = x[m], y[m]
    if len(xx) < 24:
        return None

    edge = np.abs(xx - c0) >= 0.62 * fit_half
    co = np.polyfit(xx[edge], yy[edge], 2)
    base0 = np.polyval(co, xx)
    amp0 = max(float(yy.max() - base0[np.argmax(yy)]), 1e-12)
    scale = max(amp0, float(np.ptp(yy)), 1e-12)
    yn = yy / scale
    con = co / scale
    noise = 1.4826 * np.median(np.abs((yn[edge] - np.polyval(con, xx[edge]))
                                      - np.median(yn[edge] - np.polyval(con, xx[edge]))))
    noise = max(float(noise), 1e-5)

    def solve(fun, p0, lo, hi):
        return least_squares(lambda p: fun(xx, p) - yn, p0, bounds=(lo, hi),
                             loss="soft_l1", f_scale=noise, max_nfev=12000)

    common_lo = [-np.inf, -np.inf, -np.inf, 0.0, c0 - 6.0]
    common_hi = [ np.inf,  np.inf,  np.inf, np.inf, c0 + 6.0]
    bg = [con[2], con[1], con[0]]
    g = solve(_gaussian, bg + [amp0 / scale, c0, 3.5],
              common_lo + [0.2], common_hi + [20.0])
    s = solve(_split_gaussian, bg + [amp0 / scale, c0, 3.5, 3.5],
              common_lo + [0.2, 0.2], common_hi + [20.0, 20.0])
    v = solve(_voigt, bg + [amp0 / scale, c0, 2.5, 1.0],
              common_lo + [0.1, 0.01], common_hi + [20.0, 20.0])
    if not (g.success and s.success and v.success):
        return None

    rg = _gaussian(xx, g.x) - yn
    rs = _split_gaussian(xx, s.x) - yn
    rv = _voigt(xx, v.x) - yn
    pg, ps, pv = g.x, s.x, v.x
    fwhm_l = 2.0 * pv[6]
    fwhm_g = FWHM * pv[5]
    fwhm_v = 0.5346 * fwhm_l + np.sqrt(0.2166 * fwhm_l ** 2 + fwhm_g ** 2)
    sig_l, sig_r = float(ps[5]), float(ps[6])
    return dict(
        center=float(ps[4]), amplitude=float(ps[3] * scale),
        noise=float(noise * scale), snr=float(ps[3] / noise),
        gaussian_fwhm=float(FWHM * pg[5]),
        split_fwhm=float(0.5 * FWHM * (sig_l + sig_r)),
        left_hwhm=float(0.5 * FWHM * sig_l),
        right_hwhm=float(0.5 * FWHM * sig_r),
        asymmetry=float((sig_r - sig_l) / (sig_r + sig_l)),
        sigma_ratio=float(sig_r / sig_l),
        voigt_fwhm=float(fwhm_v), voigt_gauss_fwhm=float(fwhm_g),
        voigt_lor_fwhm=float(fwhm_l),
        aic_gaussian=float(_aic(rg, 6)), aic_split=float(_aic(rs, 7)),
        aic_voigt=float(_aic(rv, 7)),
        split_over_gaussian_aic=float(_aic(rg, 6) - _aic(rs, 7)),
        fit_x=xx, fit_y=yn, split_y=_split_gaussian(xx, ps),
    )


def _load_two_column(path):
    df = pd.read_csv(path)
    x = df.iloc[:, 0].to_numpy(float); y = df.iloc[:, 1].to_numpy(float)
    o = np.argsort(x)
    return x[o], y[o]


def _map_files():
    return sorted(glob.glob(str(HERE / "260807-*" / "Ga2O3_20x20map_*ms_only_Stokes.csv")))


def collect():
    rows, representatives = [], {}
    for path in sorted(glob.glob(str(HERE / "260526_ML_data" / "Ga2O3_only_Stokes_*ms_*.csv"))):
        m = re.search(r"_(\d+)ms_(\d+)\.csv$", path)
        if not m:
            continue
        expo, idx = int(m.group(1)), int(m.group(2))
        x, y = _load_two_column(path)
        r = fit_line(x, y)
        if r is None:
            continue
        representatives.setdefault(f"repeat {expo}ms", r)
        rows.append({k: val for k, val in r.items() if not isinstance(val, np.ndarray)} |
                    dict(dataset="260526_repeat", exposure_ms=expo, spectrum=idx,
                         source=os.path.basename(path)))

    for path in _map_files():
        df = pd.read_csv(path)
        meta = {"X(um)", "Y(um)", "Z(um)"}
        cols = [c for c in df.columns if c not in meta]
        x = np.array([float(c) for c in cols]); Y = df[cols].to_numpy(float)
        o = np.argsort(x); x, Y = x[o], Y[:, o]
        expo = int(re.search(r"_(\d+)ms_only", path).group(1))
        for idx, y in enumerate(Y):
            r = fit_line(x, y)
            if r is None:
                continue
            if idx == len(Y) // 2:
                representatives[f"map {expo}ms"] = r
            rows.append({k: val for k, val in r.items() if not isinstance(val, np.ndarray)} |
                        dict(dataset="260807_map", exposure_ms=expo, spectrum=idx,
                             source=os.path.basename(path)))
    return pd.DataFrame(rows), representatives


def representative_fits():
    """노이즈가 큰 단일 map pixel 대신 그룹 median 선모양을 시각화한다."""
    reps = {}
    for expo in (100, 500):
        files = sorted(glob.glob(str(
            HERE / "260526_ML_data" / f"Ga2O3_only_Stokes_{expo}ms_*.csv")))
        spectra = [_load_two_column(path) for path in files]
        if spectra:
            x = spectra[0][0]
            y = np.median(np.vstack([np.interp(x, a, b) for a, b in spectra]), axis=0)
            reps[f"repeat {expo}ms median"] = fit_line(x, y)
    for path in _map_files():
        df = pd.read_csv(path)
        meta = {"X(um)", "Y(um)", "Z(um)"}
        cols = [c for c in df.columns if c not in meta]
        x = np.array([float(c) for c in cols]); Y = df[cols].to_numpy(float)
        o = np.argsort(x); x, Y = x[o], Y[:, o]
        expo = int(re.search(r"_(\d+)ms_only", path).group(1))
        reps[f"map {expo}ms median"] = fit_line(x, np.median(Y, axis=0))
    return {k: v for k, v in reps.items() if v is not None}


def summarize(df):
    valid = df[(df.snr >= 5.0) & df.split_fwhm.between(2.0, 20.0)].copy()
    metrics = ["center", "snr", "gaussian_fwhm", "split_fwhm", "left_hwhm",
               "right_hwhm", "asymmetry", "sigma_ratio", "voigt_fwhm",
               "voigt_gauss_fwhm", "voigt_lor_fwhm", "split_over_gaussian_aic"]
    rows = []
    for (dataset, expo), g in valid.groupby(["dataset", "exposure_ms"]):
        row = dict(dataset=dataset, exposure_ms=int(expo), n=int(len(g)))
        for name in metrics:
            a = g[name].to_numpy(float)
            row[name + "_median"] = float(np.median(a))
            row[name + "_p16"] = float(np.percentile(a, 16))
            row[name + "_p84"] = float(np.percentile(a, 84))
        rows.append(row)
    return valid, pd.DataFrame(rows)


def plot(valid, reps, path):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(reps), 1)))
    for color, (name, r) in zip(colors, sorted(reps.items())):
        x = r["fit_x"] - r["center"]
        y = r["fit_y"]
        b = np.median(np.r_[y[:5], y[-5:]])
        yn = (y - b) / max(float(np.max(y - b)), 1e-12)
        ax[0, 0].plot(x, yn, lw=1.0, alpha=0.8, color=color, label=name)
    ax[0, 0].axhline(0.5, color="0.5", ls=":", lw=1)
    ax[0, 0].set_xlim(-18, 18); ax[0, 0].set_ylim(-0.15, 1.15)
    ax[0, 0].set_title("center-aligned raw leakage lines")
    ax[0, 0].set_xlabel("offset from fitted center (cm-1)"); ax[0, 0].legend(fontsize=7)

    groups = [(f"{d.replace('_',' ')}\n{e}ms", g) for (d, e), g in
              valid.groupby(["dataset", "exposure_ms"])]
    labels = [q[0] for q in groups]
    ax[0, 1].boxplot([q[1].split_fwhm for q in groups], tick_labels=labels,
                     showfliers=False)
    ax[0, 1].axhline(8.0, color="crimson", ls="--", label="current 8.0")
    ax[0, 1].set_ylabel("split-Gaussian effective FWHM (cm-1)")
    ax[0, 1].set_title("effective width by acquisition"); ax[0, 1].tick_params(axis="x", labelsize=7)
    ax[0, 1].legend(fontsize=8)

    ax[1, 0].boxplot([q[1].sigma_ratio for q in groups], tick_labels=labels,
                     showfliers=False)
    ax[1, 0].axhline(1.0, color="0.4", ls=":")
    ax[1, 0].set_ylabel("right sigma / left sigma")
    ax[1, 0].set_title("notch-affected asymmetry"); ax[1, 0].tick_params(axis="x", labelsize=7)

    for (dataset, expo), g in valid.groupby(["dataset", "exposure_ms"]):
        ax[1, 1].scatter(g.voigt_gauss_fwhm, g.voigt_lor_fwhm, s=11, alpha=0.45,
                         label=f"{dataset} {expo}ms")
    ax[1, 1].set_xlabel("free-Voigt Gaussian FWHM (cm-1)")
    ax[1, 1].set_ylabel("free-Voigt Lorentzian FWHM (cm-1)")
    ax[1, 1].set_title("free-Voigt decomposition stability")
    ax[1, 1].legend(fontsize=6)
    fig.suptitle("Ga2O3 only_Stokes laser leakage: effective near-zero line shape", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df, _ = collect()
    reps = representative_fits()
    valid, summary = summarize(df)
    raw_path = OUT / "laser_psf_ga2o3_only_stokes.csv"
    sum_path = OUT / "laser_psf_ga2o3_only_stokes_summary.csv"
    fig_path = OUT / "laser_psf_ga2o3_only_stokes.png"
    df.to_csv(raw_path, index=False); summary.to_csv(sum_path, index=False)
    plot(valid, reps, fig_path)
    print(summary.to_string(index=False))
    print(f"\nvalid {len(valid)}/{len(df)}; saved {raw_path.name}, {sum_path.name}, {fig_path.name}")


if __name__ == "__main__":
    main()
