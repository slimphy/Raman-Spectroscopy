"""
raw / classical / ML 의 선폭(FWHM) 비교 시각화.
각 peak 영역을 확대해 (a) 실제 스케일 (b) 높이 정규화 로 보여줘 선폭 변화를 직접 비교.
"""
from __future__ import annotations
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ml_predictor as ML
import methods as M
from validate_new_data import load_map


def fwhm_of(x, y, c, half=45):
    """곡선에서 중심 c 근처 peak의 FWHM을 직접 측정 (반높이 교차점)."""
    m = (x > c - half) & (x < c + half)
    xw, yw = x[m], y[m]
    if len(xw) < 5 or yw.max() <= 0:
        return np.nan
    i = int(np.argmax(yw))
    hm = yw[i] / 2.0
    # 좌
    l = i
    while l > 0 and yw[l] > hm:
        l -= 1
    r = i
    while r < len(yw) - 1 and yw[r] > hm:
        r += 1
    if l == 0 or r == len(yw) - 1:
        return np.nan
    xl = np.interp(hm, [yw[l], yw[l + 1]], [xw[l], xw[l + 1]])
    xr = np.interp(hm, [yw[r], yw[r - 1]], [xw[r], xw[r - 1]])
    return abs(xr - xl)


def make_figure(fn, centers, out_png, pos=60, device="cpu", ckpt="raman_peaknet.pth"):
    x, Y = load_map("260807-ML학습데이터/" + fn)
    y = Y[pos]
    raw = np.clip(y - M.arpls_baseline(y, lam=1e5), 0, None)     # baseline만 제거한 원본
    cls = M.m_fit_resynth_voigt(x, y)                            # classical
    model = ML.load_model(ckpt, device=device)
    ml = ML.make_ml_enhance(model, device)(x, y)                 # ML

    n = len(centers)
    fig, ax = plt.subplots(2, n, figsize=(4.6 * n, 8))
    if n == 1:
        ax = ax.reshape(2, 1)
    for k, c in enumerate(centers):
        lo, hi = c - 45, c + 45
        m = (x >= lo) & (x <= hi)
        fw_raw = fwhm_of(x, raw, c); fw_cls = fwhm_of(x, cls, c); fw_ml = fwhm_of(x, ml, c)

        # (위) 실제 스케일
        a = ax[0, k]
        a.plot(x[m], raw[m], lw=1.6, color="0.45", label=f"raw  FWHM={fw_raw:.1f}")
        a.plot(x[m], cls[m], lw=1.4, color="tab:green", label=f"classical  FWHM={fw_cls:.1f}")
        a.plot(x[m], ml[m], lw=1.4, color="crimson", label=f"ML  FWHM={fw_ml:.1f}")
        a.set_xlim(lo, hi); a.set_title(f"@ {c:.0f} cm-1  (actual scale)")
        a.legend(fontsize=7); a.set_xlabel("Raman shift (cm-1)")

        # (아래) 높이 정규화 -> 선폭만 직접 비교
        a = ax[1, k]
        for arr, col, lab, fw in [(raw, "0.45", "raw", fw_raw), (cls, "tab:green", "classical", fw_cls),
                                  (ml, "crimson", "ML", fw_ml)]:
            seg = arr[m]
            pk = seg.max() if seg.max() > 0 else 1.0
            a.plot(x[m], seg / pk, lw=1.5, color=col, label=f"{lab}  {fw:.1f} cm-1")
        a.axhline(0.5, color="k", lw=0.6, ls=":", label="half max")
        a.set_xlim(lo, hi); a.set_ylim(0, 1.1)
        a.set_title("height-normalized (width comparison)")
        a.legend(fontsize=7); a.set_xlabel("Raman shift (cm-1)")

    fig.suptitle(f"{fn}  pos#{pos}   linewidth: raw vs classical vs ML "
                 f"(instrument G{M.INSTRUMENT_GAUSS_FWHM:.0f}/L{M.INSTRUMENT_LOR_FWHM:.0f} removed)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=125, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_png}")
    for c in centers:
        print(f"   @{c:6.1f}: raw {fwhm_of(x,raw,c):5.1f} -> classical {fwhm_of(x,cls,c):5.1f} "
              f"-> ML {fwhm_of(x,ml,c):5.1f} cm-1")


if __name__ == "__main__":
    make_figure("Ga2O3_20x20map_100ms.csv", [423.7, 481.9, 659.0],
                "260807-ML_results/_linewidth_Ga2O3.png")
    make_figure("SiC_20x20map_100ms_sucface.csv", [785.0, 972.2],
                "260807-ML_results/_linewidth_SiC.png", pos=51)
