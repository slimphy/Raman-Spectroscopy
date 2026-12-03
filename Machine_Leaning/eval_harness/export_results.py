"""
신규 실측 데이터(260807-ML학습데이터)를 물질별/노출시간별로 1개 랜덤 위치씩 뽑아
ML 분석 결과를 전체 스펙트럼 영역으로 시각화 -> 260813-ML_results/ 에 저장.

각 그림: raw(baseline 제거) / denoised / ML 재구성 / 검출 peak 위치 + 파라미터 표
"""
from __future__ import annotations
import os, re
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

import ml_predictor as ML
import methods as M
from validate_new_data import load_map

SRC = "260807-ML학습데이터"
OUT = "260813-ML_results"
THR = ML.DEFAULT_THR


def parse(fn):
    """파일명 -> (물질, 노출ms, 변형)"""
    base = fn[:-4]
    m = re.search(r"_(\d+)ms", base)
    expo = int(m.group(1)) if m else 0
    mat = base.split("_20x20map")[0]
    tail = base.split("ms", 1)[1].strip("_") if "ms" in base else ""
    return mat, expo, tail


def analyze_one(x, y, model, device):
    r = ML.predict_peaks(
        model, device, x, y, thr=THR, mirror_assist=True,
        thr_broad=THR if model.broad_head else None, fit_amplitudes=True,
        tie_mirror_widths=True, grid_mode="auto")
    recon = M.render_intrinsic(r["grid"]["x"], r["A"], r["C"], r["G"],
                               r["envelope"], r["noise"])
    return dict(noise=r["noise"], heat=r["heat"], A=r["A"], C=r["C"], G=r["G"],
                conf=r["confidence"], base_removed=r["envelope"], recon=recon,
                grid=r["grid"])


def plot_file(path, model, device, pos=None, rng=None):
    fn = os.path.basename(path)
    mat, expo, tail = parse(fn)
    x, Y = load_map(path)
    if pos is None:
        pos = int(rng.integers(0, Y.shape[0]))
    y = Y[pos]
    r = analyze_one(x, y, model, device)
    yc = np.clip(M.m_savgol_arpls(x, y, window=9), 0, None)

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.0], hspace=0.45)

    # (1) 전체 영역
    ax = fig.add_subplot(gs[0])
    ax.plot(x, r["base_removed"], lw=0.5, color="0.75", label="raw (baseline removed)")
    ax.plot(x, yc, lw=1.0, color="tab:blue", alpha=0.75, label="denoised (SG+arPLS)")
    ax.plot(x, r["recon"], lw=1.1, color="crimson", label=f"ML reconstruction ({len(r['C'])} peaks)")
    if len(r["C"]):
        ax.plot(r["C"], np.zeros_like(r["C"]), "v", color="crimson", ms=5)
    ax.set_xlim(x.min(), x.max())
    ax.set_title(f"{mat}  {expo}ms {tail}   |  map position #{pos}   |  "
                 f"noise={r['noise']:.1f} counts,  thr={THR}")
    ax.legend(fontsize=8, loc="upper right"); ax.set_xlabel("Raman shift (cm-1)")

    # (2) 신호 영역 확대 (검출 peak이 있는 범위)
    ax2 = fig.add_subplot(gs[1])
    if len(r["C"]):
        lo, hi = r["C"].min() - 80, r["C"].max() + 80
    else:
        lo, hi = x.min(), x.max()
    ax2.plot(x, yc, lw=1.4, color="tab:blue", alpha=0.7, label="denoised")
    ax2.plot(x, r["recon"], lw=1.3, color="crimson", label="ML")
    for c in r["C"]:
        ax2.axvline(c, color="crimson", ls=":", lw=0.7)
    ax2.set_xlim(lo, hi)
    m = (x >= lo) & (x <= hi)
    if m.any():
        ax2.set_ylim(0, max(r["recon"][m].max(), yc[m].max()) * 1.15 + 1e-9)
    ax2.set_title("signal region (detected peak positions marked)")
    ax2.legend(fontsize=8); ax2.set_xlabel("Raman shift (cm-1)")

    # (3) 검출 peak 파라미터 표
    ax3 = fig.add_subplot(gs[2]); ax3.axis("off")
    if len(r["C"]):
        order = np.argsort(-r["conf"])
        rows = []
        for j in order[:14]:
            c = r["C"][j]
            fw_meas = M._voigt_fwhm(M.INSTRUMENT_GAUSS_FWHM, 2 * r["G"][j])
            fw_int = max(2 * r["G"][j] - M.INSTRUMENT_LOR_FWHM, 0.5)
            hgt = r["recon"][max(0, int(np.argmin(np.abs(x - c))) - 3):
                             int(np.argmin(np.abs(x - c))) + 4].max()
            rows.append([f"{c:.1f}", f"{r['conf'][j]:.2f}", f"{hgt:.0f}",
                         f"{fw_meas:.1f}", f"{fw_int:.1f}"])
        tbl = ax3.table(cellText=rows,
                        colLabels=["center (cm-1)", "confidence", "height",
                                   "FWHM meas", "FWHM intrinsic"],
                        cellLoc="center", bbox=[0.0, 0.0, 1.0, 0.90])
        tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1, 1.25)
        ax3.set_title(f"detected peaks (top {min(14,len(rows))} by confidence)  "
                      f"— instrument G{M.INSTRUMENT_GAUSS_FWHM:.1f}/L{M.INSTRUMENT_LOR_FWHM:.1f} removed",
                      fontsize=9, pad=8)
    else:
        ax3.text(0.5, 0.5, "no peaks detected", ha="center")

    name = f"{mat}_{expo:03d}ms{('_' + tail) if tail else ''}_pos{pos}.png"
    fig.savefig(os.path.join(OUT, name), dpi=115, bbox_inches="tight")
    plt.close(fig)
    return name, len(r["C"]), pos


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ML.load_model("raman_peaknet.pth", device=dev)
    rng = np.random.default_rng(20260807)
    files = sorted(f for f in os.listdir(SRC) if f.endswith(".csv"))
    print(f"{len(files)}개 파일 처리 -> {OUT}/")
    for f in files:
        try:
            name, npk, pos = plot_file(os.path.join(SRC, f), model, dev, rng=rng)
            print(f"  {name:52s} peaks={npk:3d} (pos {pos})")
        except Exception as e:
            print(f"  [ERROR] {f}: {e}")
    print("완료")
