"""
랜덤 합성 학습데이터 위에 세 가지를 겹쳐 보여준다.
  ● 정답(GT)      : 합성기가 실제로 넣은 peak 중 '분리 가능하고 관측 가능한' 단위
  ▲ 고전(classical): methods.fit_peaks_voigt (savgol -> arpls -> Voigt joint fit)
  ▼ ML            : ml_predictor 검출 (production 경로, thr=0.80)

Stage 1 관점이므로 '개수'가 주인공이고 위치는 대략만 본다.
사용: python eval_harness/show_detection.py [ckpt] [n_samples] [seed]
"""
from __future__ import annotations
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.family"] = "Malgun Gothic"
matplotlib.rcParams["axes.unicode_minus"] = False
from scipy.signal import savgol_filter

import methods as M
import ml_predictor as ML
from synth import generate_sample
from stage1_count import detect, gt_units, match_1to1, TOL


def classical_peaks(x, y):
    """고전 파이프라인의 검출 위치(개수 비교용)."""
    noise = M._est_noise(y)
    z = savgol_filter(y, 9, 3)
    y_clean = np.clip(z - M.arpls_baseline(z, lam=1e5), 0, None)
    _, C, _ = M.fit_peaks_voigt(x, y_clean, psf_fwhm=M.INSTRUMENT_GAUSS_FWHM, noise=noise)
    return np.sort(C)


THR = ML.DEFAULT_THR          # production 운용 임계

REAL_FILES = ["Ga2O3_20x20map_100ms.csv", "Ga2O3_20x20map_10ms.csv",
              "Ga2O3_20x20map_100ms_only_Stokes.csv",
              "SiC_20x20map_100ms_sucface.csv", "SiC_20x20map_100ms_sub.csv",
              "Si_20x20map_100ms.csv", "Si_20x20map_10ms.csv",
              "GaN_on_Si_20x20map_100ms.csv", "GaN_on_Si_20x20map_10ms.csv"]


def real_reference(x, Y, k_prom=10.0):
    """실측의 '정답 대용': 맵 121개 평균에서 주변 대비 k_prom·σ 이상 솟은 위치.

    평균은 노이즈를 √N로 줄이므로 단일 스펙트럼보다 훨씬 믿을 만하다. 단 기준은
    height가 아니라 **prominence**여야 한다 — 평균 스펙트럼은 노이즈가 매우 작아
    height 5σ로 잡으면 미세한 굴곡까지 걸려 SiC에서 110개가 나온다(물리적으로 불가).
    prominence 10σ 기준: Ga2O3 12 / SiC 9 / Si 10 / GaN 10 개로 타당한 범위.
    (참조용 목록이지 절대 정답은 아니다 — 약한 실재 밴드는 이 기준 아래에 있을 수 있다.)
    """
    from scipy.signal import find_peaks
    ym = Y.mean(0)
    env = np.clip(ym - M.arpls_baseline(ym, lam=1e5), 0, None)
    nz = M._est_noise_robust(ym)
    dx = float(np.median(np.abs(np.diff(x))))
    idx, _ = find_peaks(env, prominence=k_prom * nz,
                        distance=max(int(round(M.INSTRUMENT_GAUSS_FWHM / dx)), 3))
    return x[idx], env, ym


def main_real(ckpt="raman_peaknet.pth", seed=5):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ML.load_model(ckpt, device=dev)
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(REAL_FILES), 1, figsize=(15, 3.5 * len(REAL_FILES)))
    rows = []
    for ax, fn in zip(np.atleast_1d(axes), REAL_FILES):
        from validate_new_data import load_map
        x, Y = load_map("260807-ML학습데이터/" + fn)
        i = int(rng.integers(0, Y.shape[0]))
        y = Y[i]
        ref, env_m, _ = real_reference(x, Y)
        env = np.clip(y - M.arpls_baseline(y, lam=1e5), 0, None)

        C_ml, _ = detect(model, dev, x, y, thr=THR, thr_broad=THR)
        C_cl = classical_peaks(x, y)
        top = max(env.max(), 1e-9)
        for c in ref:
            ax.axvline(c, color="0.85", lw=0.8, zorder=0)
        ax.plot(x, env, lw=0.5, color="0.55", label="단일 스펙트럼 (baseline 제거)")
        ax.plot(x, env_m * (env.max() / max(env_m.max(), 1e-9)), lw=1.0,
                color="tab:blue", alpha=0.8, label="맵 121개 평균 (스케일 맞춤)")
        ax.plot(ref, np.full(len(ref), top * 1.10), "o", ms=4, color="0.35",
                label=f"맵 평균 확인 위치 {len(ref)}개")
        ax.plot(C_cl, np.full(len(C_cl), top * 1.02), "^", ms=6, color="tab:orange",
                label=f"고전 {len(C_cl)}개")
        ax.plot(C_ml, np.full(len(C_ml), top * 0.94), "v", ms=6, color="tab:red",
                label=f"ML {len(C_ml)}개")
        ax.set_ylim(-0.05 * top, top * 1.22); ax.set_xlim(x.min(), x.max())
        ax.set_ylabel("intensity")
        hm = len(match_1to1(ref, C_ml, TOL)); hc = len(match_1to1(ref, C_cl, TOL))
        ax.set_title(f"{fn.replace('_20x20map','').replace('.csv','')}  (맵 {i}번 스펙트럼)   "
                     f"맵평균 확인 {len(ref)}개  |  ML {len(C_ml)}개 → 확인됨 {hm}, 미확인 {len(C_ml)-hm}"
                     f"  |  고전 {len(C_cl)}개 → 확인됨 {hc}, 미확인 {len(C_cl)-hc}", fontsize=10)
        rows.append((fn.split("_")[0], len(ref), len(C_ml), hm, len(C_ml) - hm,
                     len(C_cl), hc, len(C_cl) - hc))
    np.atleast_1d(axes)[-1].set_xlabel("Raman shift (cm$^{-1}$)")
    fig.tight_layout()
    out = "eval_harness/_detection_real.png"
    fig.savefig(out, dpi=120); print("saved", out)
    print(f"\n{'물질':>10} {'맵평균':>7} | {'ML':>5} {'확인':>5} {'미확인':>7} | "
          f"{'고전':>5} {'확인':>5} {'미확인':>7}")
    for r in rows:
        print(f"{r[0]:>10} {r[1]:>7} | {r[2]:>5} {r[3]:>5} {r[4]:>7} | {r[5]:>5} {r[6]:>5} {r[7]:>7}")


def main(ckpt="raman_peaknet.pth", n=3, seed=11):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ML.load_model(ckpt, device=dev)
    rng = np.random.default_rng(seed)

    fig, axes = plt.subplots(n, 1, figsize=(15, 3.6 * n))
    axes = np.atleast_1d(axes)
    rows = []
    for k, ax in enumerate(axes):
        s = generate_sample(rng=rng, photon_scale=10 ** rng.uniform(2.7, 6.0),
                            read_noise=rng.uniform(1.0, 5.0), amp_hi=rng.uniform(0.0, 2.0))
        C_ml, noise = detect(model, dev, s.x, s.y_noisy, thr=THR, thr_broad=THR)
        C_cl = classical_peaks(s.x, s.y_noisy)
        cen, hei, _ = gt_units(s)
        vis = (hei / max(noise, 1e-12)) >= 3.0        # 관측 가능한(SNR>=3) 단위만 정답으로
        gt = cen[vis]

        ax.plot(s.x, s.y_noisy, lw=0.5, color="0.55", label="랜덤 합성 학습데이터 (noisy)")
        ax.plot(s.x, s.y_clean_broad, lw=1.0, color="tab:blue", alpha=0.8, label="노이즈 없는 참값")
        top = max(s.y_noisy.max(), 1e-9)
        for c in gt:
            ax.axvline(c, color="0.8", lw=0.8, zorder=0)
        ax.plot(gt, np.full(len(gt), top * 1.10), "o", ms=4, color="0.35",
                label=f"정답 GT  {len(gt)}개")
        ax.plot(C_cl, np.full(len(C_cl), top * 1.02), "^", ms=6, color="tab:orange",
                label=f"고전 검출  {len(C_cl)}개")
        ax.plot(C_ml, np.full(len(C_ml), top * 0.94), "v", ms=6, color="tab:red",
                label=f"ML 검출  {len(C_ml)}개")
        ax.set_ylim(-0.05 * top, top * 1.22)
        ax.set_xlim(s.x.min(), s.x.max())
        if k == 0:
            handles, labels = ax.get_legend_handles_labels()
        ax.set_ylabel("intensity")
        hit_ml = len(match_1to1(gt, C_ml, TOL)); hit_cl = len(match_1to1(gt, C_cl, TOL))
        ax.set_title(f"샘플 {k+1}   정답 {len(gt)}개  |  "
                     f"ML {len(C_ml)}개 검출 → 맞힘 {hit_ml}  가짜 {len(C_ml)-hit_ml}  |  "
                     f"고전 {len(C_cl)}개 검출 → 맞힘 {hit_cl}  가짜 {len(C_cl)-hit_cl}",
                     fontsize=10)
        rows.append((len(gt), len(C_ml), hit_ml, len(C_ml) - hit_ml,
                     len(C_cl), hit_cl, len(C_cl) - hit_cl))
    axes[-1].set_xlabel("Raman shift (cm$^{-1}$)")
    # 범례는 그림 하단에 한 번만 (그래프를 가리지 않게)
    fig.legend([h for h, l in zip(handles, labels)],
               ["랜덤 합성 학습데이터 (noisy)", "노이즈 없는 참값",
                "● 정답 GT", "▲ 고전 검출", "▼ ML 검출"],
               loc="lower center", ncol=5, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    out = "eval_harness/_detection_overview.png"
    fig.savefig(out, dpi=120)
    print("saved", out)

    print(f"\n{'샘플':>4} {'정답':>5} | {'ML검출':>7} {'맞힘':>5} {'가짜':>5} | "
          f"{'고전검출':>9} {'맞힘':>5} {'가짜':>5}")
    for i, r in enumerate(rows):
        print(f"{i+1:>4} {r[0]:>5} | {r[1]:>7} {r[2]:>5} {r[3]:>5} | {r[4]:>9} {r[5]:>5} {r[6]:>5}")
    t = np.array(rows).sum(0)
    print(f"{'합계':>4} {t[0]:>5} | {t[1]:>7} {t[2]:>5} {t[3]:>5} | {t[4]:>9} {t[5]:>5} {t[6]:>5}")
    print(f"\nrecall  ML {100*t[2]/max(t[0],1):.1f}%   고전 {100*t[5]/max(t[0],1):.1f}%")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--real"]
    ck = args[0] if args else "raman_peaknet.pth"
    if "--real" in sys.argv:
        main_real(ck, int(args[1]) if len(args) > 1 else 5)
    else:
        main(ck, int(args[1]) if len(args) > 1 else 3,
             int(args[2]) if len(args) > 2 else 11)
