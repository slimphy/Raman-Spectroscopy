"""
겹친 peak(doublet) 분리 능력 — 분리거리 × 세기비 를 통제한 전용 시험.

recall 곡선은 '찾았나'만 본다. 여기서는 **둘을 둘로 셌나**를 본다:
  resolved : 두 성분 각각에 검출이 하나씩 (정확히 분리)
  merged   : 검출이 하나뿐 (합쳐 봄)
  oversplit: 검출이 셋 이상 (과분할)
  missed   : 검출 0개

세기(SNR)를 충분히 높게 고정해 '검출 가능성'이 아니라 '분리 능력'만 남긴다.
사용: python eval_harness/doublet_test.py [ckpt] [thr]
"""
from __future__ import annotations
import sys
import numpy as np
import torch
from scipy.signal import savgol_filter

import methods as M
import ml_predictor as ML
from synth import _voigt_area1, voigt_fwhm
from stage1_count import detect

SEQ, XMIN, XMAX = 4096, -1850.0, 1850.0
_FW = 2.3548200450309493
SEPS = [4, 6, 8, 10, 12, 16, 20, 24, 32]
RATIOS = [1.0, 0.5, 0.2]
CENTER = 700.0                 # notch·축끝에서 충분히 먼 자리


def make_doublet(rng, sep, ratio, fwhm_l=5.0, photon_scale=3e4, read_noise=3.0,
                 inst_g=8.0, inst_l=0.5):
    """중심 CENTER 에 간격 sep, 세기비 ratio 의 doublet 하나만 있는 스펙트럼."""
    x = np.linspace(XMIN, XMAX, SEQ)
    sig_g = inst_g / _FW
    g_meas = fwhm_l / 2.0 + inst_l / 2.0
    c1, c2 = CENTER - sep / 2.0, CENTER + sep / 2.0
    a1 = 1.0
    a2 = ratio
    y = (a1 * _voigt_area1(x, c1, sig_g, g_meas) + a2 * _voigt_area1(x, c2, sig_g, g_meas))
    y = y / y.max()                              # 최대=1 로 정규화
    base = 0.02 + 0.01 * np.exp(-0.5 * ((x - 200) / 900) ** 2)
    clean = y + base
    ph = rng.poisson(np.clip(clean * photon_scale, 0, None))
    noisy = (ph + rng.normal(0, read_noise, SEQ)) / photon_scale
    return x, noisy, np.array([c1, c2])


def classify(C, gt, tol):
    """검출 결과를 resolved / merged / oversplit / missed 로."""
    if len(C) == 0:
        return "missed"
    near = [c for c in C if np.min(np.abs(gt - c)) <= tol]
    if len(near) == 0:
        return "missed"
    n1 = sum(1 for c in near if abs(c - gt[0]) < abs(c - gt[1]))
    n2 = len(near) - n1
    if len(near) >= 3:
        return "oversplit"
    if n1 == 1 and n2 == 1:
        return "resolved"
    return "merged" if len(near) == 1 else "oversplit"


def classical(x, y):
    nz = M._est_noise(y)
    z = savgol_filter(y, 9, 3)
    yc = np.clip(z - M.arpls_baseline(z, lam=1e5), 0, None)
    return np.sort(M.fit_peaks_voigt(x, yc, psf_fwhm=M.INSTRUMENT_GAUSS_FWHM, noise=nz)[1])


def run(model, device, n=20, thr=ML.DEFAULT_THR, seed=5, tol_frac=0.6, do_classical=True):
    rng = np.random.default_rng(seed)
    tb = thr if model.broad_head else None
    out = {}
    for ratio in RATIOS:
        for sep in SEPS:
            tol = max(tol_frac * sep, 2.0)       # 짝을 서로 혼동하지 않을 만큼만
            cnt = {k: 0 for k in ["resolved", "merged", "oversplit", "missed"]}
            cnt_cl = dict(cnt)
            errs = []
            for _ in range(n):
                x, y, gt = make_doublet(rng, sep, ratio)
                C, _ = detect(model, device, x, y, thr=thr, thr_broad=tb)
                k = classify(C, gt, tol)
                cnt[k] += 1
                if k == "resolved":
                    for g in gt:
                        errs.append(abs(C[int(np.argmin(np.abs(C - g)))] - g))
                if do_classical:
                    cnt_cl[classify(classical(x, y), gt, tol)] += 1
            out[(ratio, sep)] = (cnt, cnt_cl, float(np.median(errs)) if errs else float("nan"))
    return out


def snr_sweep(model, device, n=15, thr=ML.DEFAULT_THR, seed=7,
              seps=(4, 6, 8, 10, 12, 16), scales=(1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5)):
    """SNR을 낮춰가며 고전과 ML의 doublet 분리율이 어디서 무너지는지.

    고전이 PSF 아래를 푸는 것이 '충분한 SNR에서만'인지 확인하는 것이 목적.
    (주의: 합성 lineshape이 고전 피터의 가정과 정확히 같아 고전에 유리한 편향이 있다.)
    """
    rng = np.random.default_rng(seed)
    tb = thr if model.broad_head else None
    rows = {}
    for ps in scales:
        for sep in seps:
            tol = max(0.6 * sep, 2.0)
            rml = rcl = 0
            snrs = []
            for _ in range(n):
                x, y, gt = make_doublet(rng, sep, 1.0, photon_scale=ps)
                nz = M._est_noise_robust(y)
                env = np.clip(y - M.arpls_baseline(y, lam=1e5), 0, None)
                snrs.append(env.max() / max(nz, 1e-12))
                C, _ = detect(model, device, x, y, thr=thr, thr_broad=tb)
                rml += (classify(C, gt, tol) == "resolved")
                rcl += (classify(classical(x, y), gt, tol) == "resolved")
            rows[(ps, sep)] = (rml / n, rcl / n, float(np.median(snrs)))
    return rows


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "raman_peaknet.pth"
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else ML.DEFAULT_THR
    model = ML.load_model(ckpt, device=dev)
    if "--snr" in sys.argv:
        R = snr_sweep(model, dev, thr=thr)
        seps = sorted({k[1] for k in R})
        print(f"=== SNR 별 doublet 분리율 (세기비 1.0) — 고전 / ML ===")
        print(f"{'peak SNR':>9} | " + "  ".join(f"{'간격'+str(s):>11}" for s in seps))
        for ps in sorted({k[0] for k in R}):
            snr = R[(ps, seps[0])][2]
            cells = []
            for s in seps:
                ml, cl, _ = R[(ps, s)]
                cells.append(f"{100*cl:4.0f}%/{100*ml:4.0f}%")
            print(f"{snr:9.0f} | " + "  ".join(f"{c:>11}" for c in cells))
        print("\n  각 칸은 '고전 % / ML %'")
        sys.exit(0)
    print(f"=== doublet 분리 시험 ({ckpt}, thr={thr}, 장비 PSF {M.INSTRUMENT_GAUSS_FWHM} cm-1) ===")
    print(f"    고유선폭 5 cm-1 -> 측정 FWHM {voigt_fwhm(8.0, 5.5):.1f} cm-1, SNR 충분(>200)\n")
    res = run(model, dev, thr=thr)
    for ratio in RATIOS:
        print(f"[세기비 {ratio:.1f}]  {'간격':>5} | {'ML: 분리':>8} {'합침':>6} {'과분할':>6} {'미검출':>6} "
              f"| {'고전: 분리':>10} {'합침':>6} | {'ML 위치오차':>10}")
        for sep in SEPS:
            c, cc, e = res[(ratio, sep)]
            n = sum(c.values())
            print(f"{'':13s}{sep:5d} | {100*c['resolved']/n:7.0f}% {100*c['merged']/n:5.0f}% "
                  f"{100*c['oversplit']/n:5.0f}% {100*c['missed']/n:5.0f}% "
                  f"| {100*cc['resolved']/n:9.0f}% {100*cc['merged']/n:5.0f}% | {e:9.2f}")
        print()
