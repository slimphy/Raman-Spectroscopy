"""최종 파이프라인(Voigt + model-order + 측정PSF + 증폭상한)을 실측에 적용한 결과."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import voigt_profile
import methods as M
from measure_psf import load

x, y = load("spectrum/Ga2O3-100ms-1.csv")
yc = np.clip(M.m_savgol_arpls(x, y, window=9), 0, None)
noise = M._est_noise(y)
A, C, G = M.fit_peaks_voigt(x, yc, psf_fwhm=10.0, noise=noise)
y_full = M.m_fit_resynth_voigt(x, y, remove_frac=1.0)      # 완전 제거
y_soft = M.m_fit_resynth_voigt(x, y, remove_frac=0.6)      # 보수적

fig, ax = plt.subplots(2, 1, figsize=(14, 8))
for a, (lo, hi) in zip(ax, [(x.min(), x.max()), (300, 700)]):
    a.plot(x, yc, lw=1.4, color="tab:blue", alpha=0.6, label="denoised (measured)")
    a.plot(x, y_soft, lw=1.0, color="tab:green", label="fit_resynth Voigt (remove_frac=0.6, safe)")
    a.plot(x, y_full, lw=1.2, color="crimson", label="fit_resynth Voigt (full, ≤4x cap)")
    # fitted 성분 중심 표시
    for cc in C:
        if lo < cc < hi:
            a.axvline(cc, color="0.7", ls=":", lw=0.6)
    a.set_xlim(lo, hi)
    m = (x >= lo) & (x <= hi)
    a.set_ylim(0, max(y_full[m].max(), yc[m].max()) * 1.1)
    a.legend(fontsize=8, loc="upper right"); a.set_xlabel("Raman shift (cm-1)")
ax[0].set_title(f"Real Ga2O3 (100ms) — final pipeline: {len(C)} Voigt components, "
                f"instrument G10⊗L6 removed, amplification capped 4x")
fig.tight_layout()
fig.savefig("eval_harness/_real_final.png", dpi=125)
print(f"saved eval_harness/_real_final.png  ({len(C)} components)")
