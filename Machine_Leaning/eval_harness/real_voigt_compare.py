"""실측에서 fit_resynth(Gaussian) vs fit_resynth(Voigt): 과증폭이 잡혔는가?"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import methods as M
from real_proxy import load_spectrum

x, y = load_spectrum("Ga2O3__with_anti_Stokes_100ms_5.csv")
y_clean = np.clip(M.m_savgol_arpls(x, y, window=9), 0, None)
y_g = M.m_fit_resynth(x, y)            # Gaussian
y_v = M.m_fit_resynth_voigt(x, y, psf_fwhm=15.0)   # Voigt, PSF=15

# 강한 peak들에서 증폭 배율 (출력높이 / denoised높이)
idx, _ = find_peaks(y_clean, prominence=0.05 * y_clean.max())
print("강한 peak별 증폭배율 (출력 peak높이 / 측정 peak높이)")
print(f"{'peak(cm-1)':>10} {'measured':>10} {'Gaussian x':>12} {'Voigt x':>10}")
for j in sorted(idx, key=lambda k: -y_clean[k])[:6]:
    c = x[j]; hm = y_clean[j]
    hg = y_g[max(0, j-3):j+4].max(); hv = y_v[max(0, j-3):j+4].max()
    print(f"{c:10.1f} {hm:10.4f} {hg/hm:11.2f}x {hv/hm:9.2f}x")

fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
for a, (lo, hi) in zip(ax, [(400, 495), (740, 800)]):
    a.plot(x, y_clean, lw=1.8, color="tab:blue", alpha=0.6, label="denoised (measured Voigt)")
    a.plot(x, y_g, lw=1.3, color="tab:orange", label="fit_resynth Gaussian (over-amplifies)")
    a.plot(x, y_v, lw=1.3, color="crimson", label="fit_resynth Voigt (PSF=15, bounded)")
    a.set_xlim(lo, hi)
    m = (x >= lo) & (x <= hi)
    a.set_ylim(0, max(y_g[m].max(), y_clean[m].max()) * 1.1)
    a.legend(fontsize=8); a.set_xlabel("Raman shift (cm-1)")
fig.suptitle("Real Ga2O3: Gaussian model over-amplifies (fake sharpness); "
             "Voigt removes only the 15cm-1 instrument Gaussian, keeps Lorentzian")
fig.tight_layout()
fig.savefig("eval_harness/_real_voigt_compare.png", dpi=125)
print("\nsaved eval_harness/_real_voigt_compare.png")
