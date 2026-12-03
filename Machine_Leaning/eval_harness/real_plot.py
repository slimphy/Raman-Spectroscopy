"""실측 스펙트럼에 대한 방법 거동 시각화 (전체 + 강한 peak 확대 + 저신호 영역 확대)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import methods as M
from real_proxy import load_spectrum

path = sys.argv[1] if len(sys.argv) > 1 else "Ga2O3__with_anti_Stokes_100ms_5.csv"
x, y = load_spectrum(path)
y_clean = np.clip(M.m_savgol_arpls(x, y), 0, None)
y_fit = M.m_fit_resynth(x, y)
amp, cen, sig = M.fit_peaks(x, y_clean, noise=M._est_noise(y_clean))
model_broad = M._multi_gauss(np.concatenate([amp, cen, sig]), x)  # 대칭 fit (broad)

# 가장 강한 peak 위치
imax = int(np.argmax(y_clean))
cmax = x[imax]

fig, ax = plt.subplots(2, 2, figsize=(15, 9))

# 전체
a = ax[0, 0]
a.plot(x, y, lw=0.5, color="0.7", label="raw")
a.plot(x, y_clean, lw=0.9, color="tab:blue", label="SG+arPLS (denoised)")
a.plot(x, y_fit, lw=0.9, color="crimson", label="fit_resynth")
a.set_title("full spectrum"); a.legend(fontsize=8); a.set_xlabel("Raman shift")

# 강한 peak 확대 — 비대칭/lineshape 확인
a = ax[0, 1]
a.plot(x, y_clean, lw=1.6, color="tab:blue", label="denoised (real lineshape)")
a.plot(x, model_broad, lw=1.2, color="tab:orange", ls="--", label="symmetric Gaussian fit")
a.plot(x, y_fit, lw=1.2, color="crimson", label="fit_resynth (narrowed)")
a.set_xlim(cmax - 80, cmax + 80); a.set_title(f"strongest peak @ {cmax:.0f} (asymmetry?)")
a.legend(fontsize=8); a.set_xlabel("Raman shift")

# 잔차 (비대칭 misfit)
a = ax[1, 0]
a.plot(x, y_clean - model_broad, lw=0.8, color="purple")
a.axhline(0, color="k", lw=0.5)
a.set_xlim(cmax - 80, cmax + 80)
a.set_title("residual = denoised - symmetric fit  (derivative-shape => asymmetry)")
a.set_xlabel("Raman shift")

# 저신호 영역 — 가짜 peak 확인 (anti-Stokes 먼 쪽)
a = ax[1, 1]
lo, hi = x.min(), x.min() + 500
a.plot(x, y, lw=0.5, color="0.7", label="raw")
a.plot(x, y_clean, lw=1.0, color="tab:blue", label="denoised")
a.plot(x, y_fit, lw=1.0, color="crimson", label="fit_resynth")
a.set_xlim(lo, hi)
m = (x >= lo) & (x <= hi)
a.set_ylim(-0.02 * y_clean.max(), max(y_clean[m].max(), y_fit[m].max()) * 1.5 + 1e-9)
a.set_title("low-signal region (spurious peaks?)"); a.legend(fontsize=8); a.set_xlabel("Raman shift")

fig.tight_layout()
fig.savefig("eval_harness/_real_behavior.png", dpi=120)
print("saved eval_harness/_real_behavior.png")
print(f"strongest peak @ {cmax:.1f}, fitted {len(amp)} gaussians")
