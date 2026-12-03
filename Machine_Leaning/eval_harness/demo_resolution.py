"""controlled 3중선/2중선으로 '가까운 peak 병합' 문제를 눈으로 확인."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import methods as M


def g(x, c, fwhm, h):
    s = fwhm / 2.3548
    return h * np.exp(-0.5 * ((x - c) / s) ** 2)


rng = np.random.default_rng(1)
x = np.linspace(100, 700, 3000)
broadening = 12.0

# (A) 3중선 @ ~300,  (B) 2중선 @ ~500
sites = [(295, 8, 0.8), (313, 8, 0.5), (331, 8, 0.9),
         (495, 10, 0.7), (520, 10, 0.6)]
y_sharp = np.zeros_like(x)
y_broad = np.zeros_like(x)
for c, fw, h in sites:
    y_sharp += g(x, c, fw, h)
    fwm = fw + broadening
    y_broad += g(x, c, fwm, h * fw / fwm)   # 면적 보존 broadening

# 측정 모사: baseline + 노이즈
baseline = 0.05 + 0.02 * np.sin(x / 200)
noise = rng.normal(0, 0.01, len(x))
y_noisy = y_broad + baseline + noise

y_sga = M.m_savgol_arpls(x, y_noisy)
y_fit = M.m_fit_resynth(x, y_noisy)

fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
for a, (lo, hi, ttl) in zip(ax, [(250, 380, "triplet @ ~300"), (450, 570, "doublet @ ~500")]):
    a.plot(x, y_noisy, lw=0.8, color="0.7", label="measured (broad+noise)")
    a.plot(x, y_sharp, lw=2.2, color="tab:blue", alpha=0.55, label="TRUE (sharp, separated)")
    a.plot(x, y_sga, lw=1.0, color="tab:green", label="SG+arPLS (denoised, still broad)")
    a.plot(x, y_fit, lw=1.4, color="crimson", label="fit_resynth")
    a.set_xlim(lo, hi); a.set_title(ttl); a.set_xlabel("Raman shift (cm-1)")
ax[0].legend(loc="upper right", fontsize=8)
fig.suptitle("Close-peak MERGING: fit_resynth collapses 3->1 and 2->1 (resolution actually worse)")
fig.tight_layout()
fig.savefig("eval_harness/_demo_resolution.png", dpi=130)
print("saved eval_harness/_demo_resolution.png")
