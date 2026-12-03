"""한 개 합성 샘플에 대해 입력 / 고전방법 / 정답을 겹쳐 그려 정성 비교."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from synth import generate_sample
import methods as M

s = generate_sample(rng=np.random.default_rng(3))
y_sg_arpls = M.m_savgol_arpls(s.x, s.y_noisy)
y_full = M.m_classical_full(s.x, s.y_noisy)
y_fit = M.m_fit_resynth(s.x, s.y_noisy)

fig, ax = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

ax[0].plot(s.x, s.y_noisy, lw=0.6, color="0.6", label="input (noisy+baseline+notch)")
ax[0].plot(s.x, s.y_clean_broad, lw=1.4, color="tab:blue", label="GT clean (broad)")
ax[0].plot(s.x, y_sg_arpls, lw=1.0, color="crimson", label="classical: SG + arPLS")
ax[0].set_title("Denoise + Baseline  (target = broad)")
ax[0].legend(loc="upper right", fontsize=9)

ax[1].plot(s.x, s.y_clean_sharp, lw=2.0, color="tab:blue", alpha=0.6, label="GT sharp (resolution target)")
ax[1].plot(s.x, y_full, lw=0.8, color="0.55", label="Richardson-Lucy (noise->bumps, jagged)")
ax[1].plot(s.x, y_fit, lw=1.2, color="crimson", label="fit_resynth (analysis-synthesis)")
ax[1].fill_between(s.x, 0, s.y_noisy.max() * s.notch_edge_mask, color="orange", alpha=0.15, label="notch edge zone")
ax[1].set_title("Resolution  (target = sharp):  RL vs analysis-synthesis")
ax[1].set_xlabel("Raman shift (cm-1)")
ax[1].legend(loc="upper right", fontsize=9)

fig.tight_layout()
fig.savefig("eval_harness/_demo_compare.png", dpi=130)
print("saved eval_harness/_demo_compare.png")
