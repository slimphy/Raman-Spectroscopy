"""
비대칭 peak 시험 (사용자 지적): 하나의 비대칭 peak을 둘로 쪼개는가?

핵심 긴장:
 - 가까운 peak을 '분리'하려면 검출을 민감하게(예: 2차 미분) 해야 하는데,
 - 그러면 하나의 '비대칭' peak을 2개로 오인해 쪼갠다.
 => 근본 해법은 검출 민감도가 아니라 '비대칭 lineshape 모델'.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import exponnorm
import methods as M


def _one_gauss(x, a, c, s):
    return a * np.exp(-0.5 * ((x - c) / s) ** 2)


def single_gauss_residual(x, y, c0, noise):
    """한 창에 '단일' 대칭 Gaussian을 최적 fit하고 잔차 유의성을 잰다.
    잔차가 노이즈보다 크게 남으면 = 비대칭 -> 성분추가형 검출이 '가짜 2번째 peak'을 만든다."""
    m = (x > c0 - 30) & (x < c0 + 30)
    xw, yw = x[m], y[m]
    p0 = [yw.max(), c0, 8.0]
    try:
        p, _ = curve_fit(_one_gauss, xw, yw, p0=p0,
                         bounds=([0, c0 - 15, 2], [np.inf, c0 + 15, 40]), maxfev=5000)
    except Exception:
        p = p0
    resid = yw - _one_gauss(xw, *p)
    return float(np.max(np.abs(resid)) / max(noise, 1e-12)), float(np.max(np.abs(resid)) / max(p[0], 1e-12))


def fano(x, x0, gamma, q):
    eps = (x - x0) / gamma
    f = (q + eps) ** 2 / (1 + eps ** 2)
    return f / f.max()


x = np.linspace(100, 700, 3000)
# 3개의 '단일' 비대칭/대칭 peak
p_sym = 0.9 * np.exp(-0.5 * ((x - 250) / (18 / 2.3548)) ** 2)          # 대칭 (대조군)
p_fano = 0.8 * fano(x, 430, 12, -4.0)                                   # Fano 비대칭 (SiC/도핑 반도체)
K = 2.0
p_emg = 0.7 * exponnorm.pdf(x, K, loc=560, scale=8); p_emg /= p_emg.max() * (1/0.7)  # skew 비대칭
y_true = p_sym + p_fano + p_emg
y = y_true + 0.03 + np.random.default_rng(0).normal(0, 0.008, len(x))

y_clean = np.clip(M.m_savgol_arpls(x, y), 0, None)

# 현재 fit_resynth (대칭 Gaussian, 보수적 1-pass 검출)
y_fit = M.m_fit_resynth(x, y)
noise = M._est_noise(y)

print("=== 단일 대칭 Gaussian으로 각 peak을 fit한 잔차 ===")
print("   잔차/노이즈가 크면 = 비대칭 misfit -> 성분추가형(민감) 검출이 가짜 2번째 peak을 만든다\n")
results = {}
for name, c0 in [("symmetric@250", 250), ("Fano@430", 430), ("EMG@560", 560)]:
    sig_ratio, rel = single_gauss_residual(x, y_clean, c0, noise)
    results[c0] = (sig_ratio, rel)
    flag = "  <-- 잔차 >>노이즈: 쪼갤 위험!" if sig_ratio > 5 else "  (잔차~노이즈: 안전)"
    print(f"  {name:16s}: 잔차/노이즈={sig_ratio:5.1f},  잔차/peak높이={rel*100:4.1f}%{flag}")

fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
for a, (lo, hi, c0, ttl) in zip(ax, [(390, 470, 430, "Fano peak @430 (single, asymmetric)"),
                                     (520, 610, 560, "EMG peak @560 (single, skewed)")]):
    m = (x > c0 - 30) & (x < c0 + 30)
    p, _ = curve_fit(_one_gauss, x[m], y_clean[m], p0=[y_clean[m].max(), c0, 8.0],
                     bounds=([0, c0 - 15, 2], [np.inf, c0 + 15, 40]), maxfev=5000)
    a.plot(x, y_clean, lw=1.8, color="tab:blue", alpha=0.6, label="real: ONE asymmetric peak")
    a.plot(x[m], _one_gauss(x[m], *p), lw=1.3, color="tab:orange", ls="--",
           label="best single symmetric Gaussian")
    a.plot(x[m], (y_clean[m] - _one_gauss(x[m], *p)) + a.get_ylim()[0], lw=1.0,
           color="purple", label="residual (=> false 2nd peak)")
    a.plot(x, y_fit, lw=1.1, color="crimson", alpha=0.7, label="fit_resynth")
    a.set_xlim(lo, hi); a.set_title(ttl); a.legend(fontsize=8); a.set_xlabel("Raman shift (cm-1)")
fig.suptitle("One asymmetric peak: symmetric model MISFITS; the leftover residual is what a "
             "sensitive detector turns into a FALSE 2nd peak")
fig.tight_layout()
fig.savefig("eval_harness/_asymmetry_test.png", dpi=130)
print("\nsaved eval_harness/_asymmetry_test.png")
