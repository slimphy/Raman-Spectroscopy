"""
이웃 peak 간 '간섭(cross-talk)' 정량화.

목표: 선폭을 줄여 이웃 peak이 서로의 중심에 얹히는 양을 최소화.
지표: peak i의 중심에서, 다른 peak들이 기여하는 세기 / peak i 자신의 높이 (%).
      measured(장비 포함) vs intrinsic(장비 제거) 를 비교해 개선율을 본다.
"""
from __future__ import annotations
import numpy as np
from scipy.special import voigt_profile
import methods as M

_FWHM = 2.3548200450309493


def _voigt(x, c, sigma, gamma, area=1.0):
    return area * voigt_profile(x - c, max(sigma, 1e-9), max(gamma, 1e-9))


def crosstalk(centers, areas, gammas, inst_g=None, inst_l=None, mode="measured",
              max_amp=4.0, remove_frac=1.0):
    """
    centers, areas, gammas: fit 결과 (gamma = 측정 Lorentzian 반치폭)
    mode='measured' -> 장비 포함 Voigt(sigma=inst_g)
    mode='intrinsic'-> 장비 제거 후(렌더러와 동일 규칙: FWHM 축소 + 4x 상한), 순수 Lorentzian
    반환: 각 peak의 (자기높이, 이웃기여, 비율%)
    """
    inst_g = M.INSTRUMENT_GAUSS_FWHM if inst_g is None else inst_g
    inst_l = M.INSTRUMENT_LOR_FWHM if inst_l is None else inst_l
    sig_i = inst_g / _FWHM
    n = len(centers)
    params = []
    for a, c, g in zip(areas, centers, gammas):
        if mode == "measured":
            params.append((c, sig_i, g, a))
        else:
            fw_meas = M._voigt_fwhm(inst_g, 2 * g)
            fw_full = max(2 * g - inst_l, 0.5)
            fw_out = fw_meas - remove_frac * (fw_meas - fw_full)
            fw_out = max(fw_out, fw_meas / max_amp, 0.5)
            params.append((c, 1e-9, fw_out / 2.0, a))
    out = []
    for i in range(n):
        ci = centers[i]
        own = _voigt(np.array([ci]), params[i][0], params[i][1], params[i][2], params[i][3])[0]
        nb = 0.0
        for j in range(n):
            if j == i:
                continue
            nb += _voigt(np.array([ci]), params[j][0], params[j][1], params[j][2], params[j][3])[0]
        out.append((own, nb, 100.0 * nb / max(own, 1e-12)))
    return out


def report(x, A, C, G, label="", max_show=8):
    if len(C) < 2:
        print(f"  {label}: peak {len(C)}개 — 이웃 없음")
        return None, None
    me = crosstalk(C, A, G, mode="measured")
    it = crosstalk(C, A, G, mode="intrinsic")
    # 가까운 이웃이 있는 peak만 (±60 cm-1 이내)
    idx = [i for i in range(len(C)) if any(abs(C[j] - C[i]) < 60 for j in range(len(C)) if j != i)]
    if not idx:
        print(f"  {label}: 60cm-1 내 이웃쌍 없음")
        return None, None
    m_ratio = np.array([me[i][2] for i in idx])
    i_ratio = np.array([it[i][2] for i in idx])
    print(f"\n  {label}  (이웃 있는 peak {len(idx)}개)")
    print(f"    {'center':>9} {'measured간섭':>12} {'intrinsic간섭':>13} {'개선':>8}")
    order = np.argsort(-m_ratio)[:max_show]
    for k in order:
        i = idx[k]
        r = m_ratio[k] / max(i_ratio[k], 1e-9)
        print(f"    {C[i]:9.1f} {m_ratio[k]:11.2f}% {i_ratio[k]:12.2f}% {r:7.1f}x")
    print(f"    -- 평균: {m_ratio.mean():.2f}% -> {i_ratio.mean():.2f}%  "
          f"(중앙값 개선 {np.median(m_ratio/np.maximum(i_ratio,1e-9)):.1f}배)")
    return m_ratio, i_ratio
