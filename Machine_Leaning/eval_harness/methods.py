"""
모든 향상 방법을 동일 인터페이스로 감싼다:  enhance(x, y) -> y_out

고전 방법(학습 불필요, 물리 제약 내장)과 ML 방법을 같은 하네스에서 채점하기 위함.
'ML이 고전을 의미 있게 이기는가?'를 숫자로 답하는 것이 목적.
"""
from __future__ import annotations
import numpy as np
from scipy.signal import savgol_filter, find_peaks, peak_widths
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags, csc_matrix
from scipy.sparse.linalg import spsolve
from scipy.optimize import least_squares
from scipy.special import voigt_profile

_FWHM = 2.3548200450309493


# ======================================================================
# 고전 baseline 추정: arPLS (Baek et al. 2015) — 라만 표준
#   peak을 밀어올리지 않고 완만한 배경만 추정 -> 문제5(edge)·문제4(비율)에 안전
# ======================================================================
def arpls_baseline(y, lam=1e5, ratio=0.05, niter=50):
    L = len(y)
    D = diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2))
    D = D.dot(D.transpose())          # 2차 차분 (매끄러움 제약)
    w = np.ones(L)
    H = lam * D
    for _ in range(niter):
        W = diags(w, 0, shape=(L, L))
        Z = csc_matrix(W + H)
        z = spsolve(Z, w * y)
        d = y - z
        dn = d[d < 0]
        if dn.size == 0:
            break
        m, s = np.mean(dn), np.std(dn)
        arg = np.clip(2.0 * (d - (2 * s - m)) / (s + 1e-12), -50, 50)
        w_new = 1.0 / (1.0 + np.exp(arg))
        if np.linalg.norm(w_new - w) / (np.linalg.norm(w) + 1e-12) < ratio:
            w = w_new
            break
        w = w_new
    return z


def _est_noise(y):
    """MAD 기반 robust 노이즈 표준편차 (1차 차분). 주의: 상관(smooth)노이즈는 과소평가."""
    d = np.diff(y)
    mad = np.median(np.abs(d - np.median(d)))
    return 1.4826 * mad / np.sqrt(2)


def _est_noise_robust(y, base_sigma=30.0):
    """상관에 강건한 노이즈 추정: 완만한 baseline 제거 후 '값'의 MAD.
    차분이 아니라 진폭을 재므로 필터(smooth)된 노이즈도 정확(오차<10%)."""
    r = y - gaussian_filter1d(y, base_sigma)
    return float(1.4826 * np.median(np.abs(r - np.median(r))))


# ======================================================================
# Richardson–Lucy 1D deconvolution (비음수 + 면적보존 -> 문제3·4에 구조적으로 안전)
# ======================================================================
def _gauss_kernel(fwhm_pts, truncate=4.0):
    sigma = fwhm_pts / 2.3548
    r = int(max(1, round(truncate * sigma)))
    t = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def richardson_lucy_1d(y, fwhm_pts, niter=30, eps=1e-9):
    y0 = np.clip(y, 0, None)
    psf = _gauss_kernel(fwhm_pts)
    psf_flip = psf[::-1]
    est = np.full_like(y0, y0.mean() + eps)
    for _ in range(niter):
        conv = np.convolve(est, psf, mode="same")
        relative = y0 / (conv + eps)
        est *= np.convolve(relative, psf_flip, mode="same")
    return est


# ======================================================================
# 통일 인터페이스 방법들
# ======================================================================
def m_identity(x, y):
    return y.copy()


def m_savgol(x, y, window=15, poly=3):
    w = window if window % 2 == 1 else window + 1
    return savgol_filter(y, w, poly)


def m_arpls(x, y, lam=1e5):
    """baseline만 제거 (노이즈는 그대로) -> baseline/edge 평가용."""
    return y - arpls_baseline(y, lam=lam)


def m_savgol_arpls(x, y, window=15, poly=3, lam=1e5):
    """실전 조합: SG 평활 + arPLS baseline 제거 (denoise + baseline)."""
    z = savgol_filter(y, window if window % 2 else window + 1, poly)
    return z - arpls_baseline(z, lam=lam)


def m_classical_full(x, y, window=15, poly=3, lam=1e5, decon_fwhm_cm=12.0, rl_iter=25):
    """고전 풀스택: SG + arPLS + Richardson-Lucy deconvolution (resolution까지)."""
    z = m_savgol_arpls(x, y, window, poly, lam)
    z = np.clip(z, 0, None)
    dx = np.median(np.abs(np.diff(x)))
    fwhm_pts = decon_fwhm_cm / dx
    return richardson_lucy_1d(z, fwhm_pts, niter=rl_iter)


# ======================================================================
# 분석-합성(Analysis-Synthesis): peak을 fitting한 뒤 빈 종이에 다시 그린다.
#   출력은 파라미터에서 렌더링되므로 노이즈/edge가 원천적으로 못 샌다.
#   난이도는 전부 'peak을 얼마나 정확히 fitting하느냐'로 응축된다.
# ======================================================================
def _multi_gauss(params, x):
    n = len(params) // 3
    amp = params[0:n][:, None]
    cen = params[n:2 * n][:, None]
    sig = params[2 * n:3 * n][:, None]
    return (amp * np.exp(-0.5 * ((x[None, :] - cen) / sig) ** 2)).sum(0)


def _fit_cluster(xw, yw, cen0, amp0, sig0, min_sig, max_sig):
    """작은 창 안의 몇 개 peak을 joint fitting. 빠름."""
    n = len(cen0)
    p0 = np.concatenate([amp0, cen0, sig0])
    lo = np.concatenate([np.zeros(n), cen0 - 8.0, np.full(n, min_sig)])
    hi = np.concatenate([amp0 * 5 + 1e-6, cen0 + 8.0, np.full(n, max_sig)])
    p0 = np.minimum(np.maximum(p0, lo + 1e-9), hi - 1e-9)

    def resid(p):
        return _multi_gauss(p, xw) - yw

    try:
        sol = least_squares(resid, p0, bounds=(lo, hi), method="trf", max_nfev=80)
        p = sol.x
    except Exception:
        p = p0
    return p[0:n], p[n:2 * n], p[2 * n:3 * n]


def fit_peaks(x, y_clean, k_prom=5.0, min_fwhm_cm=4.0, max_fwhm_cm=90.0,
              cluster_gap_cm=45.0, noise=None):
    """검출 -> 겹치는 peak끼리 클러스터로 묶어 국소 joint fitting (빠름).
    noise: 검출 임계 기준 노이즈. None이면 신호에서 추정(과검출 위험).
    반환: (amp, cen, sig)."""
    dx = float(np.median(np.abs(np.diff(x))))
    if noise is None:
        noise = _est_noise(y_clean)
    # 절대 바닥도 함께: 최대신호의 1% 미만 봉우리는 무시 (과검출 억제)
    prom = max(k_prom * noise, 0.01 * (y_clean.max() if y_clean.max() > 0 else 1.0), 1e-9)
    idx, _ = find_peaks(y_clean, prominence=prom, distance=max(int(round(min_fwhm_cm / dx)), 1))
    if len(idx) == 0:
        return np.array([]), np.array([]), np.array([])

    fwhm0 = np.clip(peak_widths(y_clean, idx, rel_height=0.5)[0] * dx, min_fwhm_cm, max_fwhm_cm)
    cen_all = x[idx]
    amp_all = np.clip(y_clean[idx], 1e-6, None)
    sig_all = fwhm0 / 2.3548
    min_sig, max_sig = min_fwhm_cm / 2.3548, max_fwhm_cm / 2.3548

    # 인접 peak을 클러스터로 그룹핑 (gap이 크면 새 클러스터)
    order = np.argsort(cen_all)
    cen_all, amp_all, sig_all = cen_all[order], amp_all[order], sig_all[order]
    clusters, cur = [], [0]
    for i in range(1, len(cen_all)):
        if cen_all[i] - cen_all[i - 1] > cluster_gap_cm:
            clusters.append(cur); cur = [i]
        else:
            cur.append(i)
    clusters.append(cur)

    A, C, S = [], [], []
    for cl in clusters:
        cl = np.array(cl)
        c0, a0, s0 = cen_all[cl], amp_all[cl], sig_all[cl]
        pad = max(4.0 * s0.max() * 2.3548, 30.0)
        m = (x >= c0.min() - pad) & (x <= c0.max() + pad)
        af, cf, sf = _fit_cluster(x[m], y_clean[m], c0, a0, s0, min_sig, max_sig)
        A.append(af); C.append(cf); S.append(sf)
    return np.concatenate(A), np.concatenate(C), np.concatenate(S)


def m_fit_resynth(x, y, instrument_fwhm=12.0, min_fwhm_cm=4.0, window=15, poly=3, lam=1e5, k_prom=5.0):
    """
    실전 파이프라인: (SG+arPLS 정리) -> peak fitting -> 장비 broadening 제거 후 재합성.
    - 면적 보존: 폭이 줄면 높이가 오른다 (물리적으로 광자 수 보존).
    - instrument_fwhm: 제거할 장비 선폭 기여분 (cm-1). 실측 PSF로 대체해야 함.
    """
    noise_raw = _est_noise(y)                              # 검출 임계는 '원본' 노이즈 기준
    y_clean = np.clip(m_savgol_arpls(x, y, window, poly, lam), 0, None)
    amp, cen, sig = fit_peaks(x, y_clean, k_prom=k_prom, min_fwhm_cm=min_fwhm_cm, noise=noise_raw)
    out = np.zeros_like(x)
    if len(amp) == 0:
        return out
    fwhm_fit = sig * 2.3548
    area = amp * sig * np.sqrt(2 * np.pi)                 # 보존할 면적
    fwhm_new = np.clip(fwhm_fit - instrument_fwhm, min_fwhm_cm, None)  # 선형 broadening 제거
    sig_new = fwhm_new / 2.3548
    amp_new = area / (sig_new * np.sqrt(2 * np.pi))       # 면적 보존 -> 높이 상승
    params = np.concatenate([amp_new, cen, sig_new])
    return _multi_gauss(params, x)


# ======================================================================
# Voigt 기반 분석-합성 (물리적으로 옳은 버전)
#   측정 = Lorentzian(intrinsic) ⊗ Gaussian(장비 PSF).
#   fit: sigma_G를 알려진 PSF로 '고정'하고 A, center, gamma_L 만 fit (축퇴 회피).
#   재합성: Gaussian 장비 성분만 제거(sigma_G->0), gamma_L 유지, 면적 보존.
#           => 순수 Lorentzian보다 더 좁힐 수 없음 = 과증폭 물리적 불가.
# ======================================================================
def _voigt_sum(params, x, sigma_g):
    n = len(params) // 3
    A = params[0:n]
    c = params[n:2 * n]
    g = params[2 * n:3 * n]
    out = np.zeros_like(x)
    for i in range(n):
        out += A[i] * voigt_profile(x - c[i], sigma_g, max(g[i], 1e-9))
    return out


def _fit_given_centers(xw, yw, centers, sigma_g, min_g, max_g):
    """주어진 center들에 sigma_G 고정 Voigt를 joint fit. 반환 (A, C, G, rms)."""
    n = len(centers)
    c0 = np.asarray(centers, float)
    h0 = np.clip(np.interp(c0, xw, yw), 1e-9, None)
    g0 = np.full(n, min(5.0, max_g))
    v0 = np.array([voigt_profile(0.0, sigma_g, max(gi, 1e-9)) for gi in g0])
    A0 = np.clip(h0 / np.clip(v0, 1e-12, None), 1e-9, None)
    p0 = np.concatenate([A0, c0, g0])
    lo = np.concatenate([np.zeros(n), c0 - 6.0, np.full(n, min_g)])
    hi = np.concatenate([A0 * 20 + 1e-9, c0 + 6.0, np.full(n, max_g)])
    p0 = np.minimum(np.maximum(p0, lo + 1e-12), hi - 1e-12)

    def resid(p):
        return _voigt_sum(p, xw, sigma_g) - yw

    try:
        sol = least_squares(resid, p0, bounds=(lo, hi), method="trf", max_nfev=120)
        p = sol.x
        rms = np.sqrt(np.mean(sol.fun ** 2))
    except Exception:
        p = p0
        rms = np.sqrt(np.mean((_voigt_sum(p0, xw, sigma_g) - yw) ** 2))
    return p[0:n], p[n:2 * n], p[2 * n:3 * n], rms


def _voigt_fwhm(fwhm_g, fwhm_l):
    return 0.5346 * fwhm_l + np.sqrt(0.2166 * fwhm_l ** 2 + fwhm_g ** 2)


def _fit_cluster_ms(xw, yw, c0, h0, g0, sigma_g, min_g, max_g, noise,
                    max_extra=1, add_k=8.0, keep_ratio=0.5):
    """
    Forward model-order 선택: 검출된 center에서 시작해, 잔차가 유의하면(>add_k*noise)
    성분을 하나씩 추가하고 RMS가 충분히(<keep_ratio) 줄 때만 채택.
    => blend가 하나의 giant Voigt로 뭉개지지 않고 여러 성분으로 분해됨.
    """
    inst_fwhm = sigma_g * _FWHM
    centers = list(np.asarray(c0, float))
    A, C, G, rms = _fit_given_centers(xw, yw, centers, sigma_g, min_g, max_g)

    for _ in range(max_extra):
        resid = yw - _voigt_sum(np.concatenate([A, C, G]), xw, sigma_g)
        k = int(np.argmax(resid))
        if resid[k] < add_k * noise:
            break
        cand = xw[k]
        if len(C) and np.min(np.abs(np.asarray(C) - cand)) < 0.5 * inst_fwhm:
            break                                  # 장비폭의 50%보다 가까우면 분리 불가
        A2, C2, G2, rms2 = _fit_given_centers(xw, yw, list(C) + [cand], sigma_g, min_g, max_g)
        if rms2 < keep_ratio * rms:                # 유의미하게 개선될 때만 채택
            A, C, G, rms = A2, C2, G2, rms2
        else:
            break

    # 진폭이 노이즈 수준인 유령 성분 제거 (5σ)
    heights = A * np.array([voigt_profile(0.0, sigma_g, max(gi, 1e-9)) for gi in G])
    keep = heights > 5.0 * noise
    if keep.any():
        A, C, G = A[keep], C[keep], G[keep]
    return A, C, G


def fit_peaks_voigt(x, y_clean, psf_fwhm=10.0, k_prom=5.0, min_fwhm_cm=2.0,
                    max_fwhm_cm=45.0, cluster_gap_cm=45.0, noise=None):
    """검출 -> 클러스터 -> sigma_G 고정 Voigt joint fit. 반환 (A, center, gamma_L)."""
    dx = float(np.median(np.abs(np.diff(x))))
    if noise is None:
        noise = _est_noise(y_clean)
    prom = max(k_prom * noise, 0.01 * (y_clean.max() if y_clean.max() > 0 else 1.0), 1e-9)
    idx, _ = find_peaks(y_clean, prominence=prom, distance=max(int(round(min_fwhm_cm / dx)), 1))
    if len(idx) == 0:
        return np.array([]), np.array([]), np.array([])

    sigma_g = psf_fwhm / _FWHM
    fwhm_meas = np.clip(peak_widths(y_clean, idx, rel_height=0.5)[0] * dx, min_fwhm_cm, max_fwhm_cm)
    # 측정 Voigt fwhm에서 Lorentzian 성분 대략 추정 (초기값)
    fwhm_l0 = np.clip(fwhm_meas - 0.5 * psf_fwhm, min_fwhm_cm, max_fwhm_cm)
    g0_all = fwhm_l0 / 2.0
    h0_all = np.clip(y_clean[idx], 1e-9, None)
    c0_all = x[idx]
    min_g, max_g = min_fwhm_cm / 2.0, max_fwhm_cm / 2.0

    order = np.argsort(c0_all)
    c0_all, h0_all, g0_all = c0_all[order], h0_all[order], g0_all[order]
    clusters, cur = [], [0]
    for i in range(1, len(c0_all)):
        if c0_all[i] - c0_all[i - 1] > cluster_gap_cm:
            clusters.append(cur); cur = [i]
        else:
            cur.append(i)
    clusters.append(cur)

    A, C, G = [], [], []
    for cl in clusters:
        cl = np.array(cl)
        c0, h0, g0 = c0_all[cl], h0_all[cl], g0_all[cl]
        pad = max(4.0 * (g0.max() * 2 + psf_fwhm), 40.0)
        m = (x >= c0.min() - pad) & (x <= c0.max() + pad)
        af, cf, gf = _fit_cluster_ms(x[m], y_clean[m], c0, h0, g0, sigma_g, min_g, max_g, noise)
        A.append(af); C.append(cf); G.append(gf)
    return np.concatenate(A), np.concatenate(C), np.concatenate(G)


# 측정된 장비 응답 — 신규 미필터 Si 520.7 데이터(260807) 기준.
#   구 데이터(sigma2 필터)는 필터 broadening 때문에 14.4로 과대평가됐었음.
#   신규: 측정 FWHM 12.9 = Gaussian 10.8 ⊗ Lorentzian 3.46.
#   이때 Lorentzian 3.46은 Si의 '고유' 선폭(RT ~3.5)이지 장비 성분이 아니므로 장비에서 제외.
#   => 장비 응답은 사실상 순수 Gaussian ~10.5 cm-1.
#   ⚠️ 단, Si는 이 셋업에서 PSF 기준으로 부적합: Si 521은 12.9로 측정되는데
#   같은 셋업의 SiC 972(8.9), Ga2O3 659(8.6)가 더 좁다. peak은 PSF보다 좁을 수 없으므로
#   진짜 PSF <= 8.5. (Si 시료 자체의 응력/손상 broadening으로 추정)
#   -> 관측된 최소 실제 peak(8.0~8.6)보다 작게, 보수적으로 8.0 설정(과샤프닝 방지).
#   2026-08-13 Ga2O3 only_Stokes 레이저 누설선 교차확인:
#     구 반복측정 9.84~9.90, 신규 맵 5.53~7.16 cm-1 (split-Gaussian median).
#   tilted notch 설정/취득군에 따라 폭과 비대칭이 달라 이 선도 단일 전역 PSF를 확정하지 못한다.
#   8.0은 두 측정군 사이의 provisional 값으로 유지한다. 설정별 정량 선폭에는 별도 교정 필요.
INSTRUMENT_GAUSS_FWHM = 8.0    # cm-1 (provisional; 전역 교정값 아님)
INSTRUMENT_LOR_FWHM = 0.5      # cm-1 (잔여분만, 보수적)


def m_fit_resynth_voigt(x, y, inst_gauss_fwhm=INSTRUMENT_GAUSS_FWHM,
                        inst_lor_fwhm=INSTRUMENT_LOR_FWHM, remove_frac=1.0,
                        max_amp=4.0, window=9, poly=3, lam=1e5, k_prom=5.0):
    """
    Voigt 분석-합성 + '측정된' 장비 응답 deconvolution.
    fit: sigma_G를 장비 Gaussian으로 고정하고 gamma_L(측정 Lorentzian) fit.
    재합성: 장비 Voigt(Gaussian+Lorentzian)를 Voigt 대수로 제거, 면적 보존.
      sigma_int = (1-remove_frac)*sigma_inst,  gamma_int = gamma_fit - remove_frac*gamma_inst
    remove_frac로 deconvolution 강도 조절(0=미샤프닝, 1=완전제거).
    """
    noise_raw = _est_noise(y)
    z = savgol_filter(y, window if window % 2 else window + 1, poly)
    y_clean = np.clip(z - arpls_baseline(z, lam=lam), 0, None)
    A, C, G = fit_peaks_voigt(x, y_clean, psf_fwhm=inst_gauss_fwhm, noise=noise_raw, k_prom=k_prom)
    return render_intrinsic(x, A, C, G, y_clean, noise_raw, inst_gauss_fwhm,
                            inst_lor_fwhm, remove_frac, max_amp)


def render_intrinsic(x, A, C, G, envelope, noise, inst_gauss_fwhm=INSTRUMENT_GAUSS_FWHM,
                     inst_lor_fwhm=INSTRUMENT_LOR_FWHM, remove_frac=1.0, max_amp=4.0):
    """
    (면적 A, 중심 C, 측정 Lorentzian gamma_L) -> 장비 deconvolution한 고유 스펙트럼 렌더.
    고전 fit이든 ML 예측이든 '같은' 물리 렌더러를 공유한다 (분석-합성 유지).
    """
    out = np.zeros_like(x)
    if len(A) == 0:
        return out
    for a, c, g in zip(A, C, G):
        fwhm_meas = _voigt_fwhm(inst_gauss_fwhm, 2.0 * g)             # 측정 성분 FWHM
        fwhm_full = max(2.0 * g - inst_lor_fwhm, 0.5)                 # 완전제거 시 고유(Lorentzian)
        fwhm_out = fwhm_meas - remove_frac * (fwhm_meas - fwhm_full)
        fwhm_out = max(fwhm_out, fwhm_meas / max_amp, 0.5)           # 증폭 상한(성분폭)
        comp = a * voigt_profile(x - c, 1e-9, fwhm_out / 2.0)         # 고유 = Lorentzian
        # 성분 '단위'로 진폭 제한: 렌더 높이가 측정 국소높이의 max_amp배를 넘으면 통째로 스케일.
        # (점별 클리핑을 하면 곡선이 잘려 계단/단절이 생기므로 모양을 보존하는 방식으로 제한)
        j = int(np.argmin(np.abs(x - c)))
        lo, hi = max(0, j - 3), min(len(x), j + 4)
        meas_h = float(envelope[lo:hi].max()) if len(envelope) else 0.0
        peak_h = float(comp.max())
        cap = max_amp * meas_h + 3.0 * noise
        if peak_h > cap > 0:
            comp *= cap / peak_h
        out += comp
    return out


# ML 방법 훅 (아키텍처 버그 수정 후 연결) -----------------------------
def make_ml_method(model, device, patch=512, stride=None, window_fn="hann", global_norm=True):
    """
    학습된 torch 모델을 동일 인터페이스로 래핑.
    global_norm=True : 스펙트럼 전체를 하나의 scale로 정규화 (문제4 방지)
    window_fn        : overlap-add 창 함수 ('hann' 권장 -> 이음새 dip 방지, 문제3)
    """
    import torch
    if stride is None:
        stride = patch // 4
    if window_fn == "hann":
        win = np.hanning(patch)
    else:
        win = np.ones(patch)
    win = np.clip(win, 1e-3, None)

    def enhance(x, y):
        n = len(y)
        gscale = np.max(np.abs(y)) if global_norm else None
        acc = np.zeros(n)
        wsum = np.zeros(n)
        starts = list(range(0, max(1, n - patch + 1), stride))
        if starts[-1] != n - patch and n >= patch:
            starts.append(n - patch)
        for s in starts:
            seg = y[s:s + patch]
            scale = gscale if global_norm else (np.max(np.abs(seg)) or 1.0)
            inp = torch.tensor(seg / scale, dtype=torch.float32)[None, None].to(device)
            with torch.no_grad():
                out = model(inp).squeeze().cpu().numpy()
            out = out * scale
            acc[s:s + patch] += out * win
            wsum[s:s + patch] += win
        wsum[wsum == 0] = 1.0
        return np.clip(acc / wsum, 0, None)

    return enhance


# 벤치마크에 올릴 기본 고전 방법 세트
CLASSICAL_DENOISE_BASELINE = {
    "identity": m_identity,
    "savgol": m_savgol,
    "arpls": m_arpls,
    "savgol+arpls": m_savgol_arpls,
}
CLASSICAL_RESOLUTION = {
    "classical_full(SG+arPLS+RL)": m_classical_full,
    "fit_resynth(Gaussian)": m_fit_resynth,
    "fit_resynth(Voigt)": m_fit_resynth_voigt,
}
