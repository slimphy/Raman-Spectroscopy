"""
정답(Ground Truth)을 아는 합성 라만 스펙트럼 생성기 (Voigt 기반).

물리 모델 (실측 lineshape 분석으로 확정):
  intrinsic  = Lorentzian(fwhm_L)                 <- 고유 선폭(포논 수명). 물리적 실재, 제거 불가.
  measured   = intrinsic  ⊗  Gaussian(PSF)  = Voigt(sigma_G, gamma_L)
  즉 장비는 provisional Gaussian PSF(현재 8cm-1)로 컨볼루션한다. 이 Gaussian 성분만 복원 가능.

한 샘플이 담는 것:
  x, y_noisy          : 실측 모사 (Voigt + baseline + notch + 노이즈)   <- 방법 입력
  y_clean_broad       : 노이즈/baseline 없는 측정 신호(Voigt)            <- denoise/baseline 목표
  y_clean_sharp       : 장비 Gaussian 제거한 intrinsic Lorentzian        <- resolution 향상 목표(상한)
  peaks               : list[Peak]
  baseline, transmission, notch_edge_mask, noise_sigma
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.special import voigt_profile
from scipy.ndimage import gaussian_filter1d

_FWHM = 2.3548200450309493   # Gaussian FWHM / sigma


_HCK = 1.4387768775          # hc/k  [cm·K]
LASER_CM = 18797.0           # 532 nm 레이저의 파수 (1e7/532)


def boltzmann_ratio(nu, T, laser_cm=LASER_CM):
    """anti-Stokes / Stokes 세기비.  I_AS/I_S = ((v0+v)/(v0-v))^4 · exp(-hc·v/kT)

    v^4 보정을 빼면 안 된다: Ga2O3 659cm-1에서 그 인자만 1.32배(32%)로,
    Stage 3 목표(log오차 0.03 = 3%)보다 한 자리 크다.
    """
    nu = abs(float(nu))
    f = ((laser_cm + nu) / max(laser_cm - nu, 1e-9)) ** 4
    return f * float(np.exp(-_HCK * nu / max(float(T), 1e-6)))


def temperature_from_ratio(nu, ratio, laser_cm=LASER_CM):
    """세기비 -> 온도 (위 식의 역함수). Stage 3 채점용."""
    nu = abs(float(nu))
    f = ((laser_cm + nu) / max(laser_cm - nu, 1e-9)) ** 4
    r = float(ratio) / f
    if r <= 0:
        return float("nan")
    return -_HCK * nu / float(np.log(r))


@dataclass
class Peak:
    center: float        # cm-1
    height: float        # y_clean_broad 기준 peak 높이(Voigt)
    fwhm_true: float     # intrinsic Lorentzian FWHM (sharp 목표)
    fwhm_meas: float     # measured Voigt FWHM
    area: float          # 적분 세기 (보존량)
    is_real: bool = True
    is_anti: bool = False        # anti-Stokes 짝인가
    partner: float = None        # 짝의 중심 (Stokes 쪽 파수, 부호 있음)


@dataclass
class Sample:
    x: np.ndarray
    y_noisy: np.ndarray
    y_clean_broad: np.ndarray
    y_clean_sharp: np.ndarray
    peaks: list = field(default_factory=list)
    baseline: np.ndarray = None
    transmission: np.ndarray = None
    notch_edge_mask: np.ndarray = None
    noise_sigma: float = 0.0
    psf_fwhm: float = 15.0
    temperature: float = 300.0   # S/AS 세기비를 만든 참 온도 (Stage 3 정답)


def _voigt_area1(x, center, sigma_g, gamma_l):
    """면적 1로 정규화된 Voigt (voigt_profile 자체가 area-normalized)."""
    return voigt_profile(x - center, max(sigma_g, 1e-9), max(gamma_l, 1e-9))


def voigt_fwhm(fwhm_g, fwhm_l):
    """Voigt FWHM 근사 (Olivero-Longbothum)."""
    return 0.5346 * fwhm_l + np.sqrt(0.2166 * fwhm_l ** 2 + fwhm_g ** 2)


def generate_sample(
    seq_len: int = 4096,
    x_min: float = -1850.0,
    x_max: float = 1850.0,
    n_peaks: tuple = (5, 30),
    inst_gauss_fwhm: float = 8.0,    # 신규 데이터 관측 최소 실제 peak(8.0~8.6) 아래로 보수 설정
    inst_lor_fwhm: float = 0.5,      # 장비 Lorentzian 잔여분(Si 고유 선폭은 장비가 아님)
    notch: str = "two_sided",
    notch_pos: float = 0.0,
    notch_halfwidth: float = 120.0,
    notch_sharpness: float = 6.0,
    photon_scale: float = 1500.0,
    read_noise: float = 3.0,
    baseline_amp: float = 0.15,
    difficulty: float = None,       # None=full hard(벤치마크). 0~1이면 커리큘럼.
    amp_hi: float = 0.0,            # peak 높이 상한 지수(10**amp_hi). 실측 강peak 커버용.
    temperature: float = None,      # None이면 250~700K 무작위. S/AS 세기비의 참값.
    as_frac: float = None,          # anti-Stokes 짝을 다는 비율. None이면 무작위.
    rng: np.random.Generator = None,
) -> Sample:
    if rng is None:
        rng = np.random.default_rng()
    # 실측은 레이저 가열로 상온이 아닐 수 있다(Si, GaN_on_Si). 넓게 무작위화.
    T = float(rng.uniform(250.0, 700.0)) if temperature is None else float(temperature)
    # Stokes-only 취득(예: *_only_Stokes.csv)도 있으므로 짝 비율을 섞는다.
    af = float(rng.choice([0.0, 1.0, 1.0, 1.0])) if as_frac is None else float(as_frac)

    # 커리큘럼 난이도 오버레이: 쉬움(개수↓, SNR↑, 진폭범위↓, 단일peak, 넓은간격) -> 어려움
    if difficulty is None:
        _amp_lo, _max_mult, _sep_lo = -2.3, 3, 0.8      # 기존 hard 분포
    else:
        d = float(np.clip(difficulty, 0.0, 1.0))
        n_peaks = (3, int(round(6 + 24 * d)))
        photon_scale = 10 ** rng.uniform(4.3 - 1.6 * d, 4.3)   # 쉬움=고SNR
        read_noise = rng.uniform(1.0, 1.0 + 4.0 * d)
        _amp_lo = -0.5 - 1.8 * d                          # 쉬움=큰peak만, 어려움=넓은 동적범위
        _max_mult = 1 if d < 0.34 else (2 if d < 0.67 else 3)
        _sep_lo = 2.5 - 1.7 * d                           # 쉬움=넓은간격, 어려움=tight

    x = np.linspace(x_min, x_max, seq_len)
    y_sharp = np.zeros_like(x)     # intrinsic Lorentzian (목표)
    y_broad = np.zeros_like(x)     # measured Voigt
    peaks: list[Peak] = []

    sigma_g = inst_gauss_fwhm / _FWHM     # 장비 Gaussian sigma
    gamma_inst = inst_lor_fwhm / 2.0      # 장비 Lorentzian

    # k개의 '사이트' — 각 사이트는 1~3개의 가까운 peak(multiplet) => 해상도 시험
    def _add(center, area, fwhm_l, is_anti=False, partner=None):
        """peak 하나를 파형과 목록에 추가."""
        gamma_l = fwhm_l / 2.0
        gamma_meas = gamma_l + gamma_inst
        nonlocal y_sharp, y_broad
        y_sharp += area * _voigt_area1(x, center, 1e-6, gamma_l)
        y_broad += area * _voigt_area1(x, center, sigma_g, gamma_meas)
        hb = area * _voigt_area1(np.array([center]), center, sigma_g, gamma_meas)[0]
        peaks.append(Peak(center, float(hb), fwhm_l,
                          float(voigt_fwhm(inst_gauss_fwhm, 2 * gamma_meas)),
                          float(area), True, is_anti, partner))

    n_sites = int(rng.integers(n_peaks[0], n_peaks[1] + 1))
    _mult_choices = [m for m in [1, 1, 1, 2, 2, 3] if m <= _max_mult]
    for _ in range(n_sites):
        # 사이트는 Stokes(양수) 쪽에만 둔다. anti-Stokes 쪽은 '거울 짝'으로만 생긴다
        # — 실측의 물리 구조와 일치시켜야 S/AS 면적비(Stage 3)를 학습·평가할 수 있다.
        site = rng.uniform(80.0, x_max - 80)
        mult = int(rng.choice(_mult_choices))
        # intrinsic Lorentzian FWHM. 실측(PSF 8.0 제거 기준) 고유 선폭은 2~11 cm-1 이므로
        # 하한을 4.0 -> 1.0으로 낮춰 실측 분포를 덮는다. (하한 밖이면 폭을 과대예측해 덜 좁아짐)
        # intrinsic Lorentzian FWHM: 1 ~ 32 cm-1, 좁은 쪽에 밀도 집중.
        # (상한을 80까지 넓혀봤으나(v5) 넓은 밴드 검출은 개선 안 되고 선폭축소/저재현이 나빠져 원복.)
        fwhm_l0 = 10 ** rng.uniform(0.0, 1.5)
        offset = 0.0
        for j in range(mult):
            if j == 0:
                center = site
            else:
                sep = fwhm_l0 * rng.uniform(_sep_lo, 2.5)
                offset += sep
                center = site + offset * rng.choice([-1, 1])
            fwhm_l = fwhm_l0 * rng.uniform(0.8, 1.2)
            gamma_l = fwhm_l / 2.0
            height_sharp = 10 ** rng.uniform(_amp_lo + amp_hi, amp_hi)  # intrinsic Lorentzian 높이
            # Lorentzian 정규화 peak = 1/(pi*gamma_l) -> 면적 A
            area = height_sharp * np.pi * gamma_l
            _add(center, area, fwhm_l)                                   # Stokes

            # anti-Stokes 짝: 같은 포논이므로 위치는 -center, 선폭은 동일, 면적만 Boltzmann·v^4 배
            if af > 0 and rng.random() < af and (x_min + 80) <= -center:
                _add(-center, area * boltzmann_ratio(center, T), fwhm_l,
                     is_anti=True, partner=center)

    # --- notch 투과율 ---
    if notch == "two_sided":
        transmission = 1.0 - np.exp(-((np.abs(x - notch_pos) / notch_halfwidth) ** notch_sharpness))
    elif notch == "one_sided":
        transmission = 1.0 / (1.0 + np.exp(-(x - notch_pos) / (notch_halfwidth / notch_sharpness)))
    else:
        transmission = np.ones_like(x)

    tgrad = np.abs(np.gradient(transmission, x))
    edge_thr = tgrad.max() * 0.15 if tgrad.max() > 0 else np.inf
    notch_edge_mask = (tgrad > edge_thr) & (transmission < 0.95)

    y_sharp *= transmission
    y_broad *= transmission

    # 기록된 peak 높이/면적에도 투과율을 반영한다.
    # 빠뜨리면 notch에 걸려 '물리적으로 보이지 않는' peak이 학습 라벨(build_targets)과
    # recall 분모에 그대로 들어가, 없는 자리에 peak을 만들도록 가르치고 recall 상한을 깎는다.
    for p in peaks:
        tr = float(np.interp(p.center, x, transmission))
        p.height *= tr
        p.area *= tr

    # --- baseline ---
    baseline = np.zeros_like(x)
    mu_b = rng.uniform(x_min, x_max)
    sig_b = rng.uniform(500, 1500)
    baseline += baseline_amp * np.exp(-0.5 * ((x - mu_b) / sig_b) ** 2)
    baseline += np.polyval(rng.uniform(-4e-9, 4e-9, 3), x)
    baseline = baseline - baseline.min() + rng.uniform(0.03, 0.12)
    baseline *= transmission

    # --- 물리적 노이즈 (Poisson photon + Gaussian read) ---
    clean = y_broad + baseline
    photons = rng.poisson(np.clip(clean * photon_scale, 0, None))
    read = rng.normal(0, read_noise, size=seq_len)
    noise = (photons + read) / photon_scale - clean

    # 실측 저장 파이프라인의 Gaussian 필터(sigma~2)를 모사: 노이즈 상관 랜덤화.
    #   sigma_s=0 -> 신규(미필터) 데이터, sigma_s~2 -> 구(필터) 데이터. 둘 다 덮어 범용.
    #   smoothing이 std를 줄이므로 목표 진폭으로 되돌려 SNR과 상관을 분리 제어.
    sigma_s = rng.uniform(0.0, 2.5)
    if sigma_s > 0.3:
        cn = gaussian_filter1d(noise, sigma_s)
        noise = cn * (noise.std() / (cn.std() + 1e-12))
    y_noisy = clean + noise

    # 상관-강건 추정(detrend 후 값의 MAD) — asinh 스케일이 필터/white 모두 정확하도록
    r = y_noisy - gaussian_filter1d(y_noisy, 30.0)
    noise_sigma = float(1.4826 * np.median(np.abs(r - np.median(r))))

    return Sample(
        x=x, y_noisy=y_noisy, y_clean_broad=y_broad, y_clean_sharp=y_sharp,
        peaks=peaks, baseline=baseline, transmission=transmission,
        notch_edge_mask=notch_edge_mask, noise_sigma=noise_sigma,
        psf_fwhm=voigt_fwhm(inst_gauss_fwhm, inst_lor_fwhm), temperature=T,
    )


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = generate_sample(rng=np.random.default_rng(0))
    print(f"peaks: {len(s.peaks)}  height {min(p.height for p in s.peaks):.4f}~{max(p.height for p in s.peaks):.4f}")
    print(f"noise_sigma ~ {s.noise_sigma:.5f}, PSF={s.psf_fwhm}")
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax[0].plot(s.x, s.y_noisy, lw=0.6, color="gray", label="y_noisy")
    ax[0].plot(s.x, s.y_clean_broad, lw=1.2, color="tab:blue", label="measured Voigt (denoise target)")
    ax[0].legend(); ax[0].set_title("synthetic (Voigt)")
    ax[1].plot(s.x, s.y_clean_broad, lw=1.2, color="tab:blue", label="measured Voigt")
    ax[1].plot(s.x, s.y_clean_sharp, lw=1.0, color="crimson", label="intrinsic Lorentzian (sharp target)")
    ax[1].legend(); ax[1].set_xlabel("Raman shift (cm-1)")
    fig.tight_layout(); fig.savefig("eval_harness/_synth_preview.png", dpi=120)
    print("saved eval_harness/_synth_preview.png")
