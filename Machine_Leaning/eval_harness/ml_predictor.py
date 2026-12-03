"""
분석-합성을 유지하는 ML peak 파라미터 예측기.

구조:
  1D U-Net(입력: 정규화된 raw 스펙트럼) -> 3채널 맵 출력
     (a) heatmap   : peak 중심 확률
     (b) amp       : peak 높이(정규화)
     (c) gamma_L   : 측정 Lorentzian 반치폭(cm-1)
  후처리: heatmap 극대점(>임계) 선택 -> 각 점의 amp/gamma 읽기 -> (A,C,G) 삼중항
  렌더: methods.render_intrinsic (고전과 '동일한' 물리 렌더러 = 장비 deconvolution + 안전장치)

=> hallucination/갈라짐/비율왜곡이 구조적으로 안 생기고, 추론은 GPU에서 <1ms.
학습 라벨은 synth.py의 정확한 정답 peak 목록. 평가는 metrics 하네스로 고전과 동일 채점.
"""
from __future__ import annotations
import copy
import time
import numpy as np
import torch
import torch.nn as nn

from synth import generate_sample, voigt_fwhm
import methods as M

_FWHM = 2.3548200450309493
SEQ_LEN = 4096
SIGMA_G = M.INSTRUMENT_GAUSS_FWHM / _FWHM
from scipy.special import voigt_profile
_V0 = float(voigt_profile(0.0, SIGMA_G, 1.0))  # 참고용

# 입력 dynamic-range 압축: 노이즈로 스케일 후 asinh -> 검출이 '전역최대 대비'가 아니라 'SNR 기반'.
# anti-Stokes 등 작지만 노이즈보다 큰 peak이 큰 Stokes peak에 눌리지 않게 함.
K_NOISE = 3.0

# PeakNet은 아래의 균일한 물리 격자에서 학습됐다. Conv1d의 receptive field는
# '점 수' 단위이므로 입력 dx가 달라지면 같은 8 cm-1 peak도 전혀 다른 폭으로 보인다.
# production과 모든 평가 경로가 이 계약을 공유하도록 여기서 한 번만 정의한다.
TRAIN_X_MIN = -1850.0
TRAIN_X_MAX = 1850.0
TRAIN_POINTS = 4096
TRAIN_DX = (TRAIN_X_MAX - TRAIN_X_MIN) / (TRAIN_POINTS - 1)
GRID_RTOL = 0.01
DEFAULT_THR = 0.80


def _asinh_in(y, noise):
    return np.arcsinh(y / (K_NOISE * max(float(noise), 1e-12))).astype(np.float32)


def prepare_spectrum(x, y, grid_mode="auto", grid_rtol=GRID_RTOL):
    """입력을 검증·정렬하고 PeakNet 학습 격자로 맞춘다.

    grid_mode:
      - ``auto``   : dx/등간격성이 학습 계약과 다르면 TRAIN_DX로 보간(권장).
      - ``strict`` : 계약 밖 입력을 ValueError로 거부.
      - ``native`` : 보간하지 않음. 기존 결과 재현/진단 전용.

    반환 dict의 x/y는 정렬된 원자료, x_model/y_model은 실제 네트워크 입력이다.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("x, y는 같은 길이의 1차원 배열이어야 합니다.")
    if len(x) < 64:
        raise ValueError("스펙트럼이 너무 짧습니다 (64점 이상 필요).")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x 또는 y에 NaN/Inf가 있습니다.")
    if grid_mode not in {"auto", "strict", "native"}:
        raise ValueError("grid_mode는 'auto', 'strict', 'native' 중 하나여야 합니다.")

    order = np.argsort(x, kind="stable")
    x = x[order].copy()
    y = y[order].copy()
    d = np.diff(x)
    if np.any(d <= 0):
        raise ValueError("x에는 중복 파수값이 없어야 합니다.")
    dx = float(np.median(d))
    nonuniformity = float(np.max(np.abs(d - dx)) / max(abs(dx), 1e-12))
    dx_error = float(abs(dx - TRAIN_DX) / TRAIN_DX)
    needs_resample = dx_error > grid_rtol or nonuniformity > grid_rtol

    if grid_mode == "strict" and needs_resample:
        raise ValueError(
            f"입력 파수 격자가 학습 계약과 다릅니다: median dx={dx:.6g}, "
            f"비등간격도={nonuniformity:.1%}; 요구 dx={TRAIN_DX:.6g} cm-1. "
            "grid_mode='auto'를 사용해 내부 보간하십시오.")

    resampled = bool(grid_mode == "auto" and needs_resample)
    if resampled:
        n_model = int(round((x[-1] - x[0]) / TRAIN_DX)) + 1
        if n_model < 64:
            raise ValueError(
                f"파수 범위가 너무 좁습니다 ({x[-1] - x[0]:.2f} cm-1). "
                f"학습 격자 {TRAIN_DX:.3f} cm-1에서 64점 이상 필요합니다.")
        x_model = np.linspace(x[0], x[-1], n_model)
        y_model = np.interp(x_model, x, y)
    else:
        x_model, y_model = x, y

    return dict(
        x=x, y=y, x_model=x_model, y_model=y_model,
        resampled=resampled, source_points=int(len(x)), model_points=int(len(x_model)),
        source_dx=dx, model_dx=float(np.median(np.diff(x_model))),
        nonuniformity=nonuniformity, dx_relative_error=dx_error,
        train_dx=TRAIN_DX, grid_mode=grid_mode)


def _random_source_axis(x, rng, vary_points=False):
    """실측형 점 수/비등간격 x축을 만든다(끝점은 보존).

    신규 맵에서 관측된 최대 비등간격도 약 24%를 포함한다. ``vary_points=True``인 별도
    스트레스 시험에서만 점 수가 다른 장비/내보내기 조건까지 덮는다. 네트워크 입력이 아니라
    *전처리 전 취득축*을 모사한다.
    """
    x = np.asarray(x, float)
    n = (int(rng.choice([1024, 2048, 3072, 4096, 6144, 8192],
                        p=[0.05, 0.15, 0.15, 0.30, 0.20, 0.15]))
         if vary_points else len(x))
    u = np.linspace(0.0, 1.0, n)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    strength = rng.uniform(0.02, 0.28)
    shape = (0.70 * rng.uniform(-1.0, 1.0) * (2.0 * u[:-1] - 1.0)
             + 0.30 * np.sin(2.0 * np.pi * u[:-1] + phase))
    spacing = np.exp(strength * shape)
    cum = np.r_[0.0, np.cumsum(spacing)]
    cum /= cum[-1]
    return x[0] + (x[-1] - x[0]) * cum


def _sample_on_source_grid(x, y, source_x):
    return np.interp(source_x, np.asarray(x, float), np.asarray(y, float))


def _grid_augmented_sample(sample, rng, probability=0.80, vary_points=False):
    """비균일 취득축을 거쳐 정확히 production 표준격자로 돌아온 학습 샘플."""
    if probability <= 0 or rng.random() >= probability:
        return sample
    s = copy.copy(sample)
    source_x = _random_source_axis(sample.x, rng, vary_points=vary_points)

    def roundtrip(values):
        if values is None:
            return None
        source_y = _sample_on_source_grid(sample.x, values, source_x)
        q = prepare_spectrum(source_x, source_y, grid_mode="auto")
        return np.interp(sample.x, q["x_model"], q["y_model"])

    s.y_noisy = roundtrip(sample.y_noisy)
    s.y_clean_broad = roundtrip(sample.y_clean_broad)
    s.y_clean_sharp = roundtrip(sample.y_clean_sharp)
    s.baseline = roundtrip(sample.baseline)
    s.transmission = roundtrip(sample.transmission)
    if sample.notch_edge_mask is not None:
        s.notch_edge_mask = roundtrip(sample.notch_edge_mask.astype(float)) >= 0.5
    residual = s.y_noisy - s.y_clean_broad - (s.baseline if s.baseline is not None else 0.0)
    s.noise_sigma = float(max(M._est_noise_robust(residual), 1e-12))
    return s


# ======================================================================
# 1D U-Net (multi-head)
# ======================================================================
class DConv(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ci, co, 5, padding=2), nn.BatchNorm1d(co), nn.ReLU(inplace=True),
            nn.Conv1d(co, co, 5, padding=2), nn.BatchNorm1d(co), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


# 넓은 밴드 전용 채널이 담당하는 경계(측정 FWHM, cm-1).
# 고정 splat(~1.8cm-1)은 60cm-1급 밴드의 '중심'을 정의하지 못해 확신도가 낮게 나온다.
# 폭에 비례하는 splat을 단일 채널에 쓰면(v6) 좁은 peak까지 흐려져 실패했으므로 채널을 나눈다.
BROAD_FWHM_CM = 14.0


class PeakNet1D(nn.Module):
    def __init__(self, base=32, broad_head=True):
        super().__init__()
        self.broad_head = broad_head
        self.e1 = DConv(1, base)
        self.e2 = DConv(base, base * 2)
        self.e3 = DConv(base * 2, base * 4)
        self.bott = DConv(base * 4, base * 8)
        self.pool = nn.MaxPool1d(2)
        self.u3 = nn.ConvTranspose1d(base * 8, base * 4, 2, 2)
        self.d3 = DConv(base * 8, base * 4)
        self.u2 = nn.ConvTranspose1d(base * 4, base * 2, 2, 2)
        self.d2 = DConv(base * 4, base * 2)
        self.u1 = nn.ConvTranspose1d(base * 2, base, 2, 2)
        self.d1 = DConv(base * 2, base)
        self.head = nn.Conv1d(base, 4 if broad_head else 3, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        b = self.bott(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        o = self.head(d1)
        self._heat_logit = o[:, 0]          # BCE-with-logits용 (수치 안정)
        heat = torch.sigmoid(o[:, 0])
        amp = torch.nn.functional.softplus(o[:, 1])
        gamma = torch.nn.functional.softplus(o[:, 2]) + 1.0    # cm-1, 최소 1
        # 넓은 밴드 채널: 반환값 개수를 바꾸면 모든 호출부가 깨지므로 속성으로 실어 보낸다
        # (_heat_logit과 같은 방식). 없는 모델(구 체크포인트)은 0으로 채워 무해하게.
        if self.broad_head:
            self._heat_broad_logit = o[:, 3]
            self._heat_broad = torch.sigmoid(o[:, 3])
        else:
            self._heat_broad_logit = None
            self._heat_broad = torch.zeros_like(heat)
        return heat, amp, gamma


# ======================================================================
# 라벨(target) 생성: synth 정답 peak -> 맵
# ======================================================================
# 라벨 병합 거리 = _decode가 강제하는 최소 검출간격(0.9*PSF)과 동일.
# 이보다 가까운 성분은 봉우리가 하나뿐이라 둘로 셀 방법이 없다.
LABEL_MERGE_CM = 0.9 * M.INSTRUMENT_GAUSS_FWHM


def _merge_labels(sample, det):
    """분해 불가능한(간격 < LABEL_MERGE_CM) 성분들을 '하나의 라벨'로 합친다.

    합치지 않으면 봉우리가 하나뿐인 자리에 정답지가 peak 2개를 표시하게 되어,
    모델에게 물리적으로 불가능한 것을 요구한다(notch 라벨 버그와 같은 종류).
    측정 결과 인접 쌍의 39.7%가 PSF 미만이었으므로 영향이 작지 않다.
    성분 자체는 신호에 그대로 두어 blend 파형은 계속 학습한다.
    반환: [(center, height, gamma_L), ...]
    """
    if not det:
        return []
    det = sorted(det, key=lambda p: p.center)
    groups, cur = [], [det[0]]
    for p in det[1:]:
        if p.center - cur[-1].center < LABEL_MERGE_CM:
            cur.append(p)
        else:
            groups.append(cur); cur = [p]
    groups.append(cur)

    x, yb = sample.x, sample.y_clean_broad
    out = []
    for g in groups:
        if len(g) == 1:
            p = g[0]
            out.append((p.center, p.height, (p.fwhm_true + M.INSTRUMENT_LOR_FWHM) / 2.0))
            continue
        # 중심·높이는 '실제 관측되는 봉우리'에서 읽는다(겹침으로 둘 다 어긋나므로)
        m = (x >= g[0].center - 2.0) & (x <= g[-1].center + 2.0)
        j = int(np.argmax(yb[m]))
        c, h = float(x[m][j]), float(yb[m][j])
        # 유효 폭: 성분폭(면적가중 평균)과 성분 간 벌어짐을 함께 반영
        w = np.array([p.area for p in g], float); w = w / max(w.sum(), 1e-12)
        fwhm_mean = float(np.sum(w * np.array([p.fwhm_true for p in g])))
        span = float(g[-1].center - g[0].center)
        fwhm_eff = float(np.hypot(fwhm_mean, span))
        out.append((c, h, (fwhm_eff + M.INSTRUMENT_LOR_FWHM) / 2.0))
    return out


def build_targets(sample, splat_px=2, win_px=2):
    x = sample.x
    L = len(x)
    y = sample.y_noisy
    noise = max(float(sample.noise_sigma), 1e-12)
    kn = K_NOISE * noise
    yin = _asinh_in(y, noise)                 # asinh(SNR) 입력

    H = np.zeros(L, np.float32)
    HB = np.zeros(L, np.float32)              # 넓은 밴드 전용 채널
    AMP = np.zeros(L, np.float32)
    GAM = np.zeros(L, np.float32)
    MASK = np.zeros(L, np.float32)
    Wh = np.ones(L, np.float32)               # heatmap loss 가중 (작은 peak↑)
    Wb = np.ones(L, np.float32)
    dx = float(np.median(np.abs(np.diff(x))))
    det = _merge_labels(sample, [p for p in sample.peaks if p.height > 3.0 * noise])
    ref = max((h for _, h, _ in det), default=1.0)
    for c_p, h_p, g_p in det:
        i = int(np.argmin(np.abs(x - c_p)))
        w_peak = float(np.clip(ref / max(h_p, 1e-12), 1.0, 8.0))   # 작을수록 최대 8배
        fwhm_meas = voigt_fwhm(M.INSTRUMENT_GAUSS_FWHM, 2.0 * g_p)
        if fwhm_meas > BROAD_FWHM_CM:
            # 넓은 채널에 폭 맞춤 splat 추가. **좁은 채널에서 빼지 않는다(비배타 배정).**
            #
            # ❌ s4는 배타 배정(넓으면 좁은 채널에서 제외)이었고, 그 결과 측정 FWHM이 경계
            #    바로 위인 주peak(Si 526, FWHM 14.4)이 좁은 채널에서 사라져 **최강 peak을
            #    31개 중 24개 스펙트럼에서 놓쳤다**(오차 중앙 23.7cm-1). 경계에 걸린 peak을
            #    잃지 않으려면 양쪽에 모두 라벨해야 한다.
            # ❌ '구간(segmentation) 라벨'(반치폭 평탄부)도 시도했으나 실패(s5, recall 36.8%).
            #    자세한 내용은 _broad_segments 주석 참조.
            sp = max(fwhm_meas / 4.0 / dx, 4.0)
            blo, bhi = max(0, int(i - 3 * sp)), min(L, int(i + 3 * sp) + 1)
            kb = np.arange(blo, bhi)
            HB[kb] = np.maximum(HB[kb], np.exp(-0.5 * ((kb - i) / sp) ** 2))
            Wb[blo:bhi] = np.maximum(Wb[blo:bhi], w_peak)
        # 좁은 채널: 모든 peak(넓은 것 포함)에 기존과 동일한 고정 splat
        lo, hi = max(0, i - 3 * splat_px), min(L, i + 3 * splat_px + 1)
        k = np.arange(lo, hi)
        H[k] = np.maximum(H[k], np.exp(-0.5 * ((k - i) / splat_px) ** 2))
        wlo, whi = max(0, i - win_px), min(L, i + win_px + 1)
        AMP[wlo:whi] = np.arcsinh(h_p / kn)                         # asinh 압축된 높이
        GAM[wlo:whi] = g_p                                          # 측정 Lorentzian gamma
        MASK[wlo:whi] = 1.0
        Wh[lo:hi] = np.maximum(Wh[lo:hi], w_peak)
    return yin, H, HB, AMP, GAM, MASK, Wh, Wb


def make_batch(bs, rng, difficulty=None, splat_px=2, neg_frac=0.15, sparse_frac=0.20,
               grid_aug_prob=0.0, grid_point_count_aug=False):
    """neg_frac: peak이 전혀 없는 '순수 노이즈' 샘플 비율(하드 네거티브).
    배경에서 peak을 만들지 않도록 명시적으로 학습 -> 실측 과검출 억제.
    sparse_frac: peak이 1~3개뿐인 '저정보' 스펙트럼 비율. 실측 Si가 여기 해당하는데
    기본 분포(5~30개) 밖이라, 모든 임계에서 Si만 저재현 9~18%로 유독 나빴다."""
    ins, Hs, Bs, As, Gs, Ms, Ws, WBs = [], [], [], [], [], [], [], []
    for i in range(bs):
        if difficulty is None:
            # SNR 범위: 실측 강peak은 SNR~1400(asinh 6.9)까지 나온다. photon_scale 상한을
            # 크게 올려 학습 분포가 실측을 덮게 함(밖이면 heatmap donut/split 아티팩트 발생).
            npk = (1, 4) if rng.random() < sparse_frac else (5, 30)
            s = generate_sample(rng=rng, n_peaks=npk,
                                photon_scale=10 ** rng.uniform(2.7, 6.0),
                                read_noise=rng.uniform(1.0, 5.0),
                                amp_hi=rng.uniform(0.0, 2.0))
        else:
            s = generate_sample(rng=rng, difficulty=difficulty)
        s = _grid_augmented_sample(s, rng, probability=grid_aug_prob,
                                   vary_points=grid_point_count_aug)
        yin, H, HB, AMP, GAM, MASK, Wh, Wb = build_targets(s, splat_px=splat_px)
        if i < int(bs * neg_frac):            # 하드 네거티브: 신호 제거, 노이즈만
            noise_only = s.y_noisy - s.y_clean_broad
            nz = M._est_noise_robust(noise_only)
            yin = _asinh_in(noise_only, nz)
            H = np.zeros_like(H); HB = np.zeros_like(HB); AMP = np.zeros_like(AMP)
            GAM = np.zeros_like(GAM); MASK = np.zeros_like(MASK)
            Wh = np.ones_like(Wh); Wb = np.ones_like(Wb)
        ins.append(yin); Hs.append(H); Bs.append(HB); As.append(AMP)
        Gs.append(GAM); Ms.append(MASK); Ws.append(Wh); WBs.append(Wb)
    t = lambda a: torch.tensor(np.stack(a))
    return t(ins).unsqueeze(1), t(Hs), t(Bs), t(As), t(Gs), t(Ms), t(Ws), t(WBs)


def focal_mse(pred, target, w, gamma=2.0, neg_w=30.0):
    """CenterNet식 focal 가중 MSE (배경 벌점 강화판).
    배경 픽셀 수가 peak보다 압도적이라, n_pos 정규화만으로는 배경 억제가 느리다.
    neg_w로 배경 오검출 벌점을 키워 '노이즈에서 peak 안 만들기'를 빠르게 학습."""
    pos = (target > 0.9).float()
    neg = 1.0 - pos
    err = (pred - target) ** 2
    pos_loss = (pos * err * (1 - pred).clamp(min=1e-4) ** gamma * w).sum() / pos.sum().clamp(min=1)
    neg_loss = (neg * err * pred.clamp(min=1e-4) ** gamma * (1 - target) ** 4).sum() / neg.sum().clamp(min=1)
    return pos_loss + neg_w * neg_loss


# ======================================================================
# 학습
# ======================================================================
def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validate(model, device, n=48, thr=DEFAULT_THR, seed=4242, w_false=10.0,
             grid_aug_prob=0.0, grid_point_count_aug=False):
    """검증 점수 = Stage 1 게이트와 '같은 기준'으로 채점.

    이전 버전은 thr=0.3 + heatmap 극대점만으로 채점해 실제 운용점(thr=0.80, production
    검출 경로)과 달랐다. 그래서 best-val로 고른 체크포인트가 운용 지표에서 최선이라는
    보장이 없었다. 이제 stage1_count.detect()/gt_units()를 그대로 쓴다.
      recall = 분리가능 GT 단위(SNR>=10)의 1:1 매칭률
      false  = 어떤 GT와도 안 맞는 검출 수/스펙트럼
      hall   = 순수 노이즈에서 만들어낸 검출 수/스펙트럼 (하드 게이트용)
    """
    from stage1_count import detect, gt_units, match_1to1   # 순환 import 회피(지연 로드)
    model.eval()
    rng = np.random.default_rng(seed)
    fps, recs, halls = [], [], []
    for i in range(n):
        s = generate_sample(rng=rng, photon_scale=10 ** rng.uniform(2.7, 6.0),
                            read_noise=rng.uniform(1.0, 5.0), amp_hi=rng.uniform(0.0, 2.0))
        if grid_aug_prob > 0 and rng.random() < grid_aug_prob:
            source_x = _random_source_axis(s.x, rng, vary_points=grid_point_count_aug)
            source_y = _sample_on_source_grid(s.x, s.y_noisy, source_x)
        else:
            source_x, source_y = s.x, s.y_noisy
        C, noise = detect(model, device, source_x, source_y, thr=thr)
        cen, hei, _ = gt_units(s)
        sel = (hei / max(noise, 1e-12)) >= 10.0
        if sel.sum():
            recs.append(len(match_1to1(cen[sel], C)) / int(sel.sum()))
        raw = np.array([p.center for p in s.peaks], float)
        fps.append(sum(1 for c in C if len(raw) == 0 or np.min(np.abs(raw - c)) > 8.0))
        # 순수 노이즈(하드 네거티브) 검사 = 할루시네이션 직접 측정
        no = s.y_noisy - s.y_clean_broad
        source_no = _sample_on_source_grid(s.x, no, source_x)
        halls.append(len(detect(model, device, source_x, source_no, thr=thr)[0]))
    fp_mean = float(np.mean(fps)); rec = float(np.mean(recs)) if recs else 0.0
    hall = float(np.mean(halls))
    # 게이트 목표는 recall 99% '그리고' false 0.01. w_false=1이면 false 0.05의 벌점이
    # 0.05로 recall 차이에 묻혀 사실상 'recall 최대화'가 된다 -> 10으로 올려 실제로 경합시킨다.
    # n도 16 -> 48. n=16으로는 0.01과 0.05를 통계적으로 구분할 수 없어 선택이 눈을 감고 있었다.
    score = rec - w_false * fp_mean
    model.train()
    return score, rec, fp_mean, hall


def train(epochs=12, steps=120, bs=12, lr=1e-3, device=None, ckpt="raman_peaknet.pth",
          seed=0, ema_decay=0.999, use_focal=True, hall_max=0.5,
          grid_aug_prob=0.0, grid_point_count_aug=False, init_ckpt=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    model = PeakNet1D().to(device)
    if init_ckpt is not None:
        state = torch.load(init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state)
    ema = PeakNet1D().to(device); ema.load_state_dict(model.state_dict())
    initial_state = {k: v.detach().clone() for k, v in ema.state_dict().items()}
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps,
                                                pct_start=0.25)
    rng = np.random.default_rng(seed)
    l1 = nn.L1Loss(reduction="none")
    best = (-1e9, None)
    print(f"[train] device={device}, epochs={epochs}, steps={steps}, bs={bs}, seed={seed}, "
          f"focal={use_focal}, EMA={ema_decay}, grid_aug={grid_aug_prob}, "
          f"point_count_aug={grid_point_count_aug}, init={init_ckpt}")
    for ep in range(epochs):
        model.train(); tot = 0.0; t0 = time.time()
        for _ in range(steps):
            xin, H, HB, A, G, Msk, Wh, Wb = [t.to(device) for t in
                                             make_batch(bs, rng, grid_aug_prob=grid_aug_prob,
                                                        grid_point_count_aug=grid_point_count_aug)]
            heat, amp, gam = model(xin)
            if use_focal:
                # BCE-with-logits: sigmoid+MSE보다 그래디언트가 강해 '배경 억제'가
                # 상전이 없이 안정적으로 학습됨(run간 분산의 주원인 해소).
                loss_h = nn.functional.binary_cross_entropy_with_logits(
                    model._heat_logit, H, weight=Wh)
            else:
                loss_h = (((heat - H) ** 2) * Wh).mean()
            if model.broad_head:              # 넓은 밴드 채널
                loss_h = loss_h + nn.functional.binary_cross_entropy_with_logits(
                    model._heat_broad_logit, HB, weight=Wb)
            m = Msk.sum().clamp(min=1)
            loss = loss_h + (l1(amp, A) * Msk).sum() / m + 0.1 * (l1(gam, G) * Msk).sum() / m
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 그래디언트 클리핑
            opt.step(); sched.step()
            with torch.no_grad():                                     # EMA 갱신
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1 - ema_decay)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            tot += loss.item()
        sc, rec, fp, hall = validate(
            ema, device, grid_aug_prob=grid_aug_prob,
            grid_point_count_aug=grid_point_count_aug)
        # 할루시네이션 하드 게이트: 순수 노이즈에서 가짜 peak을 만들면 저장 후보에서 제외.
        # epoch를 늘려도 '노이즈를 peak으로 보는' 모델은 절대 채택되지 않는다.
        star = ""
        if hall <= hall_max and sc > best[0]:
            best = (sc, {k: v.detach().clone() for k, v in ema.state_dict().items()}); star = " *best"
        elif hall > hall_max:
            star = f"  (거부: 할루시네이션 {hall:.1f}>{hall_max})"
        print(f"  ep{ep+1:02d}/{epochs} loss {tot/steps:.4f} | val score {sc:.3f} "
              f"(recall {rec:.3f}, false {fp:.3f}, hall {hall:.3f}) {time.time()-t0:.0f}s{star}",
              flush=True)
    if best[1] is not None:
        ema.load_state_dict(best[1])
        saved_label = f"val score {best[0]:.3f}"
    else:
        ema.load_state_dict(initial_state)
        saved_label = "initial model (no epoch passed gate)"
        print("[train] no epoch passed the hallucination gate; saving the initial model")
    torch.save(ema.state_dict(), ckpt)
    print(f"[train] saved best-val EMA -> {ckpt}  ({saved_label})")
    return ema


# 커리큘럼 단계: (이름, 에폭, 난이도 시작→끝, w_heat, w_amp, w_gamma, splat_px)
#  1 개수 -> 2 위치(splat 좁힘) -> 3 세기 -> 4 폭/deconvolution.  난이도 점증.
CURRICULUM = [
    ("1-count",     4, 0.00, 0.25, 1.0, 0.0, 0.0, 4),
    ("2-position",  4, 0.20, 0.50, 1.0, 0.3, 0.0, 2),
    ("3-intensity", 5, 0.40, 0.75, 1.0, 1.0, 0.2, 2),
    ("4-width",     6, 0.60, 1.00, 1.0, 1.0, 1.0, 2),
]


def _count_acc(model, device, difficulty, n=24, thr=0.3, tol=6.0):
    """검출 개수 정확도(±1 이내 비율)와 recall — 단계1 모니터."""
    from scipy.signal import find_peaks
    rng = np.random.default_rng(999)
    exact = 0; near = 0
    for _ in range(n):
        s = generate_sample(rng=rng, difficulty=difficulty)
        noise = max(s.noise_sigma, 1e-12)
        with torch.no_grad():
            heat, _, _ = model(torch.tensor(_asinh_in(s.y_noisy, noise))[None, None].to(device))
        idx, _ = find_peaks(heat[0].cpu().numpy(), height=thr, distance=5)
        n_gt = sum(1 for p in s.peaks if p.height > 3 * noise)
        n_det = len(idx)
        exact += (n_det == n_gt)
        near += (abs(n_det - n_gt) <= 1)
    return exact / n, near / n


def train_curriculum(steps=100, bs=12, lr=1e-3, device=None, ckpt="raman_peaknet.pth", seed=0):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = PeakNet1D().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    l1 = nn.L1Loss(reduction="none")
    print(f"[curriculum] device={device}, steps/epoch={steps}, bs={bs}")
    for name, epochs, d0, d1, wh, wa, wg, splat in CURRICULUM:
        print(f"\n── Stage {name}  (w_heat={wh}, w_amp={wa}, w_gamma={wg}, splat={splat}) ──")
        for ep in range(epochs):
            d = d0 + (d1 - d0) * (ep / max(epochs - 1, 1))
            model.train(); tot = 0.0; t0 = time.time()
            for _ in range(steps):
                xin, H, A, G, Msk, Wh = [t.to(device) for t in
                                         make_batch(bs, rng, difficulty=d, splat_px=splat)]
                heat, amp, gam = model(xin)
                m = Msk.sum().clamp(min=1)
                loss = wh * (((heat - H) ** 2) * Wh).mean()
                if wa > 0:
                    loss = loss + wa * (l1(amp, A) * Msk).sum() / m
                if wg > 0:
                    loss = loss + wg * 0.1 * (l1(gam, G) * Msk).sum() / m
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item()
            ex, nr = _count_acc(model, device, d)
            print(f"  {name} ep{ep+1}/{epochs} d={d:.2f} loss={tot/steps:.4f} "
                  f"count정확={ex*100:.0f}% (±1 {nr*100:.0f}%) ({time.time()-t0:.0f}s)")
    torch.save(model.state_dict(), ckpt)
    print(f"\n[curriculum] saved {ckpt}")
    return model


# ======================================================================
# 디코드 + enhance 래퍼 (harness 인터페이스)
# ======================================================================
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d


def _broad_segments(heat_broad, thr, min_len_px):
    """넓은 채널의 연속 구간을 찾아 각 구간의 (가중)중심 인덱스를 반환한다.
    구간 라벨과 짝을 이루는 디코딩 — 어깨/중심 판정이 필요 없다.

    ❌ 실패 기록(s5): 넓은 밴드를 반치폭 구간 평탄부로 라벨하고 이 디코더로 중심을 취했으나
       고립 recall 36.8%로 붕괴. 학습 궤적상 recall이 ep32까지 0이다가 0.78에서 정체하고,
       false는 0.33~0.58에서 끝까지 내려오지 않았다(s3/s4는 false 0.000 구간이 존재).
       평탄부 라벨은 양성 영역이 커서 출력이 넓게 임계를 넘고, 구간이 부분적으로 끊기거나
       번지면서 중심이 흔들린다. => `build_targets`의 구간 라벨과 함께 비활성.
    """
    m = heat_broad > thr
    out, i, L = [], 0, len(m)
    while i < L:
        if not m[i]:
            i += 1
            continue
        j = i
        while j < L and m[j]:
            j += 1
        if j - i >= min_len_px:
            w = heat_broad[i:j]
            out.append(int(round(i + float(np.sum(np.arange(j - i) * w) / max(w.sum(), 1e-12)))))
        i = j
    return np.array(out, dtype=int)


def _reject_shoulders(x, y_sig, heat, heat_broad, gam, idx, dx, shoulder_frac=0.5,
                      alpha=0.92):
    """넓은 밴드 검출 중 '어깨(flank)'에 찍힌 것을 기각한다.

    s4에서 false 6건이 전부 이 유형이었다 — 신호는 95.8σ로 실재하나 GT 중심에서 27cm-1 이탈.
    판정: 폭에 맞춰 평활화한 신호에서, 검출 위치의 값이 ±shoulder_frac·FWHM 창 안 최댓값의
    alpha배 이상이어야 한다. 밴드 중심이면 비율 1.0, 어깨면 창 안에 더 높은 값이 있어 낮아진다.
    (정확한 국소최대를 요구하면 1~2px 어긋남에도 기각되어 recall이 97→66%로 무너진다.)

    ⚠️ 위치를 '옮기지' 않고 '기각만' 한다. 옮기는 방식은 이미 실패했다
    (탐색창을 넓히면 멀쩡한 검출이 다른 봉우리로 밀려나 false가 16배 폭증).

    ❌ 이 방법도 실패했다 -> `broad_unimodal` 기본값 False. 측정(s4, thr 0.70/0.70):

        alpha   | OFF   0.999  0.98   0.92   0.85   0.70
        고립@10 | 97.1  68.0   79.9   82.5   83.5   84.8   (%)
        false   | 0.100 0.000  0.000  0.000  0.000  0.000

    false는 0이 되지만 **어떤 완화 수준에서도 recall이 12%p 이상 무너진다.**
    원인: ±0.5·FWHM 창 안에 **강한 좁은 peak**이 들어오면 그것이 최댓값을 차지해,
    멀쩡한 넓은 밴드 검출까지 기각된다(평활화해도 SNR 300짜리 좁은 peak은 살아남는다).
    => 어깨/중심 구분은 사후 필터로 풀 문제가 아니라 라벨 단계에서 풀어야 한다(구간 라벨).
    """
    keep = []
    for i in idx:
        is_broad = heat_broad[i] > heat[i] and _voigt_fwhm_cm(gam[i]) > BROAD_FWHM_CM
        if not is_broad:
            keep.append(i); continue
        fw = _voigt_fwhm_cm(gam[i])
        ys = gaussian_filter1d(y_sig, max(fw / 4.0 / dx, 2.0))
        w = max(int(round(shoulder_frac * fw / dx)), 2)
        lo, hi = max(0, i - w), min(len(ys), i + w + 1)
        if ys[i] >= alpha * max(ys[lo:hi].max(), 1e-12):
            keep.append(i)
    return np.array(keep, dtype=int)


def _centroid_centers(x, y_sig, C, G, frac=0.75, max_shift=2.0):
    """검출 주변 ±frac·FWHM 창의 1차 모멘트(무게중심)로 중심을 재확정한다.

    약한 peak에서 argmax 스냅은 노이즈 봉우리를 따라가지만, 무게중심은 창 안의 모든 점을
    쓰므로 훨씬 안정적이다. 측정(합성, 고립 peak):
        SNR 3~10   argmax 0.641 -> 무게중심 0.360 cm-1   (국소 Voigt 피팅 0.404보다도 정확)
        비용        +0.29 ms/스펙트럼 (현행 10.5ms 대비 2.8%. 국소 피팅은 +15.3ms)
    창을 좁게(±0.75·FWHM) 두어 이웃 peak에 끌리지 않게 한다.
    """
    dx = float(np.median(np.abs(np.diff(x))))
    out = []
    for c, g in zip(C, G):
        # ⚠️ 창 폭은 반드시 제한한다. 예측 gamma(최대 45)를 그대로 쓰면 창이 ±68cm-1까지
        # 벌어져 이웃 peak에 끌려간다(실제로 Stage 1 recall 97.1->87.1%, false 0.1->0.9로 붕괴).
        fw = min(voigt_fwhm(M.INSTRUMENT_GAUSS_FWHM, 2.0 * float(g)), 2.0 * M.INSTRUMENT_GAUSS_FWHM)
        w = max(int(round(frac * fw / dx)), 3)
        j = int(np.argmin(np.abs(x - c)))
        lo, hi = max(0, j - w), min(len(x), j + w + 1)
        xw, yw = x[lo:hi], y_sig[lo:hi]
        wt = np.clip(yw - 0.5 * (yw[0] + yw[-1]), 0, None)   # 창 양끝 기준 배경 제거
        cc = float(np.sum(xw * wt) / wt.sum()) if wt.sum() > 0 else float(c)
        # 이동량 제한: 약한 peak의 정당한 위치 보정은 1cm-1 미만이다. 크게 움직였다면
        # 창이 이웃에 오염된 것이므로 원래 위치를 유지한다(제한 없으면 검출이 매칭
        # 허용오차 밖으로 나가 Stage 1이 후퇴: recall 97.1->96.5%, false 0.10->0.15).
        out.append(cc if abs(cc - c) <= max_shift else float(c))
    return np.array(out)


def _min_sep_for_snr(snr):
    """그 SNR에서 고전 최소자승이 실제로 100% 분리해낸 최소 간격 (측정표).

        SNR  30 : 12cm-1 미만 분리 불가
        SNR  73 : 간격 8 이상 100%
        SNR 161 : 간격 6 이상 100%
        SNR 306 : 간격 4 이상 87%, 576에서 100%
    """
    if snr >= 306:
        return 4.0
    if snr >= 161:
        return 6.0
    if snr >= 73:
        return 8.0
    return np.inf


def split_strong_clusters(x, y_fit, C, G, noise, min_snr=73.0, win_fwhm=2.5):
    """고SNR 검출에 한해 국소 Voigt model-order 적합으로 doublet 분할을 재확인한다.

    왜 고SNR에만: ML은 간격 12cm-1(1.5*PSF) 아래를 SNR과 무관하게 0% 분리하는 반면,
    고전 최소자승은 **충분한 SNR에서만** 그 아래를 푼다(위 표). 낮은 SNR에서는 고전이
    오히려 ML보다 못하고 과분할만 만든다(일반 시험에서 가짜 22~25개/3스펙트럼).
    => 각자 이기는 영역에서만 쓴다. 비용도 강한 클러스터 2~3개에만 붙어 작다.
    """
    if len(C) == 0:
        return C, G
    dx = float(np.median(np.abs(np.diff(x))))
    sig_g = M.INSTRUMENT_GAUSS_FWHM / _FWHM
    C = np.asarray(C, float); G = np.asarray(G, float)
    outC, outG = [], []
    for k, (c, g) in enumerate(zip(C, G)):
        fw = _voigt_fwhm_cm(g)
        j = int(np.argmin(np.abs(x - c)))
        w = max(int(round(win_fwhm * fw / dx)), 6)
        lo, hi = max(0, j - w), min(len(x), j + w + 1)
        # ⚠️ 창 안에 다른 검출이 있으면 건드리지 않는다. 이미 분리된 doublet의 두 검출을
        # 각각 처리하면 서로를 다시 잡아 과분할이 된다(간격 12에서 92% -> 0%로 붕괴).
        if len(C) > 1:
            other = np.min(np.abs(np.delete(C, k) - c))
            if other <= win_fwhm * fw:
                outC.append(c); outG.append(g); continue
        h_loc = float(np.max(y_fit[lo:hi]))
        snr = h_loc / max(noise, 1e-12)
        need = _min_sep_for_snr(snr)
        if snr < min_snr or not np.isfinite(need):
            outC.append(c); outG.append(g); continue
        try:
            a2, c2, g2 = M._fit_cluster_ms(
                x[lo:hi], y_fit[lo:hi], [c], [h_loc], [g], sig_g,
                1.0, 45.0, noise)
        except Exception:
            outC.append(c); outG.append(g); continue
        # 분할은 '그 SNR에서 고전이 실제로 성공한 간격' 이상일 때만 채택
        if len(c2) >= 2 and np.min(np.diff(np.sort(c2))) >= need:
            outC += list(c2); outG += list(np.clip(g2, 1.0, 45.0))
        else:
            outC.append(c); outG.append(g)
    o = np.argsort(outC)
    return np.array(outC)[o], np.array(outG)[o]


def _voigt_fwhm_cm(gamma_l):
    """예측 gamma_L -> 측정 Voigt FWHM (장비 Gaussian 포함)."""
    return voigt_fwhm(M.INSTRUMENT_GAUSS_FWHM, 2.0 * float(gamma_l))


def _refine_centers(x, y_sig, idx, search_cm, smooth_px=None):
    """검출 위치를 '실제 신호'의 국소 최대점으로 스냅 + 포물선 보간(subpixel).
    heatmap은 강한 peak에서 중심이 파일 수 있으므로(donut), 위치는 데이터로 확정한다.

    search_cm은 스칼라 또는 idx와 같은 길이의 배열(검출마다 다른 탐색폭).
    넓은 밴드는 어깨에 검출이 찍히기 쉬우므로 폭에 비례하는 넓은 창이 필요하고,
    그때는 노이즈 봉우리로 튀지 않도록 smooth_px로 신호를 먼저 매끄럽게 한다.
    """
    dx = float(np.median(np.abs(np.diff(x))))
    sc = np.broadcast_to(np.asarray(search_cm, float), (len(idx),))
    sm = np.broadcast_to(np.asarray(0.0 if smooth_px is None else smooth_px, float), (len(idx),))
    out = []
    for i, s_cm, s_px in zip(idx, sc, sm):
        y_use = gaussian_filter1d(y_sig, s_px) if s_px > 0.5 else y_sig
        w = max(int(round(s_cm / dx)), 2)
        lo, hi = max(0, i - w), min(len(y_use), i + w + 1)
        j = lo + int(np.argmax(y_use[lo:hi]))
        if 0 < j < len(y_use) - 1:
            y0, y1, y2 = y_use[j - 1], y_use[j], y_use[j + 1]
            den = y0 - 2 * y1 + y2
            d = (y0 - y2) / (2 * den) if den != 0 else 0.0
            d = float(np.clip(d, -1, 1))
        else:
            d = 0.0
        out.append(x[j] + d * dx)
    return np.array(out)


def _decode(x, heat, amp, gam, noise, thr=0.3, min_sep_frac=0.9, y_sig=None,
            mirror_assist=False, thr_low=0.45,
            width_adaptive=True, g_ref=8.0, w_alpha=0.6, thr_floor=0.55,
            refine_frac=0.25, heat_broad=None, thr_broad=None, broad_unimodal=False,
            shoulder_frac=0.5, shoulder_alpha=0.92, broad_mode="peak", centroid_snr=10.0,
            y_fit=None, split_snr=None):
    """
    검출 최소 간격을 '장비 PSF'로 강제한다(min_sep_frac * INSTRUMENT_GAUSS_FWHM).
    PSF보다 가까운 두 검출은 물리적으로 분리 불가 -> 하나로 병합.
    y_sig가 주어지면 중심 위치를 실제 신호로 재확정(위치 정확도 확보).
    """
    dx = float(np.median(np.abs(np.diff(x))))
    min_dist_px = max(int(round(min_sep_frac * M.INSTRUMENT_GAUSS_FWHM / dx)), 3)
    # 폭 의존 임계: 넓은 peak은 heatmap이 본질적으로 퍼져 확신도가 낮게 나온다.
    # 모델이 예측한 폭(gam)에 따라 임계를 낮춰 넓은 밴드를 회수한다(좁은 peak 임계는 그대로).
    if width_adaptive:
        ratio = np.clip(g_ref / np.maximum(gam, g_ref), 0.0, 1.0) ** w_alpha
        thr_arr = np.maximum(thr * ratio, thr_floor)
    else:
        thr_arr = thr
    idx, _ = find_peaks(heat, height=thr_arr, distance=min_dist_px)
    # 넓은 밴드 채널: 중심이 완만하므로 최소간격을 넓게(2*PSF) 잡고 좁은 채널과 합집합.
    conf = heat
    if heat_broad is not None:
        # 넓은 채널 디코딩은 라벨 방식과 짝이 맞아야 한다.
        #   "peak"    : Gaussian splat 라벨용 (s4)
        #   "segment" : 구간 라벨용 (s5) — 실패했으므로 기본 아님. 아래 주석 참조.
        tb = thr if thr_broad is None else thr_broad
        if broad_mode == "segment":
            idx_b = _broad_segments(heat_broad, tb,
                                    min_len_px=max(int(round(0.5 * BROAD_FWHM_CM / dx)), 4))
        else:
            idx_b, _ = find_peaks(heat_broad, height=tb,
                                  distance=max(int(round(2 * M.INSTRUMENT_GAUSS_FWHM / dx)), 3))
        if len(idx_b):
            idx = np.union1d(idx, idx_b)
        conf = np.maximum(heat, heat_broad)
    if len(idx) == 0:
        return np.array([]), np.array([]), np.array([])
    if heat_broad is not None and broad_unimodal and y_sig is not None and len(idx):
        idx = _reject_shoulders(x, y_sig, heat, heat_broad, gam, idx, dx,
                                shoulder_frac=shoulder_frac, alpha=shoulder_alpha)
        if len(idx) == 0:
            return np.array([]), np.array([]), np.array([])
    if mirror_assist:
        extra = _mirror_assist(x, heat, idx, thr_low, min_dist_px)
        if len(extra):
            idx = np.sort(np.concatenate([idx, extra]))
    if y_sig is not None:
        # 좁은 peak: 탐색폭을 좁게(0.25*PSF=2cm-1). 이전 값 1.0*PSF(=8)는 중심을 매칭
        # 허용오차만큼 통째로 옮길 수 있어, 노이즈 봉우리로 스냅된 검출이 진짜 peak에서
        # 이탈했다. 측정: 8.0 -> 2.0으로 좁히면 위치오차는 0.29cm-1로 동일한데 가짜가
        # 0.525 -> 0.025개/spec (21배 감소), recall@SNR>=10은 77.9 -> 83.4%.
        # 넓은 밴드 검출에만 폭에 비례하는 넓은 탐색창(0.6*FWHM)을 주는 안을 시도했으나
        # **역효과**였다: false 0.100 -> 1.633, 고립 recall 97.1 -> 84.6%.
        # 어깨 검출이 중심으로 끌려오는 게 아니라, 멀쩡한 검출이 창 안의 다른 봉우리로
        # 밀려났다. 위의 refine_frac 축소(8->2)와 같은 교훈 — 탐색창은 넓히면 안 된다.
        C = _refine_centers(x, y_sig, idx, search_cm=refine_frac * M.INSTRUMENT_GAUSS_FWHM)
        # 재확정 후 PSF보다 가까워진 항목은 중복이므로 하나만 남긴다
        keep = [0]
        for k in range(1, len(C)):
            if abs(C[k] - C[keep[-1]]) >= min_sep_frac * M.INSTRUMENT_GAUSS_FWHM:
                keep.append(k)
            elif conf[idx[k]] > conf[idx[keep[-1]]]:
                keep[-1] = k
        keep = np.array(keep)
        C, idx = C[keep], idx[keep]
    else:
        C = x[idx]
    h = K_NOISE * noise * np.sinh(amp[idx])   # asinh 역변환 -> 실제 높이
    g = np.clip(gam[idx], 1.0, 45.0)
    if split_snr is not None and y_fit is not None and len(C):
        # 하이브리드: 고SNR 클러스터만 고전 model-order 적합으로 doublet 재확인
        C2, g2 = split_strong_clusters(x, y_fit, C, g, noise, min_snr=split_snr)
        if len(C2) != len(C):
            h = np.interp(C2, C, h)           # 분할된 성분의 높이는 뒤에서 면적 재적합으로 갱신
        C, g = C2, g2
    if y_sig is not None and centroid_snr > 0 and len(C):
        # 약한 peak만 무게중심으로 교체. 강한 peak은 argmax 스냅이 근소하게 더 정확하다
        # (SNR>=100에서 0.248 vs 0.272).
        # 넓은 검출은 제외 — 중심이 물리적으로 미정의이고 창도 커져 위험하다.
        fwhm_pred = np.array([_voigt_fwhm_cm(gi) for gi in g])
        weak = ((h / max(noise, 1e-12)) < centroid_snr) & (fwhm_pred <= BROAD_FWHM_CM)
        if np.any(weak):
            # 무게중심은 '배경이 제거된' 신호에서 계산해야 한다. 고역통과 envelope
            # (gaussian2-gaussian150)은 peak 모양을 왜곡해 개선이 사라진다(0.64->0.63).
            C = C.copy()
            C[weak] = _centroid_centers(x, y_sig if y_fit is None else y_fit, C[weak], g[weak])
    v0 = np.array([voigt_profile(0.0, SIGMA_G, gi) for gi in g])
    A = h / np.clip(v0, 1e-12, None)          # 면적
    return A, C, g


def _mirror_assist(x, heat, idx_hi, thr_low, min_dist_px, tol=6.0):
    """
    Stokes/anti-Stokes 거울 대칭을 '보강 증거'로 사용해 작은 peak을 회수한다.
      - 진짜 포논 모드는 +v/-v 양쪽에 반드시 쌍으로 나타난다. 노이즈는 짝이 없다.
      - 따라서 낮은 확신도(thr_low~thr) 후보라도 '거울 짝'이 있으면 채택.
      - 짝이 없으면 버린다 => 오검출을 늘리지 않음.
    Stokes-only 데이터에서는 짝 자체가 없으므로 아무것도 추가되지 않는다(무해).
    반환: 추가로 채택할 인덱스 배열.
    """
    idx_lo, _ = find_peaks(heat, height=thr_low, distance=min_dist_px)
    cand = np.setdiff1d(idx_lo, idx_hi)
    if len(cand) == 0 or len(idx_hi) < 2:
        return np.array([], dtype=int)
    hi_c = x[idx_hi]
    # 파수축 zero-point 오프셋을 강한 쌍에서 추정 (S + A = 2*offset)
    offs = [(a + b) / 2.0 for a in hi_c[hi_c > 50] for b in hi_c[hi_c < -50]
            if abs(a + b) < 2 * 15.0]
    off = float(np.median(offs)) if offs else 0.0
    allc = np.concatenate([hi_c, x[cand]])
    keep = []
    for k, ci in zip(cand, x[cand]):
        mirror = 2 * off - ci                      # 거울 위치
        if np.min(np.abs(allc - mirror)) <= tol:   # 짝이 있으면 채택
            keep.append(k)
    return np.array(keep, dtype=int)


def _tie_mirror_widths(C, G, tol=8.0):
    """
    Stokes/anti-Stokes 짝은 '같은 포논'이므로 고유 선폭이 동일해야 한다.
    짝을 찾아 폭을 공유(가중평균)시키면 면적비 편향이 줄어 온도 산출이 안정된다.
    """
    C = np.asarray(C, float); G = np.asarray(G, float).copy()
    S = np.where(C > 50)[0]; A = np.where(C < -50)[0]
    if len(S) == 0 or len(A) == 0:
        return G
    offs = [(C[i] + C[j]) / 2.0 for i in S for j in A if abs(C[i] + C[j]) < 2 * 15.0]
    off = float(np.median(offs)) if offs else 0.0
    used = set()
    for i in S:
        mirror = 2 * off - C[i]
        cand = [j for j in A if j not in used and abs(C[j] - mirror) <= tol]
        if not cand:
            continue
        j = min(cand, key=lambda k: abs(C[k] - mirror))
        used.add(j)
        g = 0.5 * (G[i] + G[j])          # 공통 폭
        G[i] = G[j] = g
    return G


def _bg_basis(x, knot_cm):
    """간격 knot_cm 의 삼각(hat) 기저. 국소적이고 매끄러운 배경 표현."""
    k = np.arange(x.min(), x.max() + knot_cm, knot_cm)
    return np.clip(1.0 - np.abs(x[:, None] - k[None, :]) / knot_cm, 0, None)


def refine_amplitudes(x, y_meas, C, G, inst_g=None, nonneg=True, knot_cm=150.0):
    """
    면적(진폭)을 모델 예측이 아니라 '측정 데이터'에서 직접 재추정한다.
    ML은 위치·폭만 제공하고, 각 성분의 면적은 측정 스펙트럼에 대한 최소자승 투영으로 구한다.
    => Raman thermography처럼 면적비 정확도가 중요한 용도에서 편향을 크게 줄인다.

    **배경을 미리 빼지 않고 면적과 '동시에' 푼다** (knot_cm > 0).
    이전에는 arpls로 배경을 먼저 제거한 뒤 NNLS를 돌렸는데, 그러면 배경 추정 오차가
    그대로 면적으로 새어든다. 오라클 측정(정답 위치·폭, 고립·SNR>=10):

        arpls 후 NNLS          0.0397   <- 이것이 Stage 3의 병목이었다
        arpls 후 동시적합(300)  0.0221
        **원신호 동시적합(300)  0.0124**  (목표 0.03의 절반, 3.2배 개선)

    knot 간격은 peak 폭(최대 ~90cm-1)보다 넓게 두어 배경항이 peak을 흡수하지 않게 한다.
    end-to-end 측정(ML 검출 포함, s7)에서 150이 300보다 확실히 낫다:
        면적비  300: 0.0613 -> 150: 0.0577
        S/AS    300: 0.0311 -> 150: **0.0144**,  온도 12.7K -> **5.6K**
    150보다 더 좁히면 배경항이 넓은 밴드를 흡수할 위험이 커지므로 여기서 멈춘다.
    """
    from scipy.optimize import nnls, lsq_linear
    inst_g = M.INSTRUMENT_GAUSS_FWHM if inst_g is None else inst_g
    sig = inst_g / _FWHM
    if len(C) == 0:
        return np.array([])
    # 설계행렬: 각 성분의 '측정 형상'(장비 포함 Voigt), 면적 1로 정규화
    B = np.stack([voigt_profile(x - c, sig, max(g, 1e-9)) for c, g in zip(C, G)], axis=1)
    if knot_cm and knot_cm > 0:
        Bg = _bg_basis(x, knot_cm)
        D = np.hstack([B, Bg])
        lo = np.concatenate([np.zeros(B.shape[1]), np.full(Bg.shape[1], -np.inf)])
        r = lsq_linear(D, y_meas, bounds=(lo, np.full(D.shape[1], np.inf)),
                       max_iter=200, tol=1e-8)
        return r.x[:B.shape[1]]
    if nonneg:
        A, _ = nnls(B, np.clip(y_meas, 0, None))
    else:
        A, *_ = np.linalg.lstsq(B, y_meas, rcond=None)
    return A


def predict_peaks(model, device, x, y, thr=DEFAULT_THR, mirror_assist=True, thr_low=0.45,
                  thr_broad=None, split_snr=None, fit_amplitudes=True,
                  tie_mirror_widths=True, grid_mode="auto", use_arpls=True):
    """PeakNet의 유일한 production 추론 경로.

    API·평가·그림 스크립트가 모두 이 함수를 호출해야 전처리/디코딩/면적 적합이
    서로 달라지는 회귀를 막을 수 있다. 네트워크는 학습 물리 격자에서 실행하고,
    면적 적합과 최종 렌더링은 정렬된 원자료 격자에서 수행한다.
    """
    q = prepare_spectrum(x, y, grid_mode=grid_mode)
    xm, ym = q["x_model"], q["y_model"]
    noise = M._est_noise_robust(ym)
    L = len(ym)
    yp = np.pad(_asinh_in(ym, noise), (0, (-L) % 8), mode="edge")
    with torch.no_grad():
        heat_t, amp_t, gam_t = model(torch.tensor(yp)[None, None].to(device))
    hb = model._heat_broad[0, :L].cpu().numpy() if model.broad_head else None
    heat = heat_t[0, :L].cpu().numpy()
    amp = amp_t[0, :L].cpu().numpy()
    gam = gam_t[0, :L].cpu().numpy()

    # 위치 재확정은 production과 동일하게 두 신호를 구분해 쓴다.
    envelope_model = np.clip(
        gaussian_filter1d(ym, 2) - gaussian_filter1d(ym, 150), 0, None)
    y_fit_model = (np.clip(ym - M.arpls_baseline(ym, lam=1e5), 0, None)
                   if use_arpls else None)
    A, C, G = _decode(
        xm, heat, amp, gam, noise, thr=thr, y_sig=envelope_model,
        mirror_assist=mirror_assist, thr_low=thr_low, heat_broad=hb,
        thr_broad=thr_broad, y_fit=y_fit_model, split_snr=split_snr)

    # 보고되는 면적은 보간된 신호가 아니라 사용자가 준 원자료에서 다시 적합한다.
    if len(C):
        if tie_mirror_widths:
            G = _tie_mirror_widths(C, G)
        if fit_amplitudes:
            A_fit = refine_amplitudes(q["x"], q["y"], C, G)
            if np.any(A_fit > 0):
                A = A_fit
    conf_map = np.maximum(heat, hb if hb is not None else heat)
    confidence = np.interp(C, xm, conf_map) if len(C) else np.zeros(0)
    # 렌더 안전상한에는 같은 arPLS 결과를 원격자에 보간해 재사용한다.
    # 실측 비등간격 입력에서 arPLS를 두 번 풀던 비용을 없앤다.
    y_fit = (np.interp(q["x"], xm, y_fit_model)
             if use_arpls else np.clip(q["y"], 0, None))
    return dict(A=np.asarray(A), C=np.asarray(C), G=np.asarray(G),
                confidence=np.asarray(confidence), noise=float(noise),
                heat=heat, heat_broad=hb, envelope=y_fit, grid=q)


def make_ml_enhance(model, device=None, thr=DEFAULT_THR, remove_frac=1.0, max_amp=4.0,
                    mirror_assist=True, thr_low=0.45, fit_amplitudes=True,
                    tie_mirror_widths=True, thr_broad=None, grid_mode="auto"):
    """최종 s7 production 모델의 재구성 함수. 기본 검출 임계는 0.70."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    def enhance(x, y):
        r = predict_peaks(
            model, device, x, y, thr=thr, mirror_assist=mirror_assist,
            thr_low=thr_low, thr_broad=thr_broad, fit_amplitudes=fit_amplitudes,
            tie_mirror_widths=tie_mirror_widths, grid_mode=grid_mode)
        return M.render_intrinsic(r["grid"]["x"], r["A"], r["C"], r["G"],
                                  r["envelope"], r["noise"],
                                  remove_frac=remove_frac, max_amp=max_amp)

    return enhance


def load_model(ckpt="raman_peaknet.pth", device=None):
    """head 채널 수로 구/신 체크포인트를 자동 판별 (3=넓은채널 없음, 4=있음)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model = PeakNet1D(broad_head=(state["head.weight"].shape[0] == 4)).to(device)
    model.load_state_dict(state)
    return model.eval()


# ======================================================================
# 평가: ML vs 고전 (동일 하네스 + 추론 시간)
# ======================================================================
def evaluate(model, n=40, seed=123, device=None):
    from metrics import evaluate as score
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ml = make_ml_enhance(model, device)
    rng = np.random.default_rng(seed)
    cols = ["recall_all", "recall_small", "merge_count", "doublet_resolved_frac",
            "spurious_maxima_bg", "oversplit_rate", "ratio_logerr", "fwhm_ratio_median"]
    agg = {"ML": {c: [] for c in cols}, "classical": {c: [] for c in cols}}
    t_ml = t_cl = 0.0
    for _ in range(n):
        s = generate_sample(rng=rng)
        t = time.perf_counter(); y_ml = ml(s.x, s.y_noisy); t_ml += time.perf_counter() - t
        t = time.perf_counter(); y_cl = M.m_fit_resynth_voigt(s.x, s.y_noisy); t_cl += time.perf_counter() - t
        for name, yo in [("ML", y_ml), ("classical", y_cl)]:
            r = score(s, yo, target="sharp")
            for c in cols:
                agg[name][c].append(r[c])
    print(f"\n=== ML vs 고전 (N={n}, target=sharp) ===")
    print(f"{'metric':>22}  {'ML':>10}  {'classical':>10}")
    for c in cols:
        print(f"{c:>22}  {np.nanmean(agg['ML'][c]):10.3f}  {np.nanmean(agg['classical'][c]):10.3f}")
    print(f"\n추론 시간/스펙트럼 :  ML {t_ml/n*1000:6.2f} ms   고전 {t_cl/n*1000:6.2f} ms   "
          f"(가속 {t_cl/max(t_ml,1e-9):.0f}x)")


if __name__ == "__main__":
    import sys
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if "--eval-only" in sys.argv:
        model = load_model(device=dev)
    elif "--flat" in sys.argv:
        model = train(epochs=14, device=dev)
    else:
        model = train_curriculum(device=dev)     # 기본: 커리큘럼
    evaluate(model, device=dev)
