"""
(방법 출력, 정답 Sample) -> 정량 지표 딕셔너리.

각 지표는 5대 문제에 직결된다:
  false_peak_rate      : 정답에 없는 출력 peak 수 / 스펙트럼            -> 문제1 (없는 peak 생성)
  recall_all/small     : 정답 peak을 찾아낸 비율 (전체 / 작은 peak)     -> 문제2 (작은 peak 소실)
  oversplit_rate       : 정답 peak 1개가 출력에서 2개+로 갈라진 비율    -> 문제3 (peak 분할)
  ratio_logerr         : median|log(비율_out/비율_gt)|  (scale 불변)     -> 문제4 (세기비 왜곡)
  fwhm_ratio_median    : 매칭 peak의 FWHM_out/FWHM_gt 중앙값            -> 해상도(작을수록 sharp) / 과샤프닝 감시
  bg_rmse / snr_out    : background 잔여 노이즈 / 출력 SNR              -> 노이즈 저감
  edge_false_peaks     : notch edge 영역에서 생긴 가짜 peak 수          -> 문제5 (edge 잔존)
  pos_err_median       : 매칭 peak 위치오차 중앙값 (cm-1)

기본적으로 'y_clean_broad'(denoise/baseline 목표)를 기준으로 채점한다.
resolution 방법을 채점할 땐 target="sharp" 로 호출.
"""
from __future__ import annotations
from collections import Counter
import numpy as np
from scipy.signal import find_peaks, peak_widths


def _dx(x):
    return float(np.median(np.abs(np.diff(x))))


def detect_peaks(x, y, noise_sigma, k_prom=5.0, min_fwhm_cm=4.0):
    """출력에서 peak을 검출. noise 기반 prominence로 가짜 검출을 억제."""
    dx = _dx(x)
    prominence = max(k_prom * noise_sigma, 1e-9)
    min_dist = max(int(round(min_fwhm_cm / dx)), 1)
    idx, props = find_peaks(y, prominence=prominence, distance=min_dist)
    if len(idx) == 0:
        return np.array([], dtype=int), np.array([]), np.array([])
    # FWHM (cm-1)
    w = peak_widths(y, idx, rel_height=0.5)[0] * dx
    return idx, y[idx], w


def _gt_peak_arrays(sample, target):
    centers = np.array([p.center for p in sample.peaks])
    if target == "sharp":
        heights = np.array([_height_at(sample.x, sample.y_clean_sharp, c) for c in centers])
        fwhms = np.array([p.fwhm_true for p in sample.peaks])
    else:
        heights = np.array([p.height for p in sample.peaks])
        fwhms = np.array([p.fwhm_meas for p in sample.peaks])
    return centers, heights, fwhms


def _height_at(x, y, center):
    i = int(np.argmin(np.abs(x - center)))
    lo, hi = max(0, i - 2), min(len(y), i + 3)
    return float(y[lo:hi].max())


def evaluate(sample, y_out, target="broad", match_tol_cm=8.0,
             small_quantile=0.33, k_prom=5.0):
    """
    sample : synth.Sample (정답)
    y_out  : 방법의 출력 (sample.x 와 동일 길이)
    target : "broad"(denoise/baseline) 또는 "sharp"(resolution)
    """
    x = sample.x
    gt_c, gt_h, gt_w = _gt_peak_arrays(sample, target)
    # 검출 임계 이상인 '검출 가능한' 정답 peak만 대상으로 recall 계산
    noise = max(sample.noise_sigma, 1e-9)
    detectable = gt_h > (k_prom * noise)

    det_idx, det_h, det_w = detect_peaks(x, y_out, noise, k_prom=k_prom)
    det_c = x[det_idx] if len(det_idx) else np.array([])

    # ---- 매칭: 각 정답 peak에 가장 가까운(위치) 출력 peak ----
    matched_out = np.zeros(len(det_c), dtype=bool)
    gt_matched = np.zeros(len(gt_c), dtype=bool)
    gt_to_out = {}
    for gi, c in enumerate(gt_c):
        if len(det_c) == 0:
            break
        d = np.abs(det_c - c)
        j = int(np.argmin(d))
        if d[j] <= match_tol_cm:
            gt_matched[gi] = True
            matched_out[j] = True
            gt_to_out[gi] = j

    # 문제3: 정답 peak 1개 주변(±match_tol) 출력 peak이 2개 이상이면 split
    oversplit = 0
    for gi, c in enumerate(gt_c):
        if len(det_c) == 0:
            break
        n_near = int(np.sum(np.abs(det_c - c) <= match_tol_cm))
        if detectable[gi] and n_near >= 2:
            oversplit += 1

    # ---- recall (문제2) ----
    n_det_gt = int(detectable.sum())
    recall_all = float(gt_matched[detectable].mean()) if n_det_gt else np.nan
    # 작은 peak recall
    if n_det_gt:
        thr = np.quantile(gt_h[detectable], small_quantile)
        small = detectable & (gt_h <= thr)
        recall_small = float(gt_matched[small].mean()) if small.sum() else np.nan
    else:
        recall_small = np.nan

    # ---- false peaks (문제1) ----
    false_mask = ~matched_out
    n_false = int(false_mask.sum())
    false_peak_rate = n_false  # per spectrum

    # 문제5: edge 영역 가짜 peak
    edge_false = 0
    if len(det_c):
        edge_at_det = sample.notch_edge_mask[det_idx]
        edge_false = int(np.sum(false_mask & edge_at_det))

    # ---- 세기비 (문제4): scale 불변 ----
    ratio_logerr = np.nan
    if len(gt_to_out) >= 2:
        gis = np.array(sorted(gt_to_out.keys()))
        hs_gt = gt_h[gis]
        hs_out = det_h[[gt_to_out[g] for g in gis]]
        good = (hs_gt > 0) & (hs_out > 0)
        gis, hs_gt, hs_out = gis[good], hs_gt[good], hs_out[good]
        if len(gis) >= 2:
            logerrs = []
            for a in range(len(gis)):
                for b in range(a + 1, len(gis)):
                    r_gt = hs_gt[a] / hs_gt[b]
                    r_out = hs_out[a] / hs_out[b]
                    logerrs.append(abs(np.log(r_out / r_gt)))
            ratio_logerr = float(np.median(logerrs))

    # ---- FWHM 비 (해상도) ----
    fwhm_ratio_median = np.nan
    pos_err_median = np.nan
    if len(gt_to_out):
        gis = np.array(sorted(gt_to_out.keys()))
        outj = np.array([gt_to_out[g] for g in gis])
        ratios = det_w[outj] / np.clip(gt_w[gis], 1e-9, None)
        fwhm_ratio_median = float(np.median(ratios))
        pos_err_median = float(np.median(np.abs(det_c[outj] - gt_c[gis])))

    # ---- 노이즈 / SNR ----
    ref = sample.y_clean_sharp if target == "sharp" else sample.y_clean_broad
    # background = 정답 신호가 사실상 0인 곳
    bg = ref < (0.02 * ref.max() if ref.max() > 0 else 1)
    bg_rmse = float(np.sqrt(np.mean((y_out[bg] - ref[bg]) ** 2))) if bg.any() else np.nan
    peak_ref = ref.max() if ref.max() > 0 else 1.0
    snr_out = float(peak_ref / bg_rmse) if bg_rmse and bg_rmse > 0 else np.nan
    # 입력 대비 개선을 위해 입력 SNR도
    bg_rmse_in = float(np.sqrt(np.mean((sample.y_noisy[bg] - ref[bg]) ** 2))) if bg.any() else np.nan
    snr_in = float(peak_ref / bg_rmse_in) if bg_rmse_in and bg_rmse_in > 0 else np.nan

    # ---- 전체 신호 충실도 ----
    peak_region = ~bg
    rmse_peak = float(np.sqrt(np.mean((y_out[peak_region] - ref[peak_region]) ** 2))) if peak_region.any() else np.nan

    # ---- 병합(under-segmentation) & doublet 분리 = 진짜 '해상도' ----
    # fwhm_ratio는 살아남은 peak의 '폭'만 재므로 병합에 속는다. 이걸 직접 잰다.
    det_gt = [gi for gi in gt_to_out if detectable[gi]]
    absorb = Counter(gt_to_out[gi] for gi in det_gt)
    # 한 출력 peak이 여러 detectable GT를 흡수 = 병합. 초과분을 센다.
    merge_count = int(sum(c - 1 for c in absorb.values() if c >= 2))
    count_error = len(det_c) - n_det_gt   # 음수면 과소검출(peak을 잃음)

    # 가까운 detectable GT 쌍이 출력에서 '서로 다른' peak으로 분리됐는가
    order2 = np.argsort(gt_c)
    close_pairs = resolved_pairs = 0
    for ii in range(len(order2) - 1):
        a, b = int(order2[ii]), int(order2[ii + 1])
        if not (detectable[a] and detectable[b]):
            continue
        sep = abs(gt_c[b] - gt_c[a])
        avg_w = 0.5 * (gt_w[a] + gt_w[b])
        if 0 < sep < 3.0 * max(avg_w, 1e-9):      # 분리를 시도할 만큼 가까운 쌍
            close_pairs += 1
            if a in gt_to_out and b in gt_to_out and gt_to_out[a] != gt_to_out[b]:
                resolved_pairs += 1
    doublet_resolved_frac = (resolved_pairs / close_pairs) if close_pairs else np.nan

    # ---- 저임계(2σ) 진단: '사람 눈에 보이는' 작은 잡티/갈라짐 포착 ----
    # 5σ 메인 검출로는 놓치는, 검출임계 아래의 작은 봉우리들을 센다.
    lt_prom = max(2.0 * noise, 1e-9)
    lt_dist = max(int(round(4.0 / _dx(x))), 1)
    lt_idx, _ = find_peaks(y_out, prominence=lt_prom, distance=lt_dist)
    if len(lt_idx):
        in_bg = bg[lt_idx]
        # 배경(정답=0)에서 튀어나온 작은 봉우리 = 노이즈가 작은 peak이 된 것 (문제1의 저임계판)
        spurious_maxima_bg = int(in_bg.sum())
        # peak 영역의 국소최대 개수가 정답 peak 수를 초과 = 갈라짐/어깨 (문제3의 저임계판)
        extra_maxima_peak = max(int((~in_bg).sum()) - max(n_det_gt, 1), 0)
    else:
        spurious_maxima_bg = 0
        extra_maxima_peak = 0
    # 배경 거칠기: 검출과 무관하게 정답 평탄영역에서의 총변동(TV). 잡티가 있으면 커짐.
    bg_roughness = float(np.mean(np.abs(np.diff(y_out[bg])))) if bg.sum() > 1 else np.nan

    return {
        "n_gt": len(gt_c),
        "n_gt_detectable": n_det_gt,
        "n_out_peaks": len(det_c),
        "false_peak_rate": false_peak_rate,      # 문제1  (낮을수록 좋음)
        "edge_false_peaks": edge_false,          # 문제5  (낮을수록 좋음)
        "recall_all": recall_all,                # 문제2  (높을수록 좋음)
        "recall_small": recall_small,            # 문제2  (높을수록 좋음)
        "oversplit_rate": oversplit,             # 문제3  (낮을수록 좋음)
        "merge_count": merge_count,              # 병합(다수->1) 낮을수록 좋음 = 진짜 해상도
        "doublet_resolved_frac": doublet_resolved_frac,  # 가까운 쌍 분리율 (높을수록 좋음)
        "count_error": count_error,              # 검출 peak수 - 정답수 (음수=과소검출)
        "spurious_maxima_bg": spurious_maxima_bg,   # 문제1(저임계) 노이즈->작은 peak
        "extra_maxima_peak": extra_maxima_peak,     # 문제3(저임계) 갈라짐/어깨
        "bg_roughness": bg_roughness,               # 배경 거칠기 (검출무관)
        "ratio_logerr": ratio_logerr,            # 문제4  (낮을수록 좋음)
        "fwhm_ratio_median": fwhm_ratio_median,  # 해상도 (target=sharp일 때 1에 가까울수록 정확)
        "pos_err_median": pos_err_median,        # 위치정확 (낮을수록 좋음)
        "bg_rmse": bg_rmse,                      # 노이즈 (낮을수록 좋음)
        "snr_in": snr_in,
        "snr_out": snr_out,                      # 노이즈 (높을수록 좋음)
        "rmse_peak": rmse_peak,
    }
