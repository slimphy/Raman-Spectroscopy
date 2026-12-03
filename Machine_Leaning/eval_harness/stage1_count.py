"""
Stage 1: peak '개수' 정확도만 측정/개선.
게이트:
  - 합성: SNR>=K 인 '고립' peak의 recall >= 99%,  가짜 peak <= 0.01개/스펙트럼
  - 실측: 맵 평균으로 '실재하지 않음'이 확인된 검출 비율 <= 1%
SNR 기준을 10 -> 5 -> 3 으로 낮춰가며 한계를 찾는다.

사용: python eval_harness/stage1_count.py [ckpt] [thr]

게이트를 '고립'(이웃 GT가 2*PSF 밖) peak에 거는 이유: 장비 PSF(8cm-1)보다 가까운 blend를
쪼개는 것은 물리적으로 불가능하므로, 전체 기준 99%는 영구히 달성 불가다.
blend 분해는 Stage 1의 목표가 아니라 별도 관찰 지표(전체 recall)로 둔다.

── 지표 규약 (Stage 1은 '개수'만 본다. 위치 정확도는 Stage 2 소관) ──────────────
GT 단위 : 장비 분해능보다 가까운 성분은 물리적으로 분리 불가하므로 하나로 병합한다.
          병합거리 = _decode가 강제하는 최소 검출간격(0.9*PSF)과 동일 상수를 쓴다.
          단위의 높이는 '실제 관측 신호'(y_clean_broad)에서 읽는다 -> 투과율·blend 자동 반영.
매칭    : 그리디 1:1. 검출 하나가 GT 여럿을 동시에 만족시키지 못한다.
          tol = PSF. 개수 판정용이므로 위치는 넉넉히 본다.
false   : '어떤 GT peak(약한 것 포함)과도' 매칭되지 않는 검출 = 없는 것을 만들어낸 경우.
          blend를 정확히 둘로 쪼갠 것은 false가 아니라 oversplit으로 따로 센다.
hall    : peak이 0개인 순수 노이즈 스펙트럼에서 만들어낸 검출 수(할루시네이션 직접 측정).
검출경로: production(make_ml_enhance)과 동일한 detect()를 공유한다.
          (게이트가 production과 다른 envelope/노이즈 추정을 쓰면 다른 것을 재게 된다.)
"""
from __future__ import annotations
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

import ml_predictor as ML
import methods as M
from synth import generate_sample

PSF = M.INSTRUMENT_GAUSS_FWHM          # 8.0 cm-1
MERGE = 0.9 * PSF                      # _decode의 min_sep_frac(0.9)과 동일 = 7.2
TOL = PSF                              # 개수 매칭 허용오차
ISO = 2.0 * PSF                        # '고립' 판정: 이웃 단위가 이보다 멀면 고립


def detect(model, device, x, y, thr=ML.DEFAULT_THR, mirror=True, thr_broad=None, use_arpls=True,
           split_snr=None, grid_mode="auto"):
    """production(make_ml_enhance)과 동일한 검출 경로.
    thr_broad: 넓은 밴드 채널 전용 임계(None이면 thr과 동일)."""
    r = ML.predict_peaks(
        model, device, x, y, thr=thr, mirror_assist=mirror,
        thr_broad=thr_broad, split_snr=split_snr, fit_amplitudes=False,
        tie_mirror_widths=False, grid_mode=grid_mode, use_arpls=use_arpls)
    return r["C"], r["noise"]


def _cluster(v_sorted, gap, closed=False):
    """정렬된 1D 값을 인접 간격 기준으로 묶는다. closed=True면 gap '이하'까지 같은 그룹."""
    grp, cur = [], [v_sorted[0]]
    for v in v_sorted[1:]:
        if (v - cur[-1] <= gap) if closed else (v - cur[-1] < gap):
            cur.append(v)
        else:
            grp.append(cur); cur = [v]
    grp.append(cur)
    return grp


def gt_units(s, merge=MERGE):
    """분리 가능한 GT 단위: 중심, 관측높이, 구성성분 수."""
    c = np.array([p.center for p in s.peaks], float)
    if len(c) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0, int)
    grp = _cluster(np.sort(c), merge)
    cen, hei, nc = [], [], []
    for g in grp:
        m = (s.x >= g[0] - 2.0) & (s.x <= g[-1] + 2.0)
        if not m.any():
            continue
        j = int(np.argmax(s.y_clean_broad[m]))
        cen.append(float(s.x[m][j])); hei.append(float(s.y_clean_broad[m][j])); nc.append(len(g))
    return np.array(cen), np.array(hei), np.array(nc, int)


def match_1to1(gt, det, tol=TOL):
    """가까운 쌍부터 그리디 1:1 매칭. 반환: {gt_index: det_index}"""
    if len(gt) == 0 or len(det) == 0:
        return {}
    pairs = sorted((abs(g - d), i, j) for i, g in enumerate(gt) for j, d in enumerate(det)
                   if abs(g - d) <= tol)
    ug, ud, mp = set(), set(), {}
    for _, i, j in pairs:
        if i in ug or j in ud:
            continue
        ug.add(i); ud.add(j); mp[i] = j
    return mp


def eval_counting(model, device, n=60, thr=ML.DEFAULT_THR, snr_bins=(10, 5, 3), seed=777, mirror=True,
                  thr_broad=None):
    """SNR 구간별 recall(전체/고립) + 가짜 peak + oversplit + 할루시네이션."""
    rng = np.random.default_rng(seed)
    rec = {k: [0, 0] for k in snr_bins}
    rec_iso = {k: [0, 0] for k in snr_bins}
    fps, over, halls = [], [], []
    for _ in range(n):
        s = generate_sample(rng=rng, photon_scale=10 ** rng.uniform(2.7, 6.0),
                            read_noise=rng.uniform(1.0, 5.0), amp_hi=rng.uniform(0.0, 2.0))
        C, noise = detect(model, device, s.x, s.y_noisy, thr=thr, mirror=mirror,
                          thr_broad=thr_broad)
        cen, hei, _ = gt_units(s)
        snr = hei / max(noise, 1e-12)
        nn = np.full(len(cen), np.inf)
        if len(cen) > 1:
            d = np.diff(cen)
            nn[:-1] = np.minimum(nn[:-1], d); nn[1:] = np.minimum(nn[1:], d)
        for k in snr_bins:
            sel = snr >= k
            rec[k][1] += int(sel.sum()); rec[k][0] += len(match_1to1(cen[sel], C))
            si = sel & (nn > ISO)
            rec_iso[k][1] += int(si.sum()); rec_iso[k][0] += len(match_1to1(cen[si], C))
        # 가짜: 어떤 GT 성분(약한 것 포함)과도 tol 안에 없는 검출
        raw = np.array([p.center for p in s.peaks], float)
        if len(C):
            fps.append(int(sum(1 for c in C if len(raw) == 0 or np.min(np.abs(raw - c)) > TOL)))
            # oversplit: 한 GT 단위에 2개 이상 검출이 붙은 초과분
            mp = match_1to1(cen, C)
            near = sum(1 for c in C if len(cen) and np.min(np.abs(cen - c)) <= TOL)
            over.append(max(near - len(mp), 0))
        else:
            fps.append(0); over.append(0)
        # 할루시네이션: 신호를 뺀 순수 노이즈
        no = s.y_noisy - s.y_clean_broad
        Ch, _ = detect(model, device, s.x, no, thr=thr, mirror=mirror, thr_broad=thr_broad)
        halls.append(len(Ch))
    out = {f"recall@SNR>={k}": rec[k][0] / max(rec[k][1], 1) for k in snr_bins}
    out.update({f"recall_iso@SNR>={k}": rec_iso[k][0] / max(rec_iso[k][1], 1) for k in snr_bins})
    out["false_per_spec"] = float(np.mean(fps))
    out["oversplit_per_spec"] = float(np.mean(over))
    out["hall_per_spec"] = float(np.mean(halls))
    out["_n_unit"] = {k: rec[k][1] for k in snr_bins}
    out["_n_iso"] = {k: rec_iso[k][1] for k in snr_bins}
    return out


def eval_real_spurious(model, device, files, thr=ML.DEFAULT_THR, step=3, tol=TOL / 2, k_sig=5.0,
                       thr_broad=None):
    """실측 맵: '실재하지 않는' 검출의 비율. 심판 = 맵 평균 스펙트럼.

    왜 재현율(<30%)로 판정하면 안 되는가:
      맵 121개를 평균하면 노이즈는 상쇄되고 진짜 신호는 남는다. 이 기준으로 검증했더니
      SiC 995(재현 29%)는 평균에서 노이즈의 156배 = 명백히 진짜(넓은 밴드라 단일
      스펙트럼에서 흐릴 뿐)였고, SiC 1623(재현 17%)은 평균에서 0배 = 진짜 가짜였다.
      둘이 똑같이 '저재현'으로 벌점을 받고 있었으므로, 능력 향상과 과검출을 구분하지 못했다.
    -> 검출 클러스터마다 '맵 평균에 그 자리에 신호가 있는가'(> k_sig·sigma)를 묻는다.

    전제: 맵 안에서 시료가 균일할 것. 맵의 한두 지점에만 있는 진짜 특징은 평균에서
    희석되어 가짜로 분류될 수 있다(Si 웨이퍼·SiC 기판에는 타당).
    """
    from validate_new_data import load_map
    res = {}
    for fn in files:
        x, Y = load_map("260807-ML학습데이터/" + fn)
        # 심판: 맵 전체(부분표본 아님) 평균 스펙트럼
        # 배경은 반드시 arpls로. gaussian 고역통과(sigma=150)를 쓰면 강한 peak의 세기가
        # +-수백 cm-1로 번져 배경을 부풀리고, 그 주변이 전부 0으로 클리핑되어
        # '신호 없음'으로 오판된다(실제로 모든 가짜가 정확히 0.0sigma로 나왔다).
        ym = Y.mean(0)
        env_m = np.clip(ym - M.arpls_baseline(ym, lam=1e5), 0, None)
        nz_m = M._est_noise_robust(ym)
        w = max(int(round((PSF / 2) / float(np.median(np.abs(np.diff(x)))))), 1)

        allC, cnt = [], []
        for i in range(0, Y.shape[0], step):
            C, _ = detect(model, device, x, Y[i], thr=thr, thr_broad=thr_broad)
            allC.append(C); cnt.append(len(C))
        flat = np.concatenate(allC) if allC else np.zeros(0)
        if len(flat) == 0:
            res[fn] = (0.0, 0.0, 0, 0); continue
        ns = len(cnt)
        n_spur = n_real_cl = n_spur_cl = 0
        for g in _cluster(np.sort(flat), tol, closed=True):
            j = int(np.argmin(np.abs(x - np.median(g))))
            sig = env_m[max(0, j - w):j + w + 1].max() / max(nz_m, 1e-12)
            if sig >= k_sig:
                n_real_cl += 1
            else:
                n_spur_cl += 1; n_spur += len(g)
        res[fn] = (float(np.mean(cnt)), 100.0 * n_spur / len(flat), n_real_cl, n_spur_cl)
    return res


def eval_strongest(model, device, files, thr=ML.DEFAULT_THR, step=4, tol=2.0, thr_broad=None):
    """실측: '그 스펙트럼에서 가장 강한 peak'을 제 위치에서 찾는가.

    ⚠️ 이 항목이 없어서 심각한 회귀를 놓친 적이 있다. 2채널 모델(s4)은 측정 FWHM>14인 peak을
    좁은 채널에서 빼는데, Si 주peak의 FWHM이 14.4로 경계 바로 위라 넓은 채널로 넘어갔고
    거기 확신도가 임계에 못 미쳐 **최강 peak을 31개 중 24개 스펙트럼에서 놓쳤다**(오차 중앙 23.7cm-1).
    기존 지표가 전부 이를 통과시켰다:
      - 합성 게이트: 그만큼 강한 peak이 학습·평가 분포에서 소수라 평균에 묻힘
      - 실측 '가짜' 심판: 어깨에 찍힌 검출도 '신호가 있는 자리'라 통과
      - Stage 2 산포: 어깨 위치가 일정하게 재현되어 std가 작게 나옴
    => 최강 peak은 별도로, 명시적으로 확인해야 한다.

    기준 위치는 **맵 평균**에서 잡는다. 단일 스펙트럼의 최고점을 기준으로 쓰면 자 자체가 흔들린다:
    GaN 최강 peak은 꼭대기가 평평해(523.5/525.2/526.9가 98.7/100.0/98.3) 노이즈에 따라
    최고점이 ±2cm-1 튀고, 그 결과 '모델이 틀린 것'처럼 보였다(16/31). 맵 평균은 노이즈가
    √N 줄어 참 위치를 안정적으로 준다.
    """
    from validate_new_data import load_map
    res = {}
    for fn in files:
        x, Y = load_map("260807-ML학습데이터/" + fn)
        ym = Y.mean(0)
        env_m = np.clip(ym - M.arpls_baseline(ym, lam=1e5), 0, None)
        c_ref = float(x[int(np.argmax(env_m))])            # 참 위치 (맵 평균 기준)
        ok, errs, snrs = 0, [], []
        for i in range(0, Y.shape[0], step):
            y = Y[i]
            env = np.clip(y - M.arpls_baseline(y, lam=1e5), 0, None)
            nz = M._est_noise_robust(y)
            snrs.append(env[int(np.argmax(env))] / max(nz, 1e-12))
            C, _ = detect(model, device, x, y, thr=thr, thr_broad=thr_broad)
            d = float(np.min(np.abs(C - c_ref))) if len(C) else 999.0
            errs.append(d); ok += (d <= tol)
        res[fn] = (ok, len(errs), float(np.median(errs)), float(max(errs)),
                   float(np.median(snrs)))
    return res


if __name__ == "__main__":
    import sys
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "raman_peaknet.pth"
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else ML.DEFAULT_THR
    print(f"[ckpt] {ckpt}")
    model = ML.load_model(ckpt, device=dev)
    print(f"=== Stage 1: 개수 정확도 (thr={thr}, 병합 {MERGE:.1f} / tol {TOL:.1f} cm-1) ===\n[합성]")
    r = eval_counting(model, dev, thr=thr)
    for k in (10, 5, 3):
        v, vi = r[f"recall@SNR>={k}"], r[f"recall_iso@SNR>={k}"]
        # 게이트는 '고립' 기준. 전체는 blend 미분해를 포함하므로 관찰용.
        print(f"  recall@SNR>={k:<2d}  고립 {vi*100:6.2f}% (n={r['_n_iso'][k]:4d})  "
              f"{'OK  ' if vi >= 0.99 else '미달'}   "
              f"[관찰: 전체 {v*100:6.2f}% (n={r['_n_unit'][k]:4d})]")
    print(f"  {'false/spec':14s} {r['false_per_spec']:6.3f}    "
          f"{'OK' if r['false_per_spec'] <= 0.01 else '미달(목표 0.01)'}")
    print(f"  {'hall/spec':14s} {r['hall_per_spec']:6.3f}    (순수 노이즈에서 만든 가짜)")
    print(f"  {'oversplit/spec':14s} {r['oversplit_per_spec']:6.3f}    (참고: 한 단위에 2개 이상)")
    print("\n[실측: 맵 평균이 심판 - 평균에 신호가 없는 검출 = 가짜]")
    rr = eval_real_spurious(model, dev,
                            ["Ga2O3_20x20map_100ms.csv", "SiC_20x20map_100ms_sucface.csv",
                             "Si_20x20map_100ms.csv"], thr=thr)
    for k, (c, sp, nr, nsp) in rr.items():
        print(f"  {k:36s} peaks {c:5.1f}  가짜 {sp:5.1f}%  (실재 {nr:2d}개 / 가짜 {nsp:2d}개 위치)  "
              f"{'OK' if sp <= 1 else '미달(목표 1%)'}")

    print("\n[실측: 최강 peak을 제 위치에서 찾는가 - 필수 안전점검]")
    rs = eval_strongest(model, dev,
                        ["Ga2O3_20x20map_100ms.csv", "GaN_on_Si_20x20map_100ms.csv",
                         "SiC_20x20map_100ms_sucface.csv", "Si_20x20map_100ms.csv"], thr=thr)
    for k, (ok, n, med, mx, snr) in rs.items():
        print(f"  {k:36s} SNR {snr:6.0f}  {ok:2d}/{n:2d} (2cm-1내)  오차중앙 {med:6.2f}  "
              f"최대 {mx:6.1f}  {'OK' if ok == n else '[주의] 최강 peak 놓침'}")
