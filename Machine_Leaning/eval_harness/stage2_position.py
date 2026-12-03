"""
Stage 2: peak '위치' 정확도. (개수는 Stage 1에서 고정 — 여기서 깨지지 않는지 함께 확인)

게이트:
  - 합성: 매칭된 검출의 위치오차 중앙값 <= 0.3 cm-1
  - 실측: 맵 121 스펙트럼에서 같은 peak 위치의 산포(std) <= 0.3 cm-1

Stage 1과 달리 tol을 좁게(2 cm-1) 잡는다. Stage 1의 tol=PSF(8)은 '개수'를 세기 위한
넉넉한 값이고, 위치를 논할 때 그 tol로 매칭하면 8cm-1 어긋난 검출도 '맞음'이 되어
오차 통계가 오염된다.

사용: python eval_harness/stage2_position.py [ckpt] [thr]
"""
from __future__ import annotations
import sys
import numpy as np
import torch

import ml_predictor as ML
import methods as M
from synth import generate_sample
from stage1_count import detect, gt_units, match_1to1, PSF, ISO

TOL_POS = 2.0            # 위치 평가용 매칭 허용오차 (cm-1)


def eval_position(model, device, n=60, thr=ML.DEFAULT_THR, thr_broad=None, seed=777):
    """위치오차를 전체/고립/폭 구간별로."""
    rng = np.random.default_rng(seed)
    err_all, err_iso, by_w, by_snr = [], [], {}, {}
    for _ in range(n):
        s = generate_sample(rng=rng, photon_scale=10 ** rng.uniform(2.7, 6.0),
                            read_noise=rng.uniform(1.0, 5.0), amp_hi=rng.uniform(0.0, 2.0))
        C, noise = detect(model, device, s.x, s.y_noisy, thr=thr, thr_broad=thr_broad)
        cen, hei, _ = gt_units(s)
        if len(cen) == 0 or len(C) == 0:
            continue
        snr = hei / max(noise, 1e-12)
        nn = np.full(len(cen), np.inf)
        if len(cen) > 1:
            d = np.diff(cen); nn[:-1] = np.minimum(nn[:-1], d); nn[1:] = np.minimum(nn[1:], d)
        # 각 GT 단위의 대표 폭(가장 가까운 성분의 측정 FWHM)
        pc = np.array([p.center for p in s.peaks]); pf = np.array([p.fwhm_meas for p in s.peaks])
        wid = np.array([pf[int(np.argmin(np.abs(pc - c)))] for c in cen])

        mp = match_1to1(cen, C, TOL_POS)
        for i, j in mp.items():
            e = abs(cen[i] - C[j])
            err_all.append(e)
            if nn[i] > ISO:
                err_iso.append(e)
            wk = "좁음(<14)" if wid[i] <= 14 else ("중간(14~25)" if wid[i] <= 25 else "넓음(>25)")
            by_w.setdefault(wk, []).append(e)
            sk = "SNR>=100" if snr[i] >= 100 else ("SNR 10~100" if snr[i] >= 10 else "SNR 3~10")
            by_snr.setdefault(sk, []).append(e)
    return err_all, err_iso, by_w, by_snr


def eval_real_position(model, device, files, thr=ML.DEFAULT_THR, step=2, tol=PSF / 2):
    """실측 맵: 같은 위치 클러스터 안에서 검출 위치의 산포(std).
    정답이 없어도 '같은 시료의 같은 peak'이므로 산포가 곧 위치 재현 정확도다.

    **폭으로 나눠서 본다.** FWHM 70~480 cm-1짜리 넓은 구조는 '중심'이 물리적으로 정의되지
    않으므로 산포가 큰 것이 당연하다. 위치 정확도를 논할 수 있는 대상은 좁은 peak이다.
    (Stage 1에서 blend를 게이트에서 뺀 것과 같은 원리 — 정의되지 않은 것을 재지 않는다.)
    반환: {file: [(center, std, 재현율, 예측 FWHM), ...]}
    """
    from validate_new_data import load_map
    from stage1_count import _cluster
    from synth import voigt_fwhm
    out = {}
    for fn in files:
        x, Y = load_map("260807-ML학습데이터/" + fn)
        cs, ws, ns = [], [], 0
        for i in range(0, Y.shape[0], step):
            C, G = detect_with_width(model, device, x, Y[i], thr=thr)
            cs += list(C); ws += [voigt_fwhm(M.INSTRUMENT_GAUSS_FWHM, 2 * g) for g in G]
            ns += 1
        if not cs:
            out[fn] = []; continue
        cs = np.array(cs); ws = np.array(ws)
        o = np.argsort(cs); cs, ws = cs[o], ws[o]
        rows = []
        for g in _cluster(cs, tol, closed=True):
            sel = np.isin(cs, g)
            if len(g) / ns <= 0.8:                     # 안정적으로 검출되는 peak만
                continue
            # 단일연결 클러스터는 '줄줄이 엮임(chaining)'에 취약하다. 재현율이 100%를 넘거나
            # (= 스펙트럼당 검출이 2개 이상) 폭이 2*PSF를 넘으면 단일 peak이 아니라
            # 넓은 구간에 흩뿌려진 검출 덩어리다. std는 위치오차가 아니라 덩어리의 폭이므로
            # 게이트에서 제외하고 'smear'로 따로 보고한다.
            span = float(np.max(g) - np.min(g))
            smear = (len(g) / ns > 1.1) or (span > 2 * PSF)
            rows.append((float(np.median(g)), float(np.std(g)), len(g) / ns,
                         float(np.median(ws[sel])), smear))
        out[fn] = rows
    return out


def detect_with_width(model, device, x, y, thr=ML.DEFAULT_THR):
    """detect()와 같은 경로지만 폭(gamma_L)도 함께 반환."""
    r = ML.predict_peaks(
        model, device, x, y, thr=thr, mirror_assist=True,
        thr_broad=thr if model.broad_head else None, fit_amplitudes=False,
        tie_mirror_widths=False, grid_mode="auto")
    return r["C"], r["G"]


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "raman_peaknet.pth"
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else ML.DEFAULT_THR
    model = ML.load_model(ckpt, device=dev)
    print(f"=== Stage 2: 위치 정확도 ({ckpt}, thr={thr}, 매칭 tol={TOL_POS} cm-1) ===\n[합성]")
    ea, ei, bw, bs = eval_position(model, dev, thr=thr, thr_broad=thr)
    for lbl, e in [("전체", ea), ("고립", ei)]:
        a = np.array(e)
        print(f"  {lbl:6s} n={len(a):4d}  중앙 {np.median(a):5.3f}  평균 {a.mean():5.3f}  "
              f"95% {np.percentile(a,95):5.3f} cm-1   "
              f"{'OK' if np.median(a) <= 0.3 else '미달(목표 0.3)'}")
    print("  ── 폭 구간별 ──")
    for k in ["좁음(<14)", "중간(14~25)", "넓음(>25)"]:
        if k in bw:
            a = np.array(bw[k])
            print(f"    {k:12s} n={len(a):4d}  중앙 {np.median(a):5.3f}  95% {np.percentile(a,95):5.3f}")
    print("  ── SNR 구간별 ──")
    for k in ["SNR>=100", "SNR 10~100", "SNR 3~10"]:
        if k in bs:
            a = np.array(bs[k])
            print(f"    {k:12s} n={len(a):4d}  중앙 {np.median(a):5.3f}  95% {np.percentile(a,95):5.3f}")

    print("\n[실측 맵: 같은 peak 위치의 산포]")
    rr = eval_real_position(model, dev, ["Ga2O3_20x20map_100ms.csv",
                                         "SiC_20x20map_100ms_sucface.csv",
                                         "Si_20x20map_100ms.csv"], thr=thr)
    for fn, rows in rr.items():
        if not rows:
            print(f"  {fn}: 안정 peak 없음"); continue
        print(f"  {fn}")
        clean = [r for r in rows if not r[4]]
        for lbl, sub in [("좁음(FWHM<=14)", [r for r in clean if r[3] <= 14.0]),
                         ("넓음(>14)", [r for r in clean if r[3] > 14.0]),
                         ("smear(단일peak 아님)", [r for r in rows if r[4]])]:
            if not sub:
                print(f"      {lbl:20s} 없음"); continue
            sd = np.array([r[1] for r in sub])
            gate = ("OK" if np.median(sd) <= 0.3 else "미달(목표 0.3)") if lbl.startswith("좁음") \
                else ("(참고: 중심이 물리적으로 미정의)" if lbl.startswith("넓음")
                      else "(게이트 제외: 검출이 구간에 흩뿌려짐)")
            print(f"      {lbl:20s} n={len(sub):2d}  std 중앙 {np.median(sd):5.3f}  "
                  f"최대 {sd.max():5.3f} cm-1  {gate}")
            worst = sorted(sub, key=lambda r: -r[1])[:2]
            print("           산포 큰 순: "
                  + ", ".join(
                      f"{c:.1f}(std {s:.2f}, FWHM {w:.0f}, "
                      + (f"검출/스펙 {p:.2f}" if smear else f"재현 {100*min(p, 1.0):.0f}%")
                      + ")"
                      for c, s, p, w, smear in worst))
