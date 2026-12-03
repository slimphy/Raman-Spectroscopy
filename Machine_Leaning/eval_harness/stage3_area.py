"""
Stage 3: peak '면적'. (개수·위치는 Stage 1·2에서 고정 — 여기서 깨지지 않는지 함께 확인)

게이트(1차): **면적비 보존** — peak들 사이의 상대 면적이 정답과 일치하는가. log오차 <= 0.03
게이트(2차, 나중): S/AS 쌍 면적비 -> 온도 오차 <= 5 K

왜 '면적비 보존'을 먼저 보나 (사용자 판단):
    온도는 면적비 위에 물리 변환(v^4 · Boltzmann)을 한 겹 더 얹은 양이다. 면적비 자체가
    보존되지 않으면 온도 오차가 어디서 왔는지 해석할 수 없다. 그래서 순서를 나눈다.
    측정법: 검출 면적 / 정답 면적의 비를 구하고, **전체 스케일(중앙값)을 나눈 뒤** 남는
    산포를 본다. 절대 세기는 임의 단위라 의미가 없고, 중요한 건 peak 간 상대비다.

왜 S/AS 쌍이 최종 목표인가: 같은 포논의 두 얼굴이라 면적비가 온도만으로 결정된다.
    I_AS / I_S = ((v0+v)/(v0-v))^4 · exp(-hc·v/kT)
즉 정답이 물리로 주어지고, 라만 thermography가 실제로 쓰는 양이다.

왜 실측이 아니라 합성으로 채점하나:
    실측을 '상온이어야 한다'로 채점할 수 없다. Ga2O3·SiC는 레이저 흡수가 거의 없어 상온이
    나오겠지만 **Si·GaN_on_Si는 레이저 가열로 온도가 올라간다**(사용자 확인). 정답을 모른다.
    -> synth가 온도 T를 정해서 S/AS 쌍을 만들고(`synth.boltzmann_ratio`), 그것을 정답으로 쓴다.
    실측은 '맵 내 재현성'만 참고로 본다(절대 정확도는 판정 불가).

사용: python eval_harness/stage3_area.py [ckpt] [thr]
"""
from __future__ import annotations
import sys
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

import ml_predictor as ML
import methods as M
from synth import generate_sample, boltzmann_ratio, temperature_from_ratio, LASER_CM
from stage1_count import PSF

MATCH_TOL = 3.0          # 쌍 매칭 허용오차 (cm-1)


def detect_full(model, device, x, y, thr=ML.DEFAULT_THR, thr_broad=None,
                return_result=False):
    """면적까지 포함한 production 검출 (make_ml_enhance와 동일 경로)."""
    r = ML.predict_peaks(
        model, device, x, y, thr=thr, mirror_assist=True,
        thr_broad=thr_broad, fit_amplitudes=True,
        tie_mirror_widths=True, grid_mode="auto")
    return r if return_result else (r["A"], r["C"], r["G"])


def gt_unit_areas(s, merge=0.9 * PSF):
    """분리 가능한 GT 단위의 (중심, 합산 면적, 관측높이). blend는 면적을 합친다."""
    from stage1_count import _cluster
    P = sorted(s.peaks, key=lambda p: p.center)
    c = np.array([p.center for p in P])
    out = []
    for g in _cluster(c, merge):
        idx = [i for i, ci in enumerate(c) if ci in g]
        m = (s.x >= g[0] - 2.0) & (s.x <= g[-1] + 2.0)
        if not m.any():
            continue
        out.append((float(s.x[m][int(np.argmax(s.y_clean_broad[m]))]),
                    float(sum(P[i].area for i in idx)),
                    float(s.y_clean_broad[m].max())))
    return out


def eval_area_preservation(model, device, n=40, thr=ML.DEFAULT_THR, thr_broad=None, seed=777):
    """면적비 보존: 검출면적/정답면적 을 구하고 전체 스케일을 제거한 뒤 남는 log 산포."""
    from stage1_count import match_1to1
    rng = np.random.default_rng(seed)
    err, by_snr = [], {}
    for _ in range(n):
        s = generate_sample(rng=rng, photon_scale=10 ** rng.uniform(2.7, 6.0),
                            read_noise=rng.uniform(1.0, 5.0), amp_hi=rng.uniform(0.0, 2.0),
                            as_frac=1.0)
        A, C, G = detect_full(model, device, s.x, s.y_noisy, thr=thr, thr_broad=thr_broad)
        if len(C) == 0:
            continue
        units = gt_unit_areas(s)
        noise = max(s.noise_sigma, 1e-12)
        cen = np.array([u[0] for u in units])
        mp = match_1to1(cen, C, MATCH_TOL)
        rs = []
        for i, j in mp.items():
            if A[j] > 0 and units[i][1] > 0:
                rs.append((np.log(A[j] / units[i][1]), units[i][2] / noise))
        if len(rs) < 2:
            continue
        lr = np.array([r[0] for r in rs])
        lr -= np.median(lr)                     # 전체 스케일 제거 (절대 세기는 임의 단위)
        for e, snr in zip(np.abs(lr), [r[1] for r in rs]):
            err.append(e)
            k = "SNR>=100" if snr >= 100 else ("SNR 10~100" if snr >= 10 else "SNR 3~10")
            by_snr.setdefault(k, []).append(e)
    return np.array(err), by_snr


def eval_synth_pairs(model, device, n=40, thr=ML.DEFAULT_THR, thr_broad=None, seed=777, min_snr=10.0):
    """합성: S/AS 쌍 면적비의 log오차와 그로부터 나온 온도 오차."""
    rng = np.random.default_rng(seed)
    logerr, dT, npair = [], [], 0
    for _ in range(n):
        s = generate_sample(rng=rng, photon_scale=10 ** rng.uniform(2.7, 6.0),
                            read_noise=rng.uniform(1.0, 5.0), amp_hi=rng.uniform(0.0, 2.0),
                            as_frac=1.0)
        A, C, G = detect_full(model, device, s.x, s.y_noisy, thr=thr, thr_broad=thr_broad)
        if len(C) == 0:
            continue
        noise = max(s.noise_sigma, 1e-12)
        for p in s.peaks:
            if p.is_anti or p.height < min_snr * noise:
                continue
            q = next((r for r in s.peaks if r.is_anti and r.partner == p.center), None)
            if q is None or q.height < min_snr * noise:
                continue
            # 검출에서 Stokes/anti-Stokes 짝을 찾는다
            ds = np.abs(C - p.center); da = np.abs(C - q.center)
            if ds.min() > MATCH_TOL or da.min() > MATCH_TOL:
                continue
            a_s, a_a = A[int(np.argmin(ds))], A[int(np.argmin(da))]
            if a_s <= 0 or a_a <= 0:
                continue
            npair += 1
            logerr.append(abs(np.log(a_a / a_s) - np.log(boltzmann_ratio(p.center, s.temperature))))
            T = temperature_from_ratio(p.center, a_a / a_s)
            if np.isfinite(T):
                dT.append(abs(T - s.temperature))
    return np.array(logerr), np.array(dT), npair


def eval_real_pairs(model, device, files, thr=ML.DEFAULT_THR, step=4,
                    min_nu=200.0, min_snr=10.0):
    """실측: 검출된 S/AS 쌍의 면적비에서 나온 온도. 절대 정확도는 판정 불가(레이저 가열),
    맵 내 산포(재현성)만 본다. production API와 같이 양쪽 SNR>=10을 기본 요구한다."""
    from validate_new_data import load_map
    out = {}
    for fn in files:
        x, Y = load_map("260807-ML학습데이터/" + fn)
        rows = {}
        for i in range(0, Y.shape[0], step):
            r = detect_full(model, device, x, Y[i], thr=thr, return_result=True)
            A, C, G = r["A"], r["C"], r["G"]
            if len(C) == 0:
                continue
            height = A * ML.voigt_profile(
                0.0, M.INSTRUMENT_GAUSS_FWHM / ML._FWHM, np.maximum(G, 1e-9))
            eligible = height / max(r["noise"], 1e-12) >= min_snr
            # ⚠️ 파수축 zero-point 오프셋을 먼저 추정한다. 실측은 축이 +5.35cm-1 밀려 있어
            # (결과요약 참조) 거울 짝이 -c가 아니라 2·off-c 에 있다. 이걸 빼먹으면 쌍이 0개가 된다.
            pos = np.where((C > 50) & eligible)[0]
            neg = np.where((C < -50) & eligible)[0]
            offs = [(C[a] + C[b]) / 2.0 for a in pos for b in neg
                    if abs(C[a] + C[b]) < 30.0]
            off = float(np.median(offs)) if offs else 0.0
            S = [(k, c) for k, c in enumerate(C) if c > min_nu and eligible[k]]
            for k, c in S:
                mirror = 2 * off - c
                j = int(np.argmin(np.abs(C - mirror)))
                if (abs(C[j] - mirror) > MATCH_TOL or A[k] <= 0 or A[j] <= 0
                        or not eligible[j]):
                    continue
                c = c - off                                # 참 라만 shift로 보정
                T = temperature_from_ratio(c, A[j] / A[k])
                if np.isfinite(T) and 100 < T < 2000:
                    rows.setdefault(round(c / 5) * 5, []).append(T)
        out[fn] = {k: (float(np.median(v)), float(np.std(v)), len(v))
                   for k, v in rows.items() if len(v) >= 3}
    return out


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "raman_peaknet.pth"
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else ML.DEFAULT_THR
    model = ML.load_model(ckpt, device=dev)
    tb = thr if model.broad_head else None
    print(f"=== Stage 3: 면적 ({ckpt}, thr={thr}, 레이저 {LASER_CM:.0f} cm-1 = 532 nm) ===")
    print("[1차 게이트] 면적비 보존 (전체 스케일 제거 후 log 산포)")
    err, by_snr = eval_area_preservation(model, dev, thr=thr, thr_broad=tb)
    if len(err):
        print(f"  전체 n={len(err):4d}  중앙 {np.median(err):.4f}  95% {np.percentile(err,95):.4f}"
              f"   {'OK' if np.median(err) <= 0.03 else '미달(목표 0.03)'}")
        for k in ["SNR>=100", "SNR 10~100", "SNR 3~10"]:
            if k in by_snr:
                a = np.array(by_snr[k])
                print(f"    {k:12s} n={len(a):4d}  중앙 {np.median(a):.4f}  95% {np.percentile(a,95):.4f}")
    print("\n[2차 게이트] S/AS 쌍 -> 온도")
    le, dT, npair = eval_synth_pairs(model, dev, thr=thr, thr_broad=tb)
    if npair:
        print(f"  쌍 {npair}개 (양쪽 SNR>=10)   면적비 log오차 중앙 {np.median(le):.4f}  "
              f"95% {np.percentile(le,95):.4f}   {'OK' if np.median(le) <= 0.03 else '미달(목표 0.03)'}")
        print(f"  온도 오차 중앙 {np.median(dT):6.1f} K  95% {np.percentile(dT,95):6.1f} K"
              f"   {'OK' if np.median(dT) <= 5 else '미달(목표 5K)'}")
    else:
        print("  매칭된 S/AS 쌍이 없음")

    print("\n[실측] 검출된 S/AS 쌍의 온도 (절대값은 레이저 가열 때문에 판정 불가, 산포만 참고)")
    rr = eval_real_pairs(model, dev, ["Ga2O3_20x20map_100ms.csv",
                                      "SiC_20x20map_100ms_sucface.csv",
                                      "Si_20x20map_100ms.csv"], thr=thr)
    for fn, d in rr.items():
        if not d:
            print(f"  {fn.split('_')[0]:>7}: 쌍 없음"); continue
        for nu, (Tm, Ts, n) in sorted(d.items()):
            print(f"  {fn.split('_')[0]:>7}  {nu:6.0f} cm-1   T {Tm:6.0f} K  (맵 산포 std {Ts:5.0f} K, n={n})")
