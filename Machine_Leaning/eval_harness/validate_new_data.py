"""
신규 미필터 실측 맵 데이터(121 스펙트럼/파일)로 최종 모델 검증.

검사 항목:
  - 노이즈 white 여부(필터 제거 확인)
  - 검출 peak 수의 안정성(맵 내 121개는 같은 시료 -> 편차가 작아야 함)
  - 배경 spurious (할루시네이션)
  - 재현성: 강한 peak 위치의 맵 전체 산포 (진짜면 위치가 일정해야)
  - 처리량(배치 추론)
"""
from __future__ import annotations
import sys, time
import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
import ml_predictor as ML
import methods as M

META = ['X(um)', 'Y(um)', 'Z(um)']


def load_map(path):
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c not in META]
    wl = np.array([float(c) for c in cols])
    Y = df[cols].values.astype(float)
    o = np.argsort(wl)
    return wl[o], Y[:, o]


def noise_corrlen(x, y):
    m = (x > x.min() + 100) & (x < x.min() + 600)
    z = y[m] - gaussian_filter1d(y[m], 30)
    z = (z - z.mean()) / (z.std() + 1e-12)
    for k in range(1, 8):
        if np.mean(z[:len(z) - k] * z[k:]) < 0.5:
            return k
    return 8


def analyze(path, model, device='cuda', thr=ML.DEFAULT_THR, max_spec=None, verbose=True):
    x, Y = load_map(path)
    n = Y.shape[0] if max_spec is None else min(max_spec, Y.shape[0])
    counts, spurs, strongs = [], [], []
    peak_positions = []
    t0 = time.perf_counter()
    for i in range(n):
        y = Y[i]
        r = ML.predict_peaks(
            model, device, x, y, thr=thr, mirror_assist=True,
            thr_broad=thr if model.broad_head else None, fit_amplitudes=False,
            tie_mirror_widths=False, grid_mode="auto")
        C = r["C"]
        counts.append(len(C))
        peak_positions.append(C)
        # 배경 spurious: 측정 신호가 최대의 3% 미만인 영역의 검출
        yc = np.clip(M.m_savgol_arpls(x, y, window=9), 0, None)
        bg = yc < 0.03 * (yc.max() if yc.max() > 0 else 1)
        idxc = np.searchsorted(x, C)
        idxc = np.clip(idxc, 0, len(x) - 1)
        spurs.append(int(np.sum(bg[idxc])) if len(C) else 0)
        strongs.append(float(r["heat"].max()))
    dt = time.perf_counter() - t0

    cl = noise_corrlen(x, Y[0])
    if verbose:
        print(f"\n=== {path.split('/')[-1]} ===")
        print(f"  스펙트럼 {n}개, 노이즈 상관길이 {cl} ({'white ✓' if cl <= 1 else 'filtered'})")
        print(f"  검출 peak 수 : 평균 {np.mean(counts):.1f}  std {np.std(counts):.1f}  "
              f"범위 {min(counts)}~{max(counts)}")
        print(f"  배경 spurious: 평균 {np.mean(spurs):.2f}  최대 {max(spurs)}")
        print(f"  heatmap 최대 : 평균 {np.mean(strongs):.2f}")
        print(f"  처리 시간    : {dt/n*1000:.1f} ms/spectrum ({n}개 {dt:.1f}s)")
    return dict(name=path.split('/')[-1], n=n, corrlen=cl, count_mean=float(np.mean(counts)),
                count_std=float(np.std(counts)), spur_mean=float(np.mean(spurs)),
                spur_max=int(max(spurs)), heat=float(np.mean(strongs)), ms=dt / n * 1000,
                positions=peak_positions, x=x, Y=Y)


if __name__ == "__main__":
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ML.load_model('raman_peaknet.pth', device=dev)
    base = '260807-ML학습데이터/'
    files = sys.argv[1:] or [
        'Ga2O3_20x20map_100ms.csv', 'Ga2O3_20x20map_10ms.csv',
        'Ga2O3_20x20map_100ms_only_Stokes.csv',
        'Si_20x20map_100ms.csv', 'GaN_on_Si_20x20map_100ms.csv',
        'SiC_20x20map_100ms_sucface.csv',
    ]
    rows = []
    for f in files:
        try:
            rows.append(analyze(base + f, model, dev))
        except Exception as e:
            print(f"  [skip] {f}: {e}")
    print("\n\n=== 요약 ===")
    print(f"{'file':42s} {'corr':>4} {'peaks(std)':>13} {'spur':>6} {'heat':>5} {'ms':>6}")
    for r in rows:
        print(f"{r['name']:42s} {r['corrlen']:4d} {r['count_mean']:6.1f}({r['count_std']:4.1f}) "
              f"{r['spur_mean']:6.2f} {r['heat']:5.2f} {r['ms']:6.1f}")
