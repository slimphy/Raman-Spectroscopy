"""
합성 샘플 N개에 대해 여러 방법을 돌리고 5대 문제 지표를 집계한다.

사용:
  python eval_harness/run_benchmark.py                 # 기본(denoise/baseline, N=40)
  python eval_harness/run_benchmark.py --n 100 --target sharp
결과:
  콘솔에 방법별 평균 지표 표 출력
  eval_harness/benchmark_<target>.csv 저장 (샘플별 raw)
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd

from synth import generate_sample
from metrics import evaluate
import methods as M


def run(n=40, target="broad", seed=0, notch="two_sided"):
    rng = np.random.default_rng(seed)

    method_set = dict(M.CLASSICAL_DENOISE_BASELINE)
    if target == "sharp":
        method_set.update(M.CLASSICAL_RESOLUTION)

    rows = []
    for i in range(n):
        s = generate_sample(rng=rng, notch=notch)
        for name, fn in method_set.items():
            y_out = fn(s.x, s.y_noisy)
            met = evaluate(s, y_out, target=target)
            met["method"] = name
            met["sample"] = i
            rows.append(met)

    df = pd.DataFrame(rows)
    out_csv = f"eval_harness/benchmark_{target}.csv"
    df.to_csv(out_csv, index=False)

    # 집계 (방법별 평균)
    agg_cols = ["recall_all", "recall_small", "merge_count", "doublet_resolved_frac",
                "count_error", "spurious_maxima_bg", "oversplit_rate", "ratio_logerr",
                "fwhm_ratio_median", "snr_out"]
    summary = df.groupby("method")[agg_cols].mean()
    # 방법 순서 고정
    summary = summary.reindex([m for m in method_set if m in summary.index])

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")

    print(f"\n=== Benchmark (target={target}, N={n}, notch={notch}) ===")
    print("낮을수록 좋음: false_peak_rate, edge_false_peaks, oversplit_rate, ratio_logerr, pos_err_median, bg_rmse")
    print("높을수록 좋음: recall_all, recall_small, snr_out")
    if target == "sharp":
        print("fwhm_ratio_median: 1.0에 가까울수록 정확 (target 선폭을 맞춤), <1 과샤프닝 위험")
    else:
        print("fwhm_ratio_median: broad 목표 기준 ~1.0이 이상적")
    print()
    print(summary.to_string())
    # 입력(identity) 대비 SNR 개선 참고치
    snr_in = df["snr_in"].mean()
    print(f"\n(참고) 입력 평균 SNR_in ~ {snr_in:.3f}")
    print(f"\nraw 저장: {out_csv}")
    return df, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--target", choices=["broad", "sharp"], default="broad")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--notch", choices=["two_sided", "one_sided", "none"], default="two_sided")
    args = ap.parse_args()
    run(n=args.n, target=args.target, seed=args.seed, notch=args.notch)
