"""
Stage 2(위치) · Stage 3(면적) 결과를 한 장으로.
  (a) 합성 위치오차 — SNR 구간별 분포
  (b) 합성 면적비 log오차 — SNR 구간별 분포
  (c) 실측 맵 내 위치 산포 — 물질별 (좁은 peak / 넓은 구조)
  (d) 실측 S/AS 온도 — 물질별, 오차막대 = 맵 121 스펙트럼 중 유효 쌍 산포

사용: python eval_harness/show_stage23.py [ckpt] [thr]
"""
from __future__ import annotations
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.family"] = "Malgun Gothic"
matplotlib.rcParams["axes.unicode_minus"] = False

import ml_predictor as ML
import stage2_position as S2
import stage3_area as S3

REAL = ["Ga2O3_20x20map_100ms.csv", "SiC_20x20map_100ms_sucface.csv", "Si_20x20map_100ms.csv"]
BINS = ["SNR>=100", "SNR 10~100", "SNR 3~10"]


def _box(ax, groups, labels, target, ylabel, title, color):
    data = [np.array(g) for g in groups if len(g)]
    lab = [l for g, l in zip(groups, labels) if len(g)]
    bp = ax.boxplot(data, tick_labels=lab, showfliers=False, patch_artist=True, widths=0.55)
    for p in bp["boxes"]:
        p.set_facecolor(color); p.set_alpha(0.35)
    for g, l, i in zip(data, lab, range(1, len(data) + 1)):
        ax.text(i, np.median(g), f" {np.median(g):.3f}", va="bottom", ha="center", fontsize=9)
    ax.axhline(target, color="crimson", ls="--", lw=1.2, label=f"목표 {target}")
    ax.set_ylabel(ylabel); ax.set_title(title, fontsize=11); ax.legend(fontsize=8)


def main(ckpt="raman_peaknet.pth", thr=0.80):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = ML.load_model(ckpt, device=dev)
    tb = thr if m.broad_head else None

    _, _, _, pos_by_snr = S2.eval_position(m, dev, n=40, thr=thr, thr_broad=tb)
    area_err, area_by_snr = S3.eval_area_preservation(m, dev, n=40, thr=thr, thr_broad=tb)
    real_pos = S2.eval_real_position(m, dev, REAL, thr=thr)
    real_T = S3.eval_real_pairs(m, dev, REAL, thr=thr, step=1)

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    _box(ax[0, 0], [pos_by_snr.get(b, []) for b in BINS], BINS, 0.3,
         "위치오차 (cm$^{-1}$)", "(a) 합성 — 위치 정확도", "tab:blue")
    _box(ax[0, 1], [area_by_snr.get(b, []) for b in BINS], BINS, 0.03,
         "면적비 log오차", "(b) 합성 — 면적비 보존", "tab:green")

    # (c) 실측 위치 산포
    xs, hs, cs, ls = [], [], [], []
    for fn in REAL:
        rows = [r for r in real_pos[fn] if not r[4]]
        for lbl, col in [("좁음", "tab:blue"), ("넓음", "tab:orange")]:
            sub = [r[1] for r in rows if (r[3] <= 14) == (lbl == "좁음")]
            if sub:
                xs.append(f"{fn.split('_')[0]}\n{lbl}"); hs.append(np.median(sub))
                cs.append(col); ls.append(len(sub))
    ax[1, 0].bar(range(len(hs)), hs, color=cs, alpha=0.75)
    for i, (h, n) in enumerate(zip(hs, ls)):
        ax[1, 0].text(i, h, f" {h:.2f}\n n={n}", ha="center", va="bottom", fontsize=8)
    ax[1, 0].set_xticks(range(len(xs))); ax[1, 0].set_xticklabels(xs, fontsize=8)
    ax[1, 0].axhline(0.3, color="crimson", ls="--", lw=1.2, label="목표 0.3")
    ax[1, 0].set_ylabel("맵 내 위치 산포 std (cm$^{-1}$)")
    ax[1, 0].set_title("(c) 실측 — 같은 peak 위치의 재현성", fontsize=11)
    ax[1, 0].legend(fontsize=8)

    # (d) 실측 S/AS 온도
    k = 0
    for fn, col in zip(REAL, ["tab:purple", "tab:red", "tab:green"]):
        d = real_T[fn]
        for nu, (Tm, Ts, n) in sorted(d.items()):
            ax[1, 1].errorbar(k, Tm, yerr=Ts, fmt="o", color=col, capsize=4, ms=6)
            ax[1, 1].text(k, Tm + Ts + 4, f"{fn.split('_')[0]}\n{nu:.0f}", ha="center", fontsize=7)
            k += 1
    ax[1, 1].axhline(300, color="0.4", ls=":", lw=1.2, label="상온 300 K (참고)")
    ax[1, 1].set_xticks([]); ax[1, 1].set_ylabel("S/AS 면적비로 구한 온도 (K)")
    ax[1, 1].set_title("(d) 실측 — S/AS 온도 (오차막대 = 121 스펙트럼의 유효 쌍 산포)",
                       fontsize=11)
    ax[1, 1].legend(fontsize=8)

    fig.suptitle(f"Stage 2 (위치) · Stage 3 (면적)   —   {ckpt}, thr={thr}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = "eval_harness/_stage23_results.png"
    fig.savefig(out, dpi=130); print("saved", out)
    print(f"\n합성 위치오차 중앙: " + "  ".join(
        f"{b} {np.median(pos_by_snr[b]):.3f}" for b in BINS if b in pos_by_snr))
    print(f"합성 면적비 중앙  : " + "  ".join(
        f"{b} {np.median(area_by_snr[b]):.4f}" for b in BINS if b in area_by_snr))
    print("실측 온도(유효 쌍):")
    for fn, d in real_T.items():
        vals = ", ".join(f"{nu:.0f}cm-1 {Tm:.0f}±{Ts:.0f}K(n={n})"
                         for nu, (Tm, Ts, n) in sorted(d.items()))
        print(f"  {fn.split('_')[0]}: {vals or '없음'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "raman_peaknet.pth",
         float(sys.argv[2]) if len(sys.argv) > 2 else 0.80)
