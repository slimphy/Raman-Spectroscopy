"""
'SiC 615 넓은 함몰 = 장비 아티팩트' 주장의 검증 — 결론: 함몰은 없다(배경 추정 오류였다).

무엇을 보여주는가:
  (a) gaussian_filter1d(y, 150)를 배경으로 쓰면, 강한 peak의 세기가 +-수백 cm-1로 번져
      배경이 데이터보다 훨씬 위로 뜬다. 그래서 멀쩡한 구간이 '깊은 함몰'처럼 보인다.
  (b) arpls 배경으로 보면 함몰이 없고, SiC 615~620은 오히려 작은 실재 봉우리다.
  (c) 같은 파수축의 다른 시료들에 공통 구조가 없다 -> 장비 기원 근거 없음.
"""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.family"] = "Malgun Gothic"   # 한글 라벨
matplotlib.rcParams["axes.unicode_minus"] = False
from scipy.ndimage import gaussian_filter1d

import methods as M
from validate_new_data import load_map

BASE = "260807-ML학습데이터/"
FILES = ["SiC_20x20map_100ms_sucface.csv", "Si_20x20map_100ms.csv",
         "Ga2O3_20x20map_100ms.csv", "GaN_on_Si_20x20map_100ms.csv"]
LO, HI = 520.0, 760.0


def main():
    data = {}
    for fn in FILES:
        x, Y = load_map(BASE + fn)
        ym = Y.mean(0)                      # 맵 121개 평균 (노이즈 감소)
        data[fn] = (x, ym, gaussian_filter1d(ym, 150), M.arpls_baseline(ym, lam=1e7))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    x, ym, g150, arp = data[FILES[0]]
    m = (x >= LO) & (x <= HI)

    ax[0].plot(x[m], ym[m], color="0.25", lw=1.2, label="SiC 맵 평균")
    ax[0].plot(x[m], g150[m], color="crimson", lw=1.8, ls="--",
               label="gaussian_filter1d(y,150)  ← 잘못된 배경")
    ax[0].plot(x[m], arp[m], color="tab:blue", lw=1.8, label="arpls  ← 올바른 배경")
    ax[0].fill_between(x[m], ym[m], g150[m], color="crimson", alpha=0.12)
    ax[0].set_title("(a) '함몰'의 정체 = 배경이 뜬 것\n붉은 배경은 데이터보다 위에 있다")
    ax[0].legend(fontsize=8); ax[0].set_ylabel("intensity")

    for fn, c in zip(FILES[:2], ["tab:red", "tab:green"]):
        x, ym, g150, arp = data[fn]
        ax[1].plot(x[m], (ym - arp)[m] / max((ym - arp)[m].max(), 1e-9),
                   lw=1.4, color=c, label=fn.split("_")[0])
    ax[1].axvline(619.7, color="k", ls=":", lw=1)
    ax[1].set_title("(b) arpls 제거 후: 함몰 없음\nSiC 619 부근은 '작은 실재 봉우리'")
    ax[1].legend(fontsize=8); ax[1].set_ylabel("baseline 제거 후 (각자 최대=1)")

    for fn, c in zip(FILES, ["tab:red", "tab:green", "tab:purple", "tab:orange"]):
        x, ym, g150, arp = data[fn]
        ax[2].plot(x[m], (ym / np.clip(arp, 1e-9, None))[m], lw=1.3, color=c,
                   label=fn.split("_")[0])
    ax[2].axvline(619.7, color="k", ls=":", lw=1)
    ax[2].axhline(1.0, color="0.6", lw=0.8)
    ax[2].set_yscale("log")
    ax[2].set_title("(c) 4개 시료 공통 구조 없음\n(모두 배경 위 = 함몰 아님)")
    ax[2].legend(fontsize=8); ax[2].set_ylabel("평균 / 배경 (비율, log)")

    for a in ax:
        a.set_xlabel("Raman shift (cm$^{-1}$)"); a.set_xlim(LO, HI)
    fig.tight_layout()
    out = "eval_harness/_baseline_artifact_check.png"
    fig.savefig(out, dpi=130)
    print("saved", out)

    print(f"\n{'시료':10s} {'619.7 비율':>10} {'520~760 최소비율':>18}")
    for fn in FILES:
        x, ym, g150, arp = data[fn]
        r = ym / np.clip(arp, 1e-9, None)
        j = int(np.argmin(np.abs(x - 619.7)))
        w = (x > LO) & (x < HI)
        k = np.where(w)[0][int(np.argmin(r[w]))]
        print(f"{fn.split('_')[0]:10s} {r[j]:10.3f} {r[k]:12.3f} @ {x[k]:6.1f}")


if __name__ == "__main__":
    main()
