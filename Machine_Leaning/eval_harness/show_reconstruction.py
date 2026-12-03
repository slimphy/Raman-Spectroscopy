"""
ML이 검출한 파라미터로 '다시 그린' 스펙트럼 (분석-합성 결과).

원본과 무엇이 다른가:
  - 노이즈·배경이 없다 (성분에서 렌더링하므로 원천적으로 못 섞인다)
  - 장비 응답(Gaussian 8.0 ⊗ Lorentzian 0.5)을 제거해 **고유 선폭**으로 좁혀져 있다
  - 면적은 보존된다

사용: python eval_harness/show_reconstruction.py [ckpt] [thr]
"""
from __future__ import annotations
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.family"] = "Malgun Gothic"
matplotlib.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, __file__.rsplit("eval_harness", 1)[0])
from raman_peaknet_api import RamanPeakNet          # noqa: E402
import methods as M                                 # noqa: E402
from validate_new_data import load_map              # noqa: E402

FILES = [("Ga2O3_20x20map_100ms.csv", (300, 800)),
         ("SiC_20x20map_100ms_sucface.csv", (600, 1050)),
         ("Si_20x20map_100ms.csv", (450, 600)),
         ("GaN_on_Si_20x20map_100ms.csv", (480, 800))]


def main(ckpt="raman_peaknet.pth", thr=0.80, idx=0):
    net = RamanPeakNet(ckpt=ckpt, thr=thr)
    fig, ax = plt.subplots(len(FILES), 2, figsize=(15, 3.3 * len(FILES)))
    for row, (fn, zoom) in enumerate(FILES):
        x, Y = load_map("260807-ML학습데이터/" + fn)
        y = Y[idx]
        r = net.analyze(x, y, reconstruct=True)
        raw = np.clip(y - M.arpls_baseline(y, lam=1e5), 0, None)
        rec = r["recon"]
        pk = sorted(r["peaks"], key=lambda p: -p["height"])

        for col, xl in enumerate([(x.min(), x.max()), zoom]):
            a = ax[row, col]
            a.plot(x, raw, lw=0.7, color="0.45", label="원본 (배경 제거)")
            a.plot(x, rec, lw=1.3, color="crimson", label="ML 재구성 (장비응답 제거)")
            a.set_xlim(*xl)
            m = (x >= xl[0]) & (x <= xl[1])
            top = max(raw[m].max(), rec[m].max()) if m.any() else 1.0
            a.set_ylim(-0.03 * top, 1.12 * top)
            if col == 0:
                a.set_ylabel("intensity")
                a.set_title(f"{fn.replace('_20x20map', '').replace('.csv', '')}  "
                            f"— 검출 {len(r['peaks'])}개", fontsize=10)
                if row == 0:
                    a.legend(fontsize=8, loc="upper left")
            else:
                a.set_title("확대 — 선폭 축소 확인", fontsize=10)
                for p in pk[:4]:
                    if xl[0] <= p["center"] <= xl[1]:
                        a.annotate(f"{p['center']:.0f}\n{p['fwhm']:.1f}→{p['fwhm_intrinsic']:.1f}",
                                   (p["center"], p["height"]), fontsize=7.5,
                                   ha="center", va="bottom", color="crimson")
    for a in ax[-1]:
        a.set_xlabel("Raman shift (cm$^{-1}$)")
    fig.suptitle("ML 재구성 스펙트럼 — 원본 대비 (숫자는 측정 FWHM → 고유 FWHM, cm$^{-1}$)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out = "eval_harness/_reconstruction.png"
    fig.savefig(out, dpi=130)
    print("saved", out)
    for fn, _ in FILES:
        x, Y = load_map("260807-ML학습데이터/" + fn)
        r = net.analyze(x, Y[idx])
        pk = sorted(r["peaks"], key=lambda p: -p["height"])[:3]
        print(f"  {fn.split('_')[0]:>7}: " + ",  ".join(
            f"{p['center']:.1f} FWHM {p['fwhm']:.1f}→{p['fwhm_intrinsic']:.1f}" for p in pk))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "raman_peaknet.pth",
         float(sys.argv[2]) if len(sys.argv) > 2 else 0.80)
