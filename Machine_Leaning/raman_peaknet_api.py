"""
Raman PeakNet — 외부 프로그램 통합용 API.

스펙트럼 하나(또는 여러 개)를 넣으면 peak 목록을 돌려준다.
내부 구현(모델 구조, 디코딩, 면적 적합)은 감추고, 실무에 필요한 것만 노출한다.

    from raman_peaknet_api import RamanPeakNet
    net = RamanPeakNet()                      # 모델 1회 로드 (재사용할 것)
    res = net.analyze(x, y)                   # x: 파수(cm-1), y: 세기
    for p in res["peaks"]:
        print(p["center"], p["height"], p["area"], p["fwhm"], p["confidence"])

자세한 사용법·주의사항은 `통합_가이드.md` 참조.
"""
from __future__ import annotations

import os
import sys
import hashlib

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_HARNESS = os.path.join(_HERE, "eval_harness")
if _HARNESS not in sys.path:
    sys.path.insert(0, _HARNESS)

import torch                                        # noqa: E402
import methods as _M                                # noqa: E402
import ml_predictor as _ML                          # noqa: E402
from synth import voigt_fwhm as _voigt_fwhm         # noqa: E402
from synth import temperature_from_ratio as _T_from_ratio   # noqa: E402

__all__ = ["RamanPeakNet", "DEFAULT_CKPT", "DEFAULT_MODEL_SHA256",
           "INSTRUMENT_FWHM", "LASER_CM"]

DEFAULT_CKPT = os.path.join(_HERE, "raman_peaknet.pth")
INSTRUMENT_FWHM = _M.INSTRUMENT_GAUSS_FWHM      # 장비 Gaussian 응답 FWHM (cm-1)
INSTRUMENT_LOR = _M.INSTRUMENT_LOR_FWHM
LASER_CM = 18797.0                              # 532 nm
DEFAULT_MODEL_SHA256 = "39e2db0c6e4271e1dcf908fd248f49c64fb2ba5208db8f4b40ffb9e150e042e7"


class RamanPeakNet:
    """학습된 PeakNet으로 라만 스펙트럼의 peak을 검출·정량한다.

    Parameters
    ----------
    ckpt : str
        체크포인트 경로. 기본 `raman_peaknet.pth`.
    device : {"cuda", "cpu", None}
        None이면 CUDA가 있으면 CUDA.
    thr : float
        검출 확신도 임계(0~1). 기본 0.80 — 표준격자 변환 후 실측 맵으로 보정한 값이다.
        높이면 검출이 줄고, 0.85 이상에서는 강한 peak도 놓치기 시작한다.
    split_snr : float or None
        None(기본)이면 끔. 값을 주면 그 SNR 이상인 강한 peak에 한해
        고전 최소자승으로 겹친 doublet 분리를 재확인한다(권장값 161).
        일반 처리에서는 오검출이 늘므로, 특정 peak을 겨냥한 분석에만 켤 것.
    grid_mode : {"auto", "strict", "native"}
        기본 auto. 학습 격자(0.90354 cm-1/점)와 다른 입력을 내부 보간한다.
    laser_nm : float
        온도 계산에 사용할 레이저 파장. 기본 532 nm.
    response_ratio : float or callable or None
        장비의 AS/S 상대 분광감도. None이면 온도는 미교정값으로 표시된다.
    """

    def __init__(self, ckpt: str = DEFAULT_CKPT, device: str | None = None,
                 thr: float = _ML.DEFAULT_THR, split_snr: float | None = None,
                 grid_mode: str = "auto", laser_nm: float = 532.0,
                 response_ratio=None, broad_thr: float | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _ML.load_model(ckpt, device=self.device)
        self.thr = float(thr)
        self.broad_thr = float(thr if broad_thr is None else broad_thr)
        self.split_snr = split_snr
        self.grid_mode = grid_mode
        self.laser_nm = float(laser_nm)
        self.laser_cm = 1e7 / self.laser_nm
        self.response_ratio = response_ratio
        self.ckpt = ckpt
        with open(ckpt, "rb") as f:
            self.model_sha256 = hashlib.sha256(f.read()).hexdigest()
        self.model_version = ("s7" if self.model_sha256 == DEFAULT_MODEL_SHA256
                              else os.path.basename(ckpt))

    # ------------------------------------------------------------------
    def analyze(self, x, y, reconstruct: bool = False) -> dict:
        """스펙트럼 하나를 분석한다.

        Parameters
        ----------
        x : (N,) array — 파수 (cm-1). 오름/내림 아무 순서나 가능(내부에서 정렬).
        y : (N,) array — 세기 (원자료 그대로. 배경 제거·평활화 하지 말 것).
        reconstruct : bool — True면 장비 응답을 제거한 재구성 스펙트럼도 반환.

        Returns
        -------
        dict
            peaks : list[dict]  center, height, area, fwhm, fwhm_intrinsic,
                                confidence, snr, qc
            noise : float       추정 노이즈 표준편차
            x, y  : 정렬된 입력
            recon : (N,) array  reconstruct=True 일 때만
            grid, model, warnings : 입력·모델 추적정보와 품질 경고
        """
        r = _ML.predict_peaks(
            self.model, self.device, x, y, thr=self.thr, mirror_assist=True,
            thr_broad=self.broad_thr, split_snr=self.split_snr, fit_amplitudes=True,
            tie_mirror_widths=True, grid_mode=self.grid_mode)
        x, y = r["grid"]["x"], r["grid"]["y"]
        A, C, G = r["A"], r["C"], r["G"]
        noise = r["noise"]

        peaks = []
        recon = np.zeros_like(y)
        if len(C):
            for a, c, g, cf in zip(A, C, G, r["confidence"]):
                fw = float(_voigt_fwhm(INSTRUMENT_FWHM, 2.0 * g))
                fi = max(2.0 * g - INSTRUMENT_LOR, 0.0)     # 장비 성분 제거한 고유 선폭
                h = float(a) * float(
                    _ML.voigt_profile(0.0, INSTRUMENT_FWHM / _ML._FWHM, max(g, 1e-9)))
                snr = h / max(noise, 1e-12)
                qc = []
                if cf < self.thr:
                    qc.append("mirror_assisted")
                if snr < 10:
                    qc.append("low_snr")
                if fw > _ML.BROAD_FWHM_CM:
                    qc.append("broad_center_uncertain")
                if min(c - x[0], x[-1] - c) < 2 * INSTRUMENT_FWHM:
                    qc.append("near_range_edge")
                peaks.append(dict(center=float(c), height=h, area=float(a),
                                  fwhm=fw, fwhm_intrinsic=float(fi),
                                  confidence=float(cf), snr=float(snr), qc=qc))
            if reconstruct:
                recon = _M.render_intrinsic(x, np.asarray(A), np.asarray(C), np.asarray(G),
                                            r["envelope"], noise)
        warnings = []
        if r["grid"]["resampled"]:
            warnings.append("input_grid_resampled")
        warnings.append("intrinsic_fwhm_assumes_psf_8cm-1")
        out = dict(peaks=peaks, noise=noise, x=x, y=y,
                   grid={k: v for k, v in r["grid"].items()
                         if k not in {"x", "y", "x_model", "y_model"}},
                   warnings=warnings,
                   model=dict(version=self.model_version, sha256=self.model_sha256,
                              threshold=self.thr, instrument_fwhm=INSTRUMENT_FWHM,
                              broad_threshold=self.broad_thr, laser_nm=self.laser_nm))
        if reconstruct:
            out["recon"] = recon
        return out

    # ------------------------------------------------------------------
    def analyze_map(self, x, Y, progress=None) -> list:
        """맵(여러 스펙트럼)을 순차 분석. Y: (M, N)."""
        x = np.asarray(x, float)
        Y = np.asarray(Y, float)
        if x.ndim != 1 or Y.ndim != 2:
            raise ValueError("x must be 1-D and Y must be a 2-D (spectra, points) array")
        if Y.shape[1] != len(x):
            raise ValueError(f"Y has {Y.shape[1]} points per spectrum, x has {len(x)}")
        out = []
        for i in range(Y.shape[0]):
            out.append(self.analyze(x, Y[i]))
            if progress is not None:
                progress(i + 1, Y.shape[0])
        return out

    # ------------------------------------------------------------------
    def temperature(self, peaks, tol: float = 3.0, min_shift: float = 200.0,
                    response_ratio=None, wavenumber_offset: float | None = None,
                    min_pair_snr: float | None = 10.0) -> list:
        """Stokes/anti-Stokes 쌍의 면적비로 온도를 구한다.

        측정 파수축의 zero-point 오프셋을 강한 쌍에서 자동 추정해 보정한다.
        기본적으로 양쪽 peak의 SNR이 10 이상인 쌍만 사용한다.
        `min_pair_snr=None`으로 두면 이 필터를 끌 수 있다.
        반환: [{shift, T, area_ratio, stokes, anti}] (shift 는 보정된 진짜 라만 shift)
        """
        C = np.array([p["center"] for p in peaks], float)
        A = np.array([p["area"] for p in peaks], float)
        if len(C) < 2:
            return []
        conf = np.array([p.get("confidence", 1.0) for p in peaks], float)
        snr = np.array([p.get("snr", np.inf) for p in peaks], float)
        eligible = (A > 0) & np.isfinite(A)
        if min_pair_snr is not None:
            eligible &= snr >= float(min_pair_snr)
        pairs = [(i, j) for i in np.where(C > 50)[0] for j in np.where(C < -50)[0]
                 if eligible[i] and eligible[j] and abs(C[i] + C[j]) < 30.0]
        if wavenumber_offset is not None:
            off = float(wavenumber_offset)
            offset_source = "provided"
        elif pairs:
            offs = np.array([(C[i] + C[j]) / 2.0 for i, j in pairs])
            weights = np.array([
                np.sqrt(max(A[i] * A[j], 0.0)) * np.sqrt(max(conf[i] * conf[j], 0.0))
                for i, j in pairs])
            order = np.argsort(offs); offs, weights = offs[order], weights[order]
            off = float(offs[np.searchsorted(np.cumsum(weights), 0.5 * weights.sum())]) \
                if weights.sum() > 0 else float(np.median(offs))
            offset_source = "estimated_from_pairs"
        else:
            off = 0.0
            offset_source = "assumed_zero"
        response = self.response_ratio if response_ratio is None else response_ratio
        res = []
        for k, c in enumerate(C):
            if c - off < min_shift or not eligible[k]:
                continue
            j = int(np.argmin(np.abs(C - (2 * off - c))))
            if abs(C[j] - (2 * off - c)) > tol or not eligible[j]:
                continue
            shift = float(c - off)
            measured_ratio = float(A[j] / A[k])
            correction = (float(response(shift)) if callable(response)
                          else float(response) if response is not None else 1.0)
            corrected_ratio = measured_ratio / max(correction, 1e-12)
            T = _T_from_ratio(shift, corrected_ratio, laser_cm=self.laser_cm)
            if np.isfinite(T) and T > 0:
                qc = [] if response is not None else ["uncalibrated_spectral_response"]
                if offset_source == "assumed_zero":
                    qc.append("wavenumber_offset_assumed_zero")
                res.append(dict(shift=shift, T=float(T), area_ratio=measured_ratio,
                                corrected_area_ratio=corrected_ratio,
                                response_ratio=correction,
                                calibrated=response is not None,
                                min_pair_snr=min_pair_snr,
                                wavenumber_offset=off, offset_source=offset_source,
                                stokes=float(c), anti=float(C[j]), qc=qc))
        return res
