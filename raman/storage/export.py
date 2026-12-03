"""내보내기·가져오기: 맵 레이어 CSV, 전체 스펙트럼 CSV, HDF5, 예전 Raw CSV 가져오기, MoS2 분석 연결."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..acquisition.plan import ScanPlan
from .scan_store import ScanStore


def layers_csv(builder, path, iz=None):
    plan = builder.plan
    xs, ys = plan.xs, plan.ys
    planes = range(builder.shape[0]) if iz is None else [iz]
    zrel = plan.z_rel if plan.order == "xy" else [0.0]
    names = builder.names()
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["X(um)", "Y(um)", "Z평면(기준 대비 um)"] + names)
        for k in planes:
            for iy, y in enumerate(ys):
                for ix, x in enumerate(xs):
                    w.writerow([f"{x:.4f}", f"{y:.4f}", f"{zrel[k]:.4f}"]
                               + [_fmt(builder.layers[n][k, iy, ix]) for n in names])


def spectra_csv(store: ScanStore, path, progress=None):
    """전체 스펙트럼을 한 줄에 한 스펙트럼으로 (X, Y, Z, 파수...). 단위별로 읽어 순서대로 쓴다."""
    waves = store.waves
    done = store.completed()
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["X(um)", "Y(um)", "Z(um)"] + [f"{v:.4f}" for v in waves])
        for n, i in enumerate(done):
            arrays, _ = store.load(i)
            sp = arrays["spectra"]
            if arrays["x"].size == 1 and sp.shape[0] > 1:       # Z 우선: 같은 XY의 Z 스윕
                xs = np.repeat(arrays["x"], sp.shape[0])
                ys = np.repeat(arrays["y"], sp.shape[0])
            else:
                xs, ys = arrays["x"], arrays["y"]
            for r in range(sp.shape[0]):
                w.writerow([f"{xs[r]:.4f}", f"{ys[r]:.4f}", f"{arrays['z'][r]:.4f}"]
                           + [f"{v:.2f}" for v in sp[r]])
            if progress:
                progress(n + 1, len(done))


def hdf5(store: ScanStore, path):
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("HDF5 내보내기에는 h5py가 필요합니다: pip install h5py") from exc
    with h5py.File(path, "w") as h:
        h.attrs["plan"] = str(store.plan)
        h.create_dataset("waves", data=store.waves)
        g = h.create_group("units")
        for i in store.completed():
            arrays, meta = store.load(i)
            u = g.create_group(f"{i:06d}")
            for k, v in arrays.items():
                u.create_dataset(k, data=v, compression="gzip")
            u.attrs["meta"] = str(meta)


def profile_csv(z, spectra, waves, signal, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Z(um)", "표면 신호"] + [f"{v:.4f}" for v in waves])
        for r in range(len(z)):
            sig = signal[r] if signal is not None else ""
            w.writerow([f"{z[r]:.4f}", _fmt(sig)] + [f"{v:.2f}" for v in spectra[r]])


def import_legacy_csv(csv_path, out_dir, name=None, progress=None):
    """예전 버전의 Raw_Hyperspectral_Data CSV(X,Y,Z,파수...)를 새 측정 폴더로 바꾼다 (XY 단일 평면)."""
    import pandas as pd
    head = pd.read_csv(csv_path, nrows=0, encoding="utf-8-sig")
    cols = list(head.columns)
    waves = np.array([float(c) for c in cols[3:]])
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    x, y, z = (df.iloc[:, i].to_numpy(float) for i in range(3))
    spectra = df.iloc[:, 3:].to_numpy(np.float32)
    xv, yv = np.unique(np.round(x, 6)), np.unique(np.round(y, 6))
    step_x = float(np.min(np.diff(xv))) if xv.size > 1 else 1.0
    step_y = float(np.min(np.diff(yv))) if yv.size > 1 else 1.0
    plan = ScanPlan(x=(float(xv[0]), float(xv[-1]), step_x), y=(float(yv[0]), float(yv[-1]), step_y),
                    name=name or Path(csv_path).stem)
    store = ScanStore.create(out_dir, plan.name, plan.to_dict(), {"imported_from": str(csv_path)}, waves)
    ix = np.rint((x - xv[0]) / step_x).astype(int)
    iy = np.rint((y - yv[0]) / step_y).astype(int)
    for u, row in enumerate(np.unique(iy)):
        m = iy == row
        store.commit(u, {"ix": ix[m], "iy": iy[m], "iz": np.zeros(m.sum(), int), "x": x[m], "y": y[m],
                         "z": z[m], "spectra": spectra[m]}, {"unit": u, "imported": True})
        if progress:
            progress(u + 1, len(np.unique(iy)))
    store.status("completed")
    return store


def mos2_layers(store: ScanStore, progress=None):
    """MoS2 두 피크 분석 (RTsetup mos2_analysis)을 저장된 XY 맵에 돌려 레이어를 돌려준다."""
    from ..analysis import mos2
    plan = ScanPlan.from_dict(store.plan)
    if plan.order != "xy":
        raise ValueError("MoS2 분석은 XY 맵에서만 할 수 있습니다.")
    xs_all, ys_all, zs_all, spec_all, gx, gy = [], [], [], [], [], []
    for _i, arrays, _m in store.iter_units():
        keep = arrays["iz"] == 0
        xs_all.append(arrays["x"][keep]); ys_all.append(arrays["y"][keep]); zs_all.append(arrays["z"][keep])
        spec_all.append(arrays["spectra"][keep]); gx.append(arrays["ix"][keep]); gy.append(arrays["iy"][keep])
    loaded = mos2.LoadedMap(path=str(store.path), coordinate_names=("X(um)", "Y(um)", "Z(um)"),
                            x=np.concatenate(xs_all), y=np.concatenate(ys_all), z=np.concatenate(zs_all),
                            shifts=np.asarray(store.waves, dtype=float),
                            spectra=np.concatenate(spec_all).astype(np.float32),
                            x_values=plan.xs, y_values=plan.ys,
                            row_grid_y=np.concatenate(gy), row_grid_x=np.concatenate(gx))
    cfg = mos2.AnalysisConfig()
    cb = (lambda f, msg: progress(f, msg)) if progress else None
    result = mos2.fit_map(mos2.prepare_map(loaded, cfg, cb), cb)
    out = {}
    for key, label in (("delta", "MoS2 Δ(A−E)"), ("layer", "MoS2 층수 코드"), ("center_e", "MoS2 E 위치"),
                       ("center_a", "MoS2 A 위치"), ("r2", "MoS2 R²"), ("snr", "MoS2 SNR")):
        out[label] = result.grid(key, mask_invalid=key not in ("layer",)).astype(np.float32)[None, :, :]
    return out, mos2.summary_text(result)


def _fmt(v):
    try:
        return "" if v is None or not np.isfinite(v) else f"{float(v):.6g}"
    except TypeError:
        return str(v)
