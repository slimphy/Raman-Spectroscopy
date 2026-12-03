"""저장 단위(줄·포인트)로부터 맵 레이어를 만든다. 측정 중 실시간 표시와 데이터 탭 재분석이 같이 쓴다.

XY 우선: 레이어 배열은 (Z평면, Y, X).
    전체 강도(스펙트럼 최대), 적용 Z, 분석 항목(온도·채널·수식) 값
Z 우선 : 레이어 배열은 (1, Y, X).
    표면 Z, 계면 Z, 두께, 표면 찾음(1/0), 기준 Z, 전체 강도(스윕 중 최대),
    분석 항목 값 — 표면 Z에 가장 가까운 스윕 지점의 스펙트럼으로 계산 (표면을 못 찾으면 가장 센 지점)
"""

from __future__ import annotations

import numpy as np

from ..analysis.spectral import compute_values, preprocess


class MapBuilder:
    def __init__(self, plan, waves, items, laser_nm=532.0, preprocess_opts=None, dark=None):
        self.plan = plan
        self.waves = np.asarray(waves, dtype=float)
        self.items = list(items)
        self.laser_nm = laser_nm
        self.pre = dict(preprocess_opts or {})
        self.dark = None if dark is None else np.asarray(dark, dtype=np.float32)
        self.z_first = plan.order == "z"
        self.shape = plan.shape
        names = (["표면 Z", "계면 Z", "두께", "표면 찾음", "기준 Z", "전체 강도"] if self.z_first
                 else ["전체 강도", "적용 Z"])
        names += [self._item_layer(it) for it in self.items]
        self.layers = {n: np.full(self.shape, np.nan, dtype=np.float32) for n in names}
        self.locator = {}   # (iz, iy, ix) -> (unit, row)
        self.units = 0

    @staticmethod
    def _item_layer(it):
        kind = {"temp": "온도", "channel": "채널", "formula": "수식"}.get(it["kind"], it["kind"])
        return f"{it['name']} ({kind})"

    def _prep(self, spec):
        s = np.asarray(spec, dtype=np.float64)
        if self.dark is not None and self.dark.shape == s.shape:
            s = s - self.dark
        return preprocess(s, self.pre) if self.pre else s

    def _put_items(self, idx, spec):
        vals = compute_values(self.items, self.waves, spec, self.laser_nm)
        for it in self.items:
            self.layers[self._item_layer(it)][idx] = vals.get(it["uid"], np.nan)

    def add_unit(self, unit, arrays, meta):
        self.units += 1
        spectra = arrays["spectra"]
        if self.z_first:
            ix, iy = int(arrays["ix"][0]), int(arrays["iy"][0])
            idx = (0, iy, ix)
            self.locator[idx] = (unit, None)
            L = self.layers
            L["표면 Z"][idx] = meta.get("surface_z", np.nan)
            L["계면 Z"][idx] = meta.get("interface_z", np.nan)
            L["두께"][idx] = meta.get("thickness", np.nan)
            L["표면 찾음"][idx] = 1.0 if meta.get("surface_ok") else 0.0
            L["기준 Z"][idx] = meta.get("ref_z", np.nan)
            tot = spectra.max(axis=1)
            L["전체 강도"][idx] = float(np.max(tot))
            z = arrays["z"]
            sz = meta.get("surface_z")
            k = int(np.argmin(np.abs(z - sz))) if sz is not None and np.isfinite(sz) else int(np.argmax(tot))
            if self.items:
                self._put_items(idx, self._prep(spectra[k]))
            return [idx]
        out = []
        for r in range(len(arrays["ix"])):
            idx = (int(arrays["iz"][r]), int(arrays["iy"][r]), int(arrays["ix"][r]))
            self.locator[idx] = (unit, r)
            spec = self._prep(spectra[r])
            self.layers["전체 강도"][idx] = float(np.max(spec))
            self.layers["적용 Z"][idx] = float(arrays["z"][r])
            if self.items:
                self._put_items(idx, spec)
            out.append(idx)
        return out

    def names(self):
        return list(self.layers)

    @classmethod
    def from_store(cls, store, items, laser_nm=532.0, preprocess_opts=None, progress=None, cancel=None):
        from ..acquisition.plan import ScanPlan
        plan = ScanPlan.from_dict(store.plan)
        dark = store.meta.get("dark")
        b = cls(plan, store.waves, items, laser_nm, preprocess_opts, dark)
        done = store.completed()
        for n, i in enumerate(done):
            if cancel is not None and cancel():
                break
            arrays, meta = store.load(i)
            b.add_unit(i, arrays, meta)
            if progress is not None:
                progress(n + 1, len(done))
        return b
