import csv

import numpy as np

from raman.analysis.spectral import compute_values, eval_formula, quadratic_axis, temperature
from raman.storage.export import import_legacy_csv, layers_csv, spectra_csv
from raman.storage.maps import MapBuilder
from raman.storage.scan_store import ScanStore
from tests.test_engine import base_plan, rig, run

ITEMS = [{"uid": 1, "kind": "temp", "name": "T1", "center": 520.7, "width": 20.0, "bg": [100.0, 60.0]},
         {"uid": 2, "kind": "channel", "name": "Si", "center": 520.7, "width": 14.0, "mode": "integrate"},
         {"uid": 3, "kind": "channel", "name": "B", "center": 960.0, "width": 40.0, "mode": "integrate"},
         {"uid": 4, "kind": "formula", "name": "비", "expr": "{Si} / {B}"}]


def test_map_builder_from_store_and_exports(tmp_path):
    w, cam, st, setup = rig()
    plan = base_plan(mode="sw", z_fixed=1.5)
    run(plan, tmp_path / "data", w, cam, st, setup)
    store = ScanStore(next((tmp_path / "data").iterdir()))
    b = MapBuilder.from_store(store, ITEMS)
    assert b.layers["전체 강도"].shape == (1, 3, 5)
    assert np.isfinite(b.layers["Si (채널)"]).all()
    t = b.layers["T1 (온도)"][0]
    truth = np.array([[w.temperature_c(x, y) for x in plan.xs] for y in plan.ys])
    assert np.nanmax(np.abs(t - truth)) < 8, (t, truth)
    ratio = b.layers["비 (수식)"]
    assert np.allclose(ratio, b.layers["Si (채널)"] / b.layers["B (채널)"], rtol=1e-4)

    layers_csv(b, tmp_path / "layers.csv")
    rows = list(csv.reader(open(tmp_path / "layers.csv", encoding="utf-8-sig")))
    assert len(rows) == 1 + 15 and rows[0][:2] == ["X(um)", "Y(um)"]
    spectra_csv(store, tmp_path / "spectra.csv")
    back = import_legacy_csv(tmp_path / "spectra.csv", tmp_path / "imported")
    b2 = MapBuilder.from_store(back, ITEMS)
    assert np.allclose(b2.layers["Si (채널)"], b.layers["Si (채널)"], rtol=1e-3)


def test_z_first_layers(tmp_path):
    w, cam, st, setup = rig()
    plan = base_plan(mode="sw", order="z", z_ref="fixed", z_fixed=1.5, x=(0.0, 1.0, 1.0), y=(0.0, 0.0, 1.0),
                     z_sweep=(-5.0, 12.0, 0.5),
                     surface_rule={"method": "rise", "band": [776.0, 30.0], "min_contrast": 0.2})
    run(plan, tmp_path, w, cam, st, setup)
    store = ScanStore(next(tmp_path.iterdir()))
    b = MapBuilder.from_store(store, ITEMS)
    assert np.all(b.layers["표면 찾음"] == 1)
    th = b.layers["두께"][0, 0, :]
    assert np.all(np.abs(th - 6.0) < 1.5), th


def test_formula_is_safe():
    assert eval_formula("{a} * 2 + 1", {"a": 3}) == 7
    assert np.isnan(eval_formula("__import__('os').system('x')", {}))
    assert np.isnan(eval_formula("{missing} + 1", {}))


def test_temperature_formula_matches_known_ratio():
    x = np.linspace(-700, 1100, 2000)
    tk = 350.0
    v0, vm = 1e7 / 532.0, 520.7
    k = ((v0 + vm) / (v0 - vm)) ** 4
    ratio = k * np.exp(-1.43877 * vm / tk)
    y = 100 + 1000 / (1 + ((x - vm) / 3) ** 2) + 1000 * ratio / (1 + ((x + vm) / 3) ** 2)
    t = temperature(x, y, vm, 20.0, bg=(100.0, 60.0))
    assert abs(t - (tk - 273.15)) < 3


def test_quadratic_axis_monotonic():
    ax = quadratic_axis([2052, 1456, 2616], [532.0, 547.14, 517.68], 532.0, 4096)
    assert abs(ax[2052]) < 1.0 and np.all(np.diff(ax) < 0)
