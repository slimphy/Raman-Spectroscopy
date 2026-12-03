"""맵핑 엔진을 시뮬레이션 장비로 끝까지 돌려 본다 (실장비 없이 경로·저장·재개·재측정 검증)."""
import threading

import numpy as np
import pytest

from raman.acquisition.engine import ScanEngine
from raman.acquisition.plan import ScanPlan, xy_lines
from raman.acquisition.zsurface import ZSurfaceModel
from raman.config import normalize_setup
from raman.hardware.sim import SimCamera, SimStage, SimWorld
from raman.storage.scan_store import ScanStore


def rig(**limits):
    w = SimWorld()
    cam, st = SimCamera(w), SimStage(w, max_speed=50000)
    cam.connect(); st.connect()
    setup = normalize_setup({"caps": {"x_trigger_out": True, "y_trigger_out": True, "z_trigger_out": True},
                             "limits": {"max_speed_um_s": 50000, "fly_margin_s": 0.004, **limits}})
    return w, cam, st, setup


def run(plan, tmp_path, w, cam, st, setup, stop_after=None):
    store = ScanStore.create(tmp_path, plan.name, plan.to_dict(), {}, w.shift_axis)
    stop = threading.Event()
    units = []

    def on_unit(i, arrays, meta):
        units.append((i, arrays, meta))
        if stop_after and len(units) >= stop_after:
            stop.set()
    eng = ScanEngine(plan, cam, st, store, setup, w.shift_axis, on_unit=on_unit, stop_event=stop)
    return eng.run(), store, units, eng


def base_plan(**kw):
    p = dict(x=(0.0, 4.0, 1.0), y=(0.0, 2.0, 1.0), exposure=0.002, travel_speed=20000.0, settle_s=0.0)
    p.update(kw)
    return ScanPlan(**p)


@pytest.mark.parametrize("mode", ["sw", "fly", "hwstep"])
@pytest.mark.parametrize("fast", ["x", "y"])
def test_xy_modes_fill_every_point(tmp_path, mode, fast):
    w, cam, st, setup = rig()
    plan = base_plan(mode=mode, fast_axis=fast)
    outcome, store, units, _ = run(plan, tmp_path, w, cam, st, setup)
    assert outcome == "completed"
    seen = np.zeros((3, 5), bool)
    for i, arrays, meta in units:
        assert arrays["spectra"].shape == (len(arrays["ix"]), w.n_pix)
        seen[arrays["iy"], arrays["ix"]] = True
        # 저장된 X·Y가 인덱스와 일치
        assert np.allclose(arrays["x"], plan.xs[arrays["ix"]])
        assert np.allclose(arrays["y"], plan.ys[arrays["iy"]])
    assert seen.all()
    assert store.completed() == list(range(len(xy_lines(plan))))


def test_fly_spectra_follow_position(tmp_path):
    """fly에서 프레임 순서가 위치와 맞는지: 시료 패턴(위치마다 다른 Si 세기)과 비교."""
    w, cam, st, setup = rig()
    plan = base_plan(mode="fly", x=(-20.0, 20.0, 4.0), y=(0.0, 0.0, 1.0), z_fixed=1.5)
    _, _, units, _ = run(plan, tmp_path, w, cam, st, setup)
    _, arrays, _ = units[0]
    m = (w.shift_axis > 515) & (w.shift_axis < 526)
    measured = arrays["spectra"][:, m].sum(axis=1)
    expected = np.array([w.pattern(x, 0.0) for x in arrays["x"]])
    assert np.corrcoef(measured, expected)[0, 1] > 0.9


def test_dropped_triggers_cause_retry_then_success(tmp_path):
    w, cam, st, setup = rig(fly_margin_s=0.001)
    # 카메라가 알려 주는 최소 트리거 간격(2 ms)보다 실제 간격(노출 2 + 판독 6 ms)이 길어
    # 첫 시도에서 프레임을 놓친다 → 엔진이 속도를 낮춰 다시 찍어야 한다.
    cam.readout_s = 0.006
    cam.min_trigger_interval = lambda: 0.002
    plan = base_plan(mode="fly", retries=4)
    outcome, _, units, eng = run(plan, tmp_path, w, cam, st, setup)
    assert outcome == "completed"
    assert any(m["attempts"] > 1 for _, _, m in units)
    assert eng.speed_factor < 1.0


def test_stop_and_resume(tmp_path):
    w, cam, st, setup = rig()
    plan = base_plan(mode="sw", y=(0.0, 4.0, 1.0))
    outcome, store, units, _ = run(plan, tmp_path, w, cam, st, setup, stop_after=2)
    assert outcome == "stopped"
    first = store.completed()
    assert 2 <= len(first) < 5
    eng = ScanEngine(plan, cam, st, ScanStore(store.path), setup, w.shift_axis)
    assert eng.run() == "completed"
    assert store.completed() == list(range(5))


def test_surface_correction_applies_z(tmp_path):
    w, cam, st, setup = rig()
    surf = ZSurfaceModel("plane")
    surf.fit([0, 4, 0, 4], [0, 0, 2, 2], [1.0, 1.4, 1.0, 1.4])
    plan = base_plan(mode="sw", z_ref="surface", surface_model=surf.to_dict(), z_offset=-0.5)
    _, _, units, _ = run(plan, tmp_path, w, cam, st, setup)
    for _, arrays, _ in units:
        expect = np.round((1.0 + 0.1 * arrays["x"] - 0.5) / 0.1) * 0.1
        assert np.allclose(arrays["z"], expect)


@pytest.mark.parametrize("mode", ["sw", "fly"])
def test_z_first_tracks_transparent_surface(tmp_path, mode):
    w, cam, st, setup = rig()
    plan = base_plan(mode=mode, order="z", z_ref="track", x=(0.0, 2.0, 1.0), y=(0.0, 1.0, 1.0),
                     z_sweep=(-5.0, 10.0, 0.5), track_start=1.0, track_max_jump=3.0,
                     surface_rule={"method": "rise", "band": [776.0, 30.0], "min_contrast": 0.2})
    outcome, _, units, _ = run(plan, tmp_path, w, cam, st, setup)
    assert outcome == "completed"
    for _, arrays, meta in units:
        x, y = arrays["x"][0], arrays["y"][0]
        assert meta["surface_ok"], meta["surface_reason"]
        assert abs(meta["surface_z"] - w.surface_z(x, y)) < 0.6
        assert np.all(np.diff(arrays["z"]) > 0)


def test_z_first_opaque_peak(tmp_path):
    w, cam, st, setup = rig()
    plan = base_plan(mode="sw", order="z", z_ref="fixed", z_fixed=1.5, x=(0.0, 1.0, 1.0), y=(0.0, 0.0, 1.0),
                     z_sweep=(-6.0, 6.0, 0.5),
                     surface_rule={"method": "peak", "band": [520.7, 14.0], "min_contrast": 0.2})
    _, _, units, _ = run(plan, tmp_path, w, cam, st, setup)
    for _, arrays, meta in units:
        assert abs(meta["surface_z"] - w.surface_z(arrays["x"][0], arrays["y"][0])) < 0.5


def test_mode_without_trigger_is_rejected(tmp_path):
    w, cam, st, setup = rig()
    setup["caps"]["x_trigger_out"] = False
    plan = base_plan(mode="fly")
    with pytest.raises(Exception):
        run(plan, tmp_path, w, cam, st, setup)
