import numpy as np
import pytest

from raman.analysis.surface import demo_profile, detect_surface


@pytest.mark.parametrize("method", ["peak", "rise", "fall"])
@pytest.mark.parametrize("true_z", [-2.0, 0.0, 3.5])
def test_finds_surface_within_half_step(method, true_z):
    z = np.arange(-5.0, 15.0 + 1e-9, 0.5)  # 비대칭 범위 -5 ~ +15
    y = demo_profile(z, method, surface=true_z, rng=np.random.default_rng(3))
    r = detect_surface(z, y, method)
    assert r.ok, r.reason
    assert abs(r.z - true_z) < 0.5


def test_order_does_not_matter():
    z = np.arange(-5.0, 15.0 + 1e-9, 0.5)
    y = demo_profile(z, "rise", surface=2.0)
    a = detect_surface(z, y, "rise").z
    b = detect_surface(z[::-1], y[::-1], "rise").z
    assert a == pytest.approx(b)


def test_flat_signal_fails_with_reason():
    z = np.linspace(0, 10, 21)
    r = detect_surface(z, np.ones_like(z) + 0.001 * np.sin(z), "peak")
    assert not r.ok and "대비" in r.reason


def test_surface_at_window_edge_is_rejected():
    z = np.arange(0.0, 10.0 + 1e-9, 0.5)
    y = demo_profile(z, "peak", surface=0.2)
    r = detect_surface(z, y, "peak")
    assert not r.ok and "끝" in r.reason


def test_wrong_method_on_transparent_sample():
    """투명 시료(계단형)에 '최대 신호'를 쓰면 표면이 아니라 엉뚱한 곳을 잡거나 실패한다."""
    z = np.arange(-5.0, 15.0 + 1e-9, 0.5)
    y = demo_profile(z, "rise", surface=0.0)
    r = detect_surface(z, y, "peak")
    assert (not r.ok) or abs(r.z) > 1.0
