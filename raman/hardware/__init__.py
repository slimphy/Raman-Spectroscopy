"""장비 계층. 셋업 프로파일의 driver 이름으로 카메라·스테이지를 만든다.

카메라 인터페이스 (DcamCamera, SimCamera 공통)
    connect() disconnect() claim() release()
    start_capture(n) stop_capture() is_capturing set_trigger_mode("INTERNAL"|"SOFTWARE"|"EXTERNAL")
    set_exposure(s) set_binning(n) set_sensor_mode(name) set_roi(y0, h) set_cooler(on) get_temperature()
    grab_latest(ms)               라이브뷰 (독점 중이면 None)
    grab_fresh(ms, count_before)  이 호출 뒤 새로 찍힌 프레임만
    trigger_start() wait_exposure_end(ms) wait_frame_ready(ms) transfer_info() frame_at(i)
    min_trigger_interval() geometry()

스테이지 인터페이스 (Precibeo PiezoController, MFPrecibeoHybridStage, SimStage 공통)
    connect(port) disconnect() is_connected
    move_to_logical(x, y, z, wait_ack) move_axis_to_logical(axis, v) command_z_fast(z)
    read_position() get_position() query_axis_position(axis)
    set_speed(um_s) set_trigger_out(axis, value) stop_motion() set_zero() find_index() check_is_indexed()
"""

from __future__ import annotations

_SIM_WORLD = None


def sim_world():
    global _SIM_WORLD
    if _SIM_WORLD is None:
        from .sim import SimWorld
        _SIM_WORLD = SimWorld()
    return _SIM_WORLD


def make_camera(setup):
    cfg = setup.get("camera", {})
    if cfg.get("driver") == "sim":
        from .sim import SimCamera
        return SimCamera(sim_world())
    from .dcam_camera import DcamCamera
    return DcamCamera(buffer_count=cfg.get("buffer_count", 16))


def make_stage(setup, port=None, xy_port=None):
    cfg = setup.get("stage", {})
    drv = cfg.get("driver", "precibeo")
    port = port or cfg.get("port", "COM4")
    if drv == "sim":
        from .sim import SimStage
        return SimStage(sim_world(), max_speed=setup["limits"]["max_speed_um_s"])
    if drv == "hybrid":
        from .hybrid import MFPrecibeoHybridStage
        return MFPrecibeoHybridStage(port=port, baudrate=cfg.get("baudrate", 115200),
                                     xy_port=xy_port or cfg.get("xy_port", "COM3"))
    from .precibeo import PiezoController
    return PiezoController(port=port, baudrate=cfg.get("baudrate", 115200))


def list_serial_ports():
    try:
        from serial.tools import list_ports
        return [p.device for p in list_ports.comports()]
    except Exception:
        return []
