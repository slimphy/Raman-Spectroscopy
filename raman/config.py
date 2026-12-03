"""경로, 셋업 프로파일, 사용자 설정·라이브러리 파일 읽기/쓰기.

- setups/*.json         : 셋업 프로파일 (장비, 포트, 속도 한계, 켤 기능). 저장소에 포함.
- user/settings.json    : 마지막 입력값 (자동 저장). 저장소에 넣지 않음.
- user/samples.json     : 시료 프리셋 라이브러리 (표면 찾기 규칙 등). 저장소에 넣지 않음.
"""

import copy
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETUP_DIR = Path(__file__).resolve().parent / "setups"
USER_DIR = Path(os.environ.get("RAMAN_USER_DIR", ROOT / "user"))
LOG_DIR = Path(os.environ.get("RAMAN_LOG_DIR", ROOT / "logs"))
SETTINGS_FILE = USER_DIR / "settings.json"
SAMPLES_FILE = USER_DIR / "samples.json"
DEFAULT_DATA_DIR = Path(os.environ.get("RAMAN_DATA_DIR", ROOT / "data"))


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return copy.deepcopy(default)
    except (OSError, ValueError):
        # 깨진 파일 때문에 앱이 시작하지 못하는 일은 없게 한다. 원본은 남겨 둔다.
        try:
            Path(path).replace(str(path) + ".broken")
        except OSError:
            pass
        return copy.deepcopy(default)


def write_json(path, data):
    """임시 파일에 쓰고 교체한다 (쓰는 도중 꺼져도 기존 파일이 깨지지 않게)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ------------------------------------------------------------------ 셋업 프로파일
DEFAULT_CAPS = {"x_trigger_out": False, "y_trigger_out": False, "z_trigger_out": False,
                "blocking_moves": False, "stick_slip": False}

DEFAULT_LIMITS = {
    "max_speed_um_s": 10000.0,   # 이 값을 넘는 속도 요청은 제한한다
    "xy_tolerance_um": 0.5,      # 행 시작 도착 판정
    "z_tolerance_um": 0.1,
    "sw_settle_s": 0.005,        # SW 스텝에서 이동 명령 후 노출 전 대기
    "fly_margin_s": 0.02,        # HW fly 트리거 간격 여유 (노출 + 이 값)
    "z_command_quantum_um": 0.1, # 보정면 Z 명령 격자
}


def list_setups():
    out = {}
    for p in sorted(SETUP_DIR.glob("*.json")):
        data = read_json(p, {})
        if data:
            out[p.stem] = normalize_setup(data)
    return out


def normalize_setup(data):
    s = copy.deepcopy(data)
    s.setdefault("title", "이름 없는 셋업")
    s["caps"] = {**DEFAULT_CAPS, **s.get("caps", {})}
    s["limits"] = {**DEFAULT_LIMITS, **s.get("limits", {})}
    s.setdefault("features", [])
    s.setdefault("camera", {"driver": "dcam"})
    s.setdefault("stage", {"driver": "precibeo"})
    # Z+ 방향: 시료가 올라와 대물렌즈에 가까워지는 방향(+1) → Z가 커질수록 초점이 시료 안으로 들어간다.
    s.setdefault("z_into_sample", 1)
    return s


# ------------------------------------------------------------------ 사용자 설정
def load_settings():
    return read_json(SETTINGS_FILE, {})


def save_settings(data):
    write_json(SETTINGS_FILE, data)


# ------------------------------------------------------------------ 시료 라이브러리
BUILTIN_SAMPLES = [
    {"name": "Si 등 불투명 시료", "builtin": True,
     "surface": {"method": "peak", "band": [520.7, 14.0], "min_contrast": 0.2}},
    {"name": "SiC·Ga2O3 에피 등 투명 시료", "builtin": True,
     "surface": {"method": "rise", "band": [775.0, 30.0], "min_contrast": 0.2}},
]


def load_samples():
    user = read_json(SAMPLES_FILE, [])
    names = {s["name"] for s in BUILTIN_SAMPLES}
    return copy.deepcopy(BUILTIN_SAMPLES) + [s for s in user if s.get("name") not in names]


def save_user_samples(samples):
    write_json(SAMPLES_FILE, [s for s in samples if not s.get("builtin")])
