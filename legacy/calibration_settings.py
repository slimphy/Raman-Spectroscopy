"""Persistent settings for the spectrum's three-point calibration."""

import json
import math
import os
from pathlib import Path
import tempfile


SETTINGS_PATH = Path(__file__).resolve().with_name("calibration_settings.json")
DEFAULT_SETTINGS = {
    "laser_wavelength_nm": 532.0,
    "pixels": [2052.0, 1456.0, 2616.0],
    "wavelengths_nm": [532.0, 547.14, 517.68],
}


def validate_settings(settings):
    """Validate against the calibration controls before using or saving values."""
    def number(value, low, high):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("보정값은 숫자여야 합니다.")
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"보정값은 {low} ~ {high} 범위여야 합니다.")
        return float(value)

    if not isinstance(settings, dict):
        raise ValueError("보정 설정은 JSON 객체여야 합니다.")
    pixels = settings.get("pixels")
    wavelengths = settings.get("wavelengths_nm")
    if not isinstance(pixels, list) or not isinstance(wavelengths, list) or len(pixels) != 3 or len(wavelengths) != 3:
        raise ValueError("픽셀과 파장은 각각 3개가 필요합니다.")
    result = {
        "laser_wavelength_nm": number(settings.get("laser_wavelength_nm"), 200, 1500),
        "pixels": [number(value, 0, 4096) for value in pixels],
        "wavelengths_nm": [number(value, 200, 1500) for value in wavelengths],
    }
    if len(set(result["pixels"])) != 3:
        raise ValueError("3개 픽셀 위치는 서로 달라야 합니다.")
    return result


def load_settings(path=SETTINGS_PATH):
    path = Path(path)
    if not path.exists():
        save_settings(DEFAULT_SETTINGS, path)
    with path.open(encoding="utf-8-sig") as stream:
        return validate_settings(json.load(stream))


def save_settings(settings, path=SETTINGS_PATH):
    settings = validate_settings(settings)
    path = Path(path)
    # Replace only after a complete write, preserving the last good file on failure.
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(settings, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
