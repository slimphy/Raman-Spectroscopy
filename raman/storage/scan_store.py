"""측정 폴더 저장·재개·읽기 (기존 homoepi_storage를 모든 맵핑으로 일반화).

<이름>_<날짜_시각>/
    scan.json        계획(ScanPlan), 셋업, 보정, 카메라 기하, 영점 오프셋, 분석 정의
    waves.npy        파수축 (cm⁻¹ 또는 픽셀)
    status.json      진행 상태 (참고용; 재개 기준은 units/ 파일)
    units/unit_00000.npz  한 단위(XY 우선: 한 줄, Z 우선: 한 포인트의 Z 스윕)
    .lock            동시에 두 프로그램이 같은 폴더에 쓰지 못하게

- 단위 파일은 임시 파일에 쓰고 flush·fsync 후 이름을 바꾼다. 중간에 꺼져도 완료된 단위는 온전하다.
- 이미 있는 단위 파일은 덮어쓰지 않는다 (재측정 행은 새 파일로 저장하지 않고 성공한 것만 저장).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from ..config import read_json, write_json

FORMAT = "raman-scan"
VERSION = 1


class StoreError(RuntimeError):
    pass


class ScanStore:
    def __init__(self, path):
        self.path = Path(path)
        self.units_dir = self.path / "units"
        self._lock_fd = None
        self.info = read_json(self.path / "scan.json", None)
        if self.info is None:
            raise StoreError(f"측정 폴더가 아닙니다: {self.path}")
        if self.info.get("format") != FORMAT:
            raise StoreError("알 수 없는 측정 형식입니다.")
        self.waves = np.load(self.path / "waves.npy")

    # ------------------------------------------------------------ 생성
    @classmethod
    def create(cls, base_dir, name, plan_dict, meta, waves):
        base = Path(base_dir)
        base.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in (name or "scan"))
        path = base / f"{safe}_{time.strftime('%Y%m%d_%H%M%S')}"
        i = 1
        while path.exists():
            path = base / f"{safe}_{time.strftime('%Y%m%d_%H%M%S')}_{i}"
            i += 1
        (path / "units").mkdir(parents=True)
        np.save(path / "waves.npy", np.asarray(waves, dtype=np.float64))
        write_json(path / "scan.json", {"format": FORMAT, "version": VERSION,
                                        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                        "plan": plan_dict, "meta": meta})
        store = cls(path)
        store.status("created")
        return store

    @staticmethod
    def check_disk(base_dir, n_spectra, n_pix):
        """필요 용량(바이트)과 여유 공간(바이트). 여유가 모자라면 StoreError."""
        need = int(n_spectra * n_pix * 4 * 1.05) + 10 * 1024 * 1024
        base = Path(base_dir)
        base.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(base).free
        if free < need * 1.2:
            raise StoreError(f"디스크 여유 공간 부족: 필요 약 {need / 1e9:.2f} GB, 여유 {free / 1e9:.2f} GB")
        return need, free

    # ------------------------------------------------------------ 잠금
    def acquire(self):
        lock = self.path / ".lock"
        try:
            self._lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(self._lock_fd, str(os.getpid()).encode())
        except FileExistsError:
            # 이전 실행이 비정상 종료해 남은 잠금이면 PID가 살아 있는지 본다.
            try:
                pid = int(lock.read_text().strip() or 0)
            except (OSError, ValueError):
                pid = 0
            if pid and _pid_alive(pid) and pid != os.getpid():
                raise StoreError("다른 프로그램이 이 폴더에 측정 중입니다.")
            lock.unlink(missing_ok=True)
            self._lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(self._lock_fd, str(os.getpid()).encode())

    def release(self):
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None
            (self.path / ".lock").unlink(missing_ok=True)

    # ------------------------------------------------------------ 쓰기
    def status(self, state, **extra):
        data = read_json(self.path / "status.json", {}) or {}
        data.update(extra)
        data["state"] = state
        data["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        data["completed_units"] = len(self.completed())
        write_json(self.path / "status.json", data)

    def unit_path(self, index):
        return self.units_dir / f"unit_{int(index):06d}.npz"

    def commit(self, index, arrays: dict, meta: dict):
        final = self.unit_path(index)
        if final.exists():
            raise StoreError(f"이미 저장된 단위입니다: {final.name}")
        payload = {k: np.asarray(v) for k, v in arrays.items()}
        payload["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False, default=_json_default))
        fd, tmp = tempfile.mkstemp(dir=self.units_dir, prefix=final.stem, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez(f, **payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, final)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    # ------------------------------------------------------------ 읽기
    def completed(self):
        if not self.units_dir.exists():
            return []
        out = []
        for p in self.units_dir.glob("unit_*.npz"):
            try:
                out.append(int(p.stem.split("_")[1]))
            except (IndexError, ValueError):
                pass
        return sorted(out)

    def load(self, index):
        with np.load(self.unit_path(index), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k != "meta_json"}
            meta = json.loads(str(z["meta_json"])) if "meta_json" in z.files else {}
        return arrays, meta

    def iter_units(self):
        for i in self.completed():
            yield (i, *self.load(i))

    @property
    def plan(self):
        return self.info["plan"]

    @property
    def meta(self):
        return self.info.get("meta", {})

    def read_status(self):
        return read_json(self.path / "status.json", {}) or {}


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def _pid_alive(pid):
    if os.name == "nt":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False
