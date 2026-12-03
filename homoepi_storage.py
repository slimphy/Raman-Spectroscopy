"""Durable, bounded-memory checkpoints for serpentine Homoepi scans."""
import json
import os
from pathlib import Path
from datetime import datetime

import numpy as np


class PointData(dict):
    """Keep metadata in RAM; load spectra only when a profile/export needs them."""
    def __init__(self, metadata, path, waves):
        super().__init__(metadata)
        self.path = Path(path)
        self.waves = waves

    def __getitem__(self, key):
        if key == 'waves':
            return self.waves
        if key in ('z', 'spectra'):
            with np.load(self.path, allow_pickle=False) as data:
                return data[key]
        return super().__getitem__(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


class HomoepiSession:
    VERSION = 1

    def __init__(self, path):
        self.path = Path(path)
        self._lock_file = None
        with open(self.path / 'scan_config.json', encoding='utf-8') as f:
            self.config = json.load(f)
        if self.config.get('version') != self.VERSION:
            raise ValueError('지원하지 않는 Homoepi 저장 버전입니다.')
        self.waves = np.load(self.path / 'waves.npy', allow_pickle=False)
        self.records = []
        paths = sorted(self.path.glob('row_*/point_*.npz'))
        for seq, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data['metadata']))
            if meta['sequence'] != seq:
                raise ValueError(f'저장 순서가 끊어졌습니다: {path.name}. 원본 파일을 보존하세요.')
            row, col = divmod(seq, self.config['nx'])
            if path != self.point_path(row, col):
                raise ValueError(f'잘못된 포인트 경로: {path}')
            self.records.append(PointData(meta, path, self.waves))
        if len(self.records) > self.config['nx'] * self.config['ny']:
            raise ValueError('설정 범위를 벗어난 체크포인트입니다.')

    def acquire(self):
        """OS lock is released even if the process is killed; no stale lock flags."""
        if self._lock_file is not None:
            raise RuntimeError('이미 사용 중인 측정 세션입니다.')
        stream = open(self.path / '.scan.lock', 'a+b')
        try:
            if stream.tell() == 0:
                stream.write(b'0')
                stream.flush()
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            stream.close()
            raise RuntimeError('다른 스캔에서 사용 중인 저장 폴더입니다.') from exc
        self._lock_file = stream
        if len(list(self.path.glob('row_*/point_*.npz'))) != len(self.records):
            self.release()
            raise RuntimeError('저장 내용이 변경되었습니다. 폴더를 다시 불러오세요.')

    def release(self):
        if self._lock_file is not None:
            self._lock_file.close()
            self._lock_file = None

    @classmethod
    def create(cls, parent, config, waves):
        path = Path(parent) / datetime.now().strftime('Homoepi_%Y%m%d_%H%M%S_%f')
        path.mkdir(parents=True, exist_ok=False)
        config = dict(config, version=cls.VERSION,
                      z_coordinates='commanded, not encoder verified',
                      created_at=datetime.now().isoformat())
        with open(path / 'waves.npy', 'wb') as f:
            np.save(f, np.asarray(waves), allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        cls._json_atomic(path / 'scan_config.json', config)
        return cls(path)

    @staticmethod
    def _json_atomic(path, data):
        temporary = path.with_suffix(path.suffix + '.tmp')
        with open(temporary, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)

    def point_path(self, row, column):
        # Column is acquisition order; physical X reverses on alternate rows.
        return self.path / f'row_{row:04d}' / f'point_{column:04d}.npz'

    def commit(self, x, y, thickness, raw, next_center, next_forward, elapsed):
        seq = len(self.records)
        if seq >= self.config['nx'] * self.config['ny']:
            raise ValueError('스캔의 모든 포인트가 이미 저장되었습니다.')
        row, col = divmod(seq, self.config['nx'])
        path = self.point_path(row, col)
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            raise FileExistsError(f'기존 측정 파일을 덮어쓰지 않습니다: {path}')
        meta = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in raw.items() if k not in ('waves', 'z', 'spectra')}
        meta.update(sequence=seq, x=float(x), y=float(y), thickness=float(thickness),
                    next_center=float(next_center), next_forward=bool(next_forward),
                    elapsed_s=float(elapsed))
        temporary = path.with_suffix('.npz.tmp')
        # Uncompressed binary avoids CSV conversion/compression in the scan loop.
        with open(temporary, 'wb') as f:
            np.savez(f, z=raw['z'], spectra=raw['spectra'], metadata=json.dumps(meta))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
        record = PointData(meta, path, self.waves)
        self.records.append(record)
        return record

    def status(self, state, error='', acquisition_mode=''):
        # This file is advisory. The atomic point files are the resume authority.
        self._json_atomic(self.path / 'status.json', {
            'state': state, 'saved_points': len(self.records), 'error': str(error),
            'acquisition_mode': acquisition_mode,
            'updated_at': datetime.now().isoformat()})
