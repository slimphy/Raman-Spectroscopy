"""Offline regression tests: no controller ports or camera devices are opened."""
import ast
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal, Qt, QTimer
from PyQt6.QtWidgets import QApplication, QTabWidget, QWidget, QDoubleSpinBox, QLineEdit, QCheckBox, QPushButton
import PyQt6.QtWidgets as widgets
import pyqtgraph as pg
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from homoepi_storage import HomoepiSession, PointData
from stage_controller import PiezoController

ROOT = Path(__file__).resolve().parents[1]


def load_definitions(filename, names, extra=None):
    """Compile the real classes without importing main's hardware/ML startup."""
    tree = ast.parse((ROOT / filename).read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body if getattr(node, 'name', '') in names]
    env = dict(np=np, QThread=QThread, pyqtSignal=pyqtSignal, time=time,
               HomoepiSession=HomoepiSession, re=re, math=math, threading=threading,
               Optional=Optional, Qt=Qt, pg=pg, os=os)
    env.update({name: getattr(widgets, name) for name in dir(widgets) if name.startswith('Q')})
    env.update(extra or {})
    exec(compile(tree, filename, 'exec'), env)
    return env


class FakeStage:
    is_connected = True
    simulate = True
    def __init__(self):
        self.offset_x = self.offset_y = self.offset_z = 0.0
        self.z = 0
        self.starts = []
        self.commands = []
        self._stop_event = threading.Event()
    def prepare_homoepi(self): pass
    def read_position(self): return (0, 0, self.z)
    def set_speed(self, value): pass
    def stop_motion(self): pass
    def start_homoepi_point(self, x, y, z):
        self.starts.append((x, y, z))
        self.command_z_fast(z)
    def command_z_fast(self, z):
        self.z = z
        self.commands.append(z)


class FakeCamera:
    is_connected = True
    def __init__(self, stage, fail_at=None):
        self.stage = stage
        self.count = 0
        self.fail_at = fail_at
    def homoepi_geometry(self): return {}
    def stop_capture(self): pass
    def start_capture(self, **kwargs): pass
    def set_exposure_time(self, exposure): pass
    def set_trigger_mode(self, mode): return True
    def grab_homoepi_frame(self, *args, **kwargs):
        self.count += 1
        if self.count == self.fail_at:
            raise RuntimeError('injected camera timeout')
        return np.array([[20 + self.stage.z, 20, 20, 3, 4 + self.stage.z ** 2, 8]])


class FastScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config = dict(x_start=0., x_end=1., x_step=1., y_start=0., y_end=1., y_step=1.,
                           nx=2, ny=2, z_center=0., z_radius=5., z_step=1., exposure=.01,
                           offsets=dict(x=0., y=0., z=0.), camera_geometry={}, speed=1000.,
                           z_safe_min=-50., z_safe_max=50., crop_dist=0., ignore_dist=1.,
                           stage_type='FakeStage', simulate_stage=True)
        self.waves = np.array([760., 770., 780., 950., 975., 1000.])

    def session(self):
        return HomoepiSession.create(self.temp.name, self.config, self.waves)

    def worker(self, session, fail_at=None, fitting=None):
        # Keep the original two fit calls; only inject fit outcomes.
        fitting = fitting or Mock(side_effect=lambda *a, **k: (np.array([0, 1, 1., .5]), None))
        env = load_definitions('main.py', {'HomoepiWorker', 'sigmoid'}, {'curve_fit': fitting})
        stage = FakeStage()
        cam = FakeCamera(stage, fail_at)
        main = SimpleNamespace(stage=stage, cam=cam)
        worker = env['HomoepiWorker'](main, 0, 1, 1, 0, 1, 1, 0, 5, 1,
            crop_dist=0, ignore_dist=1, z_limits=(-50, 50), session=session)
        errors = []
        worker.error.connect(errors.append)
        return worker, stage, cam, errors

    def test_interrupted_point_resume_serpentine_and_center(self):
        session = self.session()
        worker, stage, cam, errors = self.worker(session, fail_at=14)
        worker.run()
        self.assertEqual(len(session.records), 1)
        self.assertTrue(errors)
        self.assertEqual(worker.outcome, 'error')
        self.assertFalse('spectra' in session.records[0])  # disk-backed, no bulk RAM
        np.testing.assert_array_equal(session.records[0]['z'], np.arange(-5, 6))
        # An unfinished .tmp is not a committed point.
        (session.path / 'row_0000' / 'point_0001.npz.tmp').write_bytes(b'partial')
        resumed = HomoepiSession(session.path)
        worker2, stage2, cam2, errors2 = self.worker(resumed)
        worker2.run()
        self.assertEqual(errors2, [])
        self.assertEqual(worker2.outcome, 'completed')
        self.assertEqual(len(resumed.records), 4)
        self.assertEqual(stage2.starts[0], (1., 0., 6.))  # last center 1, reverse Z
        self.assertEqual([(r['x'], r['y']) for r in resumed.records],
                         [(0., 0.), (1., 0.), (1., 1.), (0., 1.)])
        self.assertEqual(cam2.count, 33)
        self.assertEqual(len(list(resumed.path.glob('row_*/point_*.npz'))), 4)

    def test_interface_failure_keeps_surface_but_does_not_update_center(self):
        def result(center): return (np.array([0, 1, center, .5]), None)
        fit = Mock(side_effect=[result(1), result(2), result(4), ValueError('interface failed'),
                               result(2), result(3), result(2), result(3)])
        session = self.session()
        worker, stage, cam, errors = self.worker(session, fitting=fit)
        worker.run()
        self.assertEqual(errors, [])
        second = session.records[1]
        self.assertEqual(second['surface_z'], 4)
        self.assertFalse(second['interface_found'])
        self.assertEqual(second['next_center'], 1)
        self.assertEqual(session.records[2]['z_ref'], 1)

    def test_commit_failure_preserves_previous_files(self):
        session = self.session()
        worker, stage, cam, errors = self.worker(session)
        original = os.replace
        def fail_second(src, dst):
            if str(dst).endswith('point_0001.npz'):
                raise OSError('disk full')
            return original(src, dst)
        with patch('homoepi_storage.os.replace', side_effect=fail_second):
            worker.run()
        self.assertTrue(errors)
        self.assertEqual(len(HomoepiSession(session.path).records), 1)

    def test_missing_committed_file_is_not_silently_skipped(self):
        session = self.session()
        self.worker(session)[0].run()
        session.point_path(0, 1).unlink()
        with self.assertRaises(ValueError):
            HomoepiSession(session.path)

    def test_z_write_has_no_flush_readback_or_reference_poll(self):
        stage = PiezoController()
        stage.is_connected = True
        stage.offset_z = 2
        stage.serial_conn = Mock(in_waiting=0)
        stage.serial_conn.write.side_effect = lambda command: len(command)
        stage.command_z_fast(3)
        stage.serial_conn.write.assert_called_once_with(b'GT z5.000\r\n')
        stage.serial_conn.flush.assert_not_called()
        stage.serial_conn.reset_input_buffer.assert_not_called()
        stage.serial_conn.read.assert_not_called()

    def test_hybrid_fast_z_and_reference_unknown(self):
        env = load_definitions('main_MF_piezo.py', {'MFPrecibeoHybridStage'})
        cls = env['MFPrecibeoHybridStage']
        stage = cls.__new__(cls)
        stage.lock = threading.RLock()
        stage.offset_z = 7
        stage.logical_z = 1
        stage._require_connected = Mock()
        stage.z_stage = Mock(is_connected=True)
        stage.move_to_logical = Mock()
        stage.start_homoepi_point(3, 4, 2)
        stage.move_to_logical.assert_called_once_with(3, 4, 1, wait_ack=False)
        stage.z_stage.command_z_fast.assert_called_once_with(9.)
        stage.simulate = False
        stage._transport_state_detail = Mock(return_value='transport unknown')
        stage.z_stage.send_command.return_value = ''
        with self.assertRaisesRegex(RuntimeError, 'Reference'):
            stage._z_is_referenced()
        stage.z_stage.send_command.return_value = 'z0'
        self.assertFalse(stage._z_is_referenced())

    def test_camera_waits_for_new_frame_number(self):
        env = load_definitions('camera_controller.py', {'CameraController'})
        cam = env['CameraController']()
        cam.dcam = Mock()
        cam.get_transfer_info = Mock(side_effect=[(0, 5), (0, 5), (1, 6)])
        cam.wait_frame_ready = Mock(return_value=True)
        cam.get_frame_by_index = Mock(return_value=np.ones((1, 6)))
        frame = cam.grab_homoepi_frame(True)
        self.assertEqual(frame.shape, (1, 6))
        cam.dcam.cap_firetrigger.assert_called_once()
        self.assertEqual(cam.wait_frame_ready.call_count, 2)
        cam.get_frame_by_index.assert_called_once_with(1)

    def test_widget_initializes_and_loads_disk_profiles(self):
        env = load_definitions('main.py', {'HomoepiViewWidget'})
        view = env['HomoepiViewWidget'](SimpleNamespace())
        self.addCleanup(view.close)
        session = self.session()
        self.worker(session)[0].run()
        view._load_session_maps(HomoepiSession(session.path))
        self.assertEqual(len(view.depth_profiles), 4)
        self.assertEqual(view._surface_grid.shape, (2, 2))
        self.assertTrue(view.btn_resume.isEnabled())
        self.assertIsInstance(next(iter(view.depth_profiles.values()))['data'], PointData)

    def test_pause_discards_only_incomplete_point(self):
        session = self.session()
        worker, stage, cam, errors = self.worker(session)
        acquire = cam.grab_homoepi_frame
        def stop_during_sweep(*args, **kwargs):
            frame = acquire(*args, **kwargs)
            if cam.count == 14:
                worker.stop()
            return frame
        cam.grab_homoepi_frame = stop_during_sweep
        worker.run()
        self.assertEqual(errors, [])
        self.assertEqual(worker.outcome, 'paused')
        self.assertEqual(len(HomoepiSession(session.path).records), 1)

    def test_session_lock_prevents_concurrent_resume(self):
        session = self.session()
        other = HomoepiSession(session.path)
        session.acquire()
        try:
            with self.assertRaises(RuntimeError):
                other.acquire()
        finally:
            session.release()
        other.acquire()
        other.release()

    def test_live_and_temperature_polling_stop_before_worker_start(self):
        panel = QWidget()
        panel.exposure_input = QLineEdit('.01')
        panel.spin_speed = QDoubleSpinBox()
        panel.spin_speed.setRange(.1, 10000)
        panel.btn_start_meas = QPushButton()
        panel.update_timer = QTimer()
        panel.cooler_timer = QTimer()
        panel.chk_auto_update = QCheckBox()
        live_timer = QTimer()
        for timer in (panel.update_timer, panel.cooler_timer, live_timer):
            timer.start(50000)
        tabs = QTabWidget()
        main = SimpleNamespace(control_panel=panel, tabs=tabs,
                               live_view=SimpleNamespace(timer=live_timer), is_measuring=True)
        owner = self
        class Worker:
            def __init__(self, *args, **kwargs):
                self.error = Mock()
                self.progress = Mock()
                self.update_map = Mock()
                self.finished = Mock()
            def start(self):
                owner.assertFalse(live_timer.isActive())
                owner.assertFalse(panel.update_timer.isActive())
                owner.assertFalse(panel.cooler_timer.isActive())
                owner.assertFalse(panel.isEnabled())
                owner.assertFalse(tabs.isTabEnabled(1))
        env = load_definitions('main.py', {'HomoepiViewWidget'}, {'HomoepiWorker': Worker})
        view = env['HomoepiViewWidget'](main)
        tabs.addTab(view, 'Homoepi')
        tabs.addTab(QWidget(), 'Other')
        view._launch_session(self.session())
        self.assertFalse(main.is_measuring)
        view.scan_finished()
        self.assertFalse(live_timer.isActive())
        self.assertTrue(panel.isEnabled())
        self.assertTrue(panel.cooler_timer.isActive())
        for timer in (panel.update_timer, panel.cooler_timer, live_timer):
            timer.stop()
        tabs.close()
        panel.close()

    def test_software_trigger_mode_is_verified(self):
        props = SimpleNamespace(TRIGGERSOURCE=1, TRIGGERACTIVE=2)
        env = load_definitions('camera_controller.py', {'CameraController'}, {'DCAM_IDPROP': props})
        cam = env['CameraController']()
        cam.is_connected = True
        cam.dcam = Mock()
        cam.dcam.prop_getvalue.return_value = 3.
        self.assertTrue(cam.set_trigger_mode('SOFTWARE'))
        cam.dcam.prop_getvalue.return_value = 2.
        self.assertFalse(cam.set_trigger_mode('SOFTWARE'))
        cam.dcam.prop_setvalue.return_value = False
        self.assertFalse(cam.set_trigger_mode('INTERNAL'))

    def test_resume_uses_saved_waves_after_live_calibration_reset(self):
        session = self.session()
        self.worker(session, fail_at=14)[0].run()
        env = load_definitions('main.py', {'HomoepiViewWidget'})
        stage = FakeStage()
        main = SimpleNamespace(stage=stage, cam=FakeCamera(stage),
                               spectrum_view=SimpleNamespace(x_axis=np.arange(6)))
        view = env['HomoepiViewWidget'](main)
        self.addCleanup(view.close)
        with self.assertRaisesRegex(ValueError, '표면/계면'):
            view._ready_to_start()
        with patch.object(widgets.QFileDialog, 'getExistingDirectory', return_value=str(session.path)), \
                patch.object(widgets.QMessageBox, 'question', return_value=widgets.QMessageBox.StandardButton.Yes), \
                patch.object(widgets.QMessageBox, 'critical') as error, \
                patch.object(view, '_launch_session') as launch:
            view.resume_scan()
        error.assert_not_called()
        launch.assert_called_once()
        restored = launch.call_args.args[0]
        np.testing.assert_array_equal(restored.waves, self.waves)
        self.assertEqual(len(restored.records), 1)

    def test_completed_session_can_be_opened_without_hardware(self):
        session = self.session()
        self.worker(session)[0].run()
        env = load_definitions('main.py', {'HomoepiViewWidget'})
        view = env['HomoepiViewWidget'](SimpleNamespace())
        self.addCleanup(view.close)
        with patch.object(widgets.QFileDialog, 'getExistingDirectory', return_value=str(session.path)), \
                patch.object(widgets.QMessageBox, 'information'), \
                patch.object(widgets.QMessageBox, 'critical') as error:
            view.resume_scan()
        error.assert_not_called()
        self.assertEqual(len(view.depth_profiles), 4)


if __name__ == '__main__':
    unittest.main()
