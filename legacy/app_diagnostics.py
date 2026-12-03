"""Persistent crash output and a GUI heartbeat watchdog (no hardware calls)."""
import atexit
import faulthandler
import logging
import os
from pathlib import Path
import sys
import threading
import time

_directory = Path(__file__).resolve().parent / 'logs'
_directory.mkdir(exist_ok=True)
_prefix = _directory / (time.strftime('diagnostic_%Y%m%d_%H%M%S') + f'_{os.getpid()}')
_output = open(str(_prefix) + '.log', 'a', encoding='utf-8', buffering=1)
_stacks = open(str(_prefix) + '_stacks.log', 'a', buffering=1)


class _Tee:
    def __init__(self, original):
        self.original = original

    def write(self, text):
        _output.write(text)
        if self.original is not None:
            self.original.write(text)
        return len(text)

    def flush(self):
        _output.flush()
        if self.original is not None:
            self.original.flush()

    def __getattr__(self, name):
        return getattr(self.original, name)


sys.stdout = _Tee(sys.stdout)
sys.stderr = _Tee(sys.stderr)
logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                    format='%(asctime)s %(levelname)s %(threadName)s %(message)s')
faulthandler.enable(file=_stacks, all_threads=True)


def _exception(kind, value, traceback):
    logging.critical('Unhandled exception', exc_info=(kind, value, traceback))
    faulthandler.dump_traceback(file=_stacks, all_threads=True)
    sys.__excepthook__(kind, value, traceback)


sys.excepthook = _exception
threading.excepthook = lambda args: _exception(args.exc_type, args.exc_value, args.exc_traceback)


def attach_gui_watchdog(window):
    from PyQt6.QtCore import QTimer, qInstallMessageHandler

    def qt_message(kind, context, message):
        logging.warning('Qt %s: %s (%s:%s)', kind, message, context.file, context.line)

    qInstallMessageHandler(qt_message)
    timer = QTimer(window)

    def heartbeat():
        # Native faulthandler watchdog still fires if a native call holds the GIL.
        faulthandler.dump_traceback_later(15, repeat=True, file=_stacks)
        state = {'live': getattr(window, 'is_measuring', False),
                 'closing': getattr(window, '_closing', False)}
        for view_name, names in (
            ('mapping_view', ('mapping_worker',)),
            ('homoepi_view', ('worker',)),
            ('zcorr_mapping_view', ('map_worker', 'focus_worker', 'point_spec_worker')),
        ):
            view = getattr(window, view_name, None)
            for name in names:
                worker = getattr(view, name, None)
                state[name] = bool(worker is not None and worker.isRunning())
        if state != getattr(timer, '_last_state', None):
            logging.info('GUI state: %s', state)
            timer._last_state = state

    timer.timeout.connect(heartbeat)
    timer.start(1000)
    heartbeat()
    window._diagnostic_timer = timer
    logging.info('Diagnostics active: %s; GUI stalls >15s dump all thread stacks', _prefix)


atexit.register(faulthandler.cancel_dump_traceback_later)
logging.info('Process started pid=%s executable=%s argv=%r', os.getpid(), sys.executable, sys.argv)
