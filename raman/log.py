"""로그 설정: logs/ 폴더에 회전 로그, 처리 안 된 예외 기록, 멈춤 진단용 스택 덤프."""

import faulthandler
import logging
import logging.handlers
import sys
import threading
import time

from .config import LOG_DIR

_stacks_file = None


def setup_logging(level=logging.INFO):
    global _stacks_file
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if any(getattr(h, "_raman", False) for h in root.handlers):
        return
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(name)s: %(message)s")
    fh = logging.handlers.RotatingFileHandler(LOG_DIR / "raman.log", maxBytes=5 * 1024 * 1024,
                                              backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    fh._raman = True
    root.addHandler(fh)
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(fmt)
    sh.setLevel(logging.WARNING)
    sh._raman = True
    root.addHandler(sh)

    _stacks_file = open(LOG_DIR / "stacks.log", "a", encoding="utf-8")
    faulthandler.enable(file=_stacks_file, all_threads=True)

    def hook(exc_type, exc, tb):
        logging.getLogger("raman").critical("처리되지 않은 예외", exc_info=(exc_type, exc, tb))
        sys.__excepthook__(exc_type, exc, tb)

    def thread_hook(args):
        logging.getLogger("raman").critical(
            "스레드 %s 예외", args.thread.name if args.thread else "?",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    sys.excepthook = hook
    threading.excepthook = thread_hook
    logging.getLogger("raman").info("==== 시작 %s ====", time.strftime("%Y-%m-%d %H:%M:%S"))


def dump_stacks(reason=""):
    """모든 스레드의 스택을 stacks.log에 남긴다 (멈춤 원인 추적용)."""
    if _stacks_file is None:
        return
    _stacks_file.write(f"\n==== {time.strftime('%H:%M:%S')} {reason}\n")
    _stacks_file.flush()
    faulthandler.dump_traceback(file=_stacks_file, all_threads=True)
