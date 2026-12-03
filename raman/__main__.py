"""실행: python -m raman [--setup RT|RT_MF|TC|VISION|SIM]

--setup을 주지 않으면 마지막에 쓴 셋업으로 시작한다. SIM은 장비 없이 전체 흐름을 돌려 보는 시뮬레이션.

화면 확인용 캡처 (개발용):
    python -m raman --setup SIM --screenshot out.png --size 1366x768 --tab mapping
"""

import argparse
import os
import sys


def main(argv=None):
    p = argparse.ArgumentParser(prog="raman")
    p.add_argument("--setup", default=None)
    p.add_argument("--screenshot", help="창을 그린 뒤 PNG로 저장하고 종료 (개발용)")
    p.add_argument("--size", default=None, help="창 크기, 예: 1366x768")
    p.add_argument("--tab", default=None, choices=["live", "mapping", "data"])
    p.add_argument("--fresh", action="store_true", help="저장된 설정·창 배치를 무시")
    args = p.parse_args(argv)

    if args.screenshot:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

    from .log import setup_logging
    setup_logging()

    import pyqtgraph as pg
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication

    from .ui import theme
    from .ui.main_window import MainWindow

    pg.setConfigOptions(antialias=True, imageAxisOrder="row-major")
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Raman 통합 제어")
    theme.apply_theme(app)

    win = MainWindow(args.setup, fresh=args.fresh or bool(args.screenshot))
    if args.size:
        w, h = (int(v) for v in args.size.lower().split("x"))
        win.resize(w, h)
        win.show()
    elif args.screenshot:
        win.resize(1600, 900)
        win.show()
    else:
        win.showMaximized()
    if args.tab:
        win.tabs.setCurrentIndex(["live", "mapping", "data"].index(args.tab))

    if args.screenshot:
        def grab():
            win.grab().save(args.screenshot)
            app.quit()
        QTimer.singleShot(2500, grab)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
