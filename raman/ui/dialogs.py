"""보정 대화상자, 로그 창."""

import numpy as np
from PyQt6.QtWidgets import (QDialog, QDialogButtonBox, QFormLayout, QGridLayout, QListWidget, QMessageBox,
                             QVBoxLayout)

from ..analysis.spectral import quadratic_axis, si_auto_axis
from .widgets import button, dspin, label


class CalibrationDialog(QDialog):
    """3점 다항 보정 / Si 자동 보정. 자주 바꾸지 않으므로 패널 대신 대화상자로 둔다."""

    def __init__(self, parent, dm):
        super().__init__(parent)
        self.setWindowTitle("파수축 보정")
        self.dm = dm
        c = dm.calibration
        self.result = None

        self.laser = dspin(c.get("laser", 532.0), 200, 1500, 3, 0.01, " nm")
        f = QFormLayout()
        f.addRow("레이저 파장", self.laser)
        g = QGridLayout()
        g.addWidget(label("픽셀", "muted"), 0, 1)
        g.addWidget(label("파장 (nm)", "muted"), 0, 2)
        self.px, self.wl = [], []
        for i, (p, w) in enumerate(zip(c.get("pixels", [2052, 1456, 2616]),
                                       c.get("wavelengths", [532.0, 547.14, 517.68])), start=1):
            g.addWidget(label(f"점 {i}", "muted"), i, 0)
            sp, sw = dspin(p, 0, 8192, 1, 1.0), dspin(w, 200, 1500, 3, 0.01)
            g.addWidget(sp, i, 1)
            g.addWidget(sw, i, 2)
            self.px.append(sp)
            self.wl.append(sw)
        self.lbl_now = label(self._describe(c), "muted", wrap=True)
        b_quad = button("3점 보정 적용", "primary")
        b_quad.clicked.connect(self._apply_quadratic)
        b_si = button("Si 520.45 cm⁻¹로 자동 보정",
                      tooltip="라이브 스펙트럼에서 Si Stokes·anti-Stokes 두 피크를 찾아 선형 축을 만듭니다.")
        b_si.clicked.connect(self._apply_si)
        b_none = button("보정 끄기 (픽셀 축)")
        b_none.clicked.connect(self._apply_none)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(self.lbl_now)
        lay.addLayout(f)
        lay.addWidget(label("3점 다항 보정 (픽셀 → 파장 → Raman shift)"))
        lay.addLayout(g)
        lay.addWidget(b_quad)
        lay.addWidget(b_si)
        lay.addWidget(b_none)
        lay.addWidget(label("적용하면 자동 저장되고, 다음 실행 때 그대로 불러옵니다. 맵핑 데이터에도 함께 저장됩니다.",
                            "hint", wrap=True))
        lay.addWidget(box)

    @staticmethod
    def _describe(c):
        mode = c.get("mode", "none")
        if mode == "quadratic":
            return f"현재: 3점 보정 · 레이저 {c['laser']:.2f} nm · 픽셀 {c['pixels']}"
        if mode == "linear":
            return f"현재: Si 자동 보정 · 기울기 {c['slope']:.5f} cm⁻¹/px"
        return "현재: 보정 없음 (픽셀 축)"

    def _n_pix(self):
        return int(np.asarray(self.dm.last_spectrum).size) if self.dm.last_spectrum is not None else 4096

    def _apply_quadratic(self):
        cal = {"mode": "quadratic", "laser": self.laser.value(),
               "pixels": [w.value() for w in self.px], "wavelengths": [w.value() for w in self.wl]}
        try:
            quadratic_axis(cal["pixels"], cal["wavelengths"], cal["laser"], self._n_pix())
        except Exception as exc:
            QMessageBox.critical(self, "보정", f"보정 계산 실패:\n{exc}")
            return
        self._commit(cal)

    def _apply_si(self):
        if self.dm.last_spectrum is None:
            QMessageBox.information(self, "Si 자동 보정", "라이브를 켜고 Si 스펙트럼이 보이는 상태에서 누르세요.")
            return
        try:
            axis = si_auto_axis(self.dm.last_spectrum)
        except Exception as exc:
            QMessageBox.warning(self, "Si 자동 보정", str(exc))
            return
        slope = float(axis[1] - axis[0])
        self._commit({"mode": "linear", "laser": self.laser.value(), "slope": slope, "intercept": float(axis[0]),
                      "pixels": [w.value() for w in self.px], "wavelengths": [w.value() for w in self.wl]})

    def _apply_none(self):
        self._commit({**self.dm.calibration, "mode": "none"})

    def _commit(self, cal):
        self.dm.set_calibration(cal)
        self.lbl_now.setText(self._describe(cal))
        self.result = cal


class LogDialog(QDialog):
    def __init__(self, parent, entries):
        super().__init__(parent)
        self.setWindowTitle("기록")
        self.resize(620, 380)
        lst = QListWidget()
        for e in reversed(entries):
            lst.addItem(e)
        lay = QVBoxLayout(self)
        lay.addWidget(label("이번 실행의 알림과 오류입니다. 파일 로그는 logs/raman.log에 남습니다.", "hint"))
        lay.addWidget(lst)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.rejected.connect(self.reject)
        lay.addWidget(box)
