"""카메라 설정 패널 (도킹 패널)."""

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFormLayout, QMessageBox, QVBoxLayout, QWidget

from .widgets import (ApplyBar, LockBanner, Section, button, check, combo, dspin, hbox, ispin, label,
                      scroll_column)

SENSOR_MODES = [("Area", "AREA"), ("Progressive", "PROGRESSIVE"), ("Photon Resolving", "PHOTONRESOLVING")]
BINNINGS = [1, 2, 4]


class CameraPanel(QWidget):
    applied = pyqtSignal(dict)

    def __init__(self, dm):
        super().__init__()
        self.dm = dm
        self.lock = LockBanner()

        basic = Section("기본")
        self.exposure = dspin(0.01, 0.0001, 60.0, 4, 0.001, " s",
                              tooltip="노출 시간. 상단 툴바의 노출 칸과 같은 값입니다.")
        self.accum = ispin(1, 1, 1000, " 회", tooltip="라이브 스펙트럼을 몇 장 평균할지 (표시·측정값용)")
        self.mode = combo([m[0] for m in SENSOR_MODES])
        self.binning = combo([f"{b} × {b}" for b in BINNINGS])
        f = QFormLayout()
        f.setHorizontalSpacing(8)
        f.setVerticalSpacing(5)
        f.addRow("노출", self.exposure)
        f.addRow("라이브 평균", self.accum)
        f.addRow("센서 모드", self.mode)
        f.addRow("비닝", self.binning)
        basic.add_layout(f)

        roi = Section("ROI (분광 영역)")
        self.roi_y = ispin(1144, 0, 4095, " px")
        self.roi_h = ispin(8, 1, 4096, " px")
        f2 = QFormLayout()
        f2.setHorizontalSpacing(8)
        f2.addRow("시작 행", self.roi_y)
        f2.addRow("높이", self.roi_h)
        roi.add_layout(f2)
        roi.add(label("라이브 영상의 노란 영역을 드래그해도 바뀝니다 (적용을 눌러야 카메라에 반영).",
                      "hint", wrap=True))

        adv = Section("고급", collapsed=True)
        self.cooler = check("센서 쿨러 켜기", True)
        self.cooler.toggled.connect(self._cooler)
        self.sensor_temp = label("센서 온도  -- ℃", "muted")
        adv.add(self.cooler)
        adv.add(self.sensor_temp)
        self.btn_dark = button("다크 측정 (20장 평균)",
                               tooltip="레이저를 막은 상태에서 누르세요. 라이브와 맵핑 스펙트럼에서 뺍니다.")
        self.btn_dark.clicked.connect(self._dark)
        self.btn_dark_clear = button("다크 지우기")
        self.btn_dark_clear.clicked.connect(self._dark_clear)
        self.lbl_dark = label("다크 없음", "muted")
        adv.add_layout(hbox(self.btn_dark, self.btn_dark_clear))
        adv.add(self.lbl_dark)
        adv.add(label("트리거 방식(내부/소프트웨어/외부)은 맵핑의 '취득 방식'에서 장비에 맞게 정합니다.",
                      "hint", wrap=True))
        self.dark_widgets = (self.btn_dark, self.btn_dark_clear, self.lbl_dark)

        self.apply_bar = ApplyBar("카메라에 적용")
        self.apply_bar.watch(self.exposure, self.mode, self.binning, self.roi_y, self.roi_h)
        self.apply_bar.apply_requested.connect(self._apply)

        area, _ = scroll_column(basic, roi, adv)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 4)
        lay.setSpacing(2)
        lay.addWidget(self.lock)
        lay.addWidget(area, 1)
        w = QWidget()
        w.setLayout(hbox(self.apply_bar, margins=(6, 0, 6, 0)))
        lay.addWidget(w)

    def set_features(self, features):
        for w in self.dark_widgets:
            w.setVisible("dark" in features)

    def config(self):
        return {"exposure": self.exposure.value(),
                "sensor_mode": SENSOR_MODES[self.mode.currentIndex()][1],
                "binning": BINNINGS[self.binning.currentIndex()],
                "roi": (self.roi_y.value(), self.roi_h.value())}

    def state(self):
        c = self.config()
        return {**c, "accum": self.accum.value(), "cooler": self.cooler.isChecked(),
                "mode_index": self.mode.currentIndex(), "binning_index": self.binning.currentIndex()}

    def restore(self, s):
        self.apply_bar._suspend = True
        try:
            self.exposure.setValue(s.get("exposure", 0.01))
            self.accum.setValue(s.get("accum", 1))
            self.mode.setCurrentIndex(s.get("mode_index", 0))
            self.binning.setCurrentIndex(s.get("binning_index", 0))
            y, h = s.get("roi", (1144, 8))
            self.roi_y.setValue(int(y))
            self.roi_h.setValue(int(h))
            self.cooler.blockSignals(True)
            self.cooler.setChecked(s.get("cooler", True))
            self.cooler.blockSignals(False)
        finally:
            self.apply_bar._suspend = False

    def set_exposure_quiet(self, value):
        self.apply_bar._suspend = True
        self.exposure.setValue(value)
        self.apply_bar._suspend = False

    def set_roi_quiet(self, y, h):
        self.apply_bar._suspend = True
        self.roi_y.setValue(int(y))
        self.roi_h.setValue(int(h))
        self.apply_bar._suspend = False
        self.apply_bar.mark_dirty()

    def update_sensor_temp(self, value):
        self.sensor_temp.setText("센서 온도  -- ℃" if value is None else f"센서 온도  {value:.1f} ℃")

    def set_locked(self, reason):
        self.lock.set_reason(reason)
        for w in (self.exposure, self.mode, self.binning, self.roi_y, self.roi_h, self.cooler,
                  self.apply_bar, self.btn_dark, self.btn_dark_clear):
            w.setEnabled(not reason)

    def _apply(self):
        cfg = self.config()
        if not self.dm.cam_connected:
            QMessageBox.information(self, "카메라", "카메라를 연결한 뒤 적용하세요. 값은 저장해 둡니다.")
            self.applied.emit(cfg)
            return
        ok = self.dm.apply_camera(cfg)
        if not ok:
            QMessageBox.warning(self, "카메라", "일부 설정을 적용하지 못했습니다.\n" + (self.dm.cam.last_error or ""))
        self.applied.emit(cfg)

    def _cooler(self, on):
        if self.dm.cam_connected:
            self.dm.cam.set_cooler(on)

    def _dark(self):
        try:
            self.btn_dark.setEnabled(False)
            self.dm.capture_dark(20, done=lambda: (self.lbl_dark.setText("다크 적용 중 (20장 평균)"),
                                                   self.btn_dark.setEnabled(True)))
        except RuntimeError as exc:
            self.btn_dark.setEnabled(True)
            QMessageBox.information(self, "다크", str(exc))

    def _dark_clear(self):
        self.dm.dark = None
        self.lbl_dark.setText("다크 없음")
