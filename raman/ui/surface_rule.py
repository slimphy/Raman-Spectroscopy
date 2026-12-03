"""'표면 찾기' 규칙 설정 상자.

보정면 기준점 측정과 포인트마다 표면 추적이 함께 쓰는 규칙이다.
시료 프리셋을 고르면 신호 구간과 판정 방식이 채워지고, 아래 예시 그래프에 어디를 표면으로
잡는지 바로 보여 준다.
"""

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFormLayout, QFrame, QInputDialog, QMenu, QMessageBox, QToolButton, QVBoxLayout

from .. import config

from ..analysis.surface import demo_profile, detect_surface
from . import theme
from .widgets import button, combo, compact, dspin, hbox, label, make_plot

METHOD_KEYS = ["peak", "rise", "fall"]
METHOD_NAMES = ["최대 신호", "신호 상승 지점", "신호 하강 지점"]
METHOD_HINT = {
    "peak": "초점이 표면에 맞을 때 신호가 가장 큰 시료 (불투명: Si, 금속 위 박막 등). "
            "신호가 가장 큰 Z를 포물선으로 보정해 표면으로 잡습니다.",
    "rise": "초점이 시료 안으로 들어가면 신호가 올라가 유지되는 시료 (투명: SiC·Ga2O3 에피 등). "
            "신호가 바닥과 꼭대기의 중간을 지나는 Z를 표면으로 잡습니다. 기존 Homoepi 방식입니다.",
    "fall": "Z가 커질수록 신호가 내려가는 경우. Z 방향이 반대인 장비에서 투명 시료를 볼 때 씁니다.",
}
CUSTOM = "사용자 정의 (저장 안 됨)"


class SurfaceRuleBox(QFrame):
    changed = pyqtSignal()

    def __init__(self, defs):
        super().__init__()
        self.setObjectName("card")
        self.defs = defs
        self._busy = False

        self.samples = config.load_samples()
        self.preset = combo([])
        self._fill_presets()
        b_save = button("저장…", tooltip="지금 규칙을 이름을 붙여 시료 라이브러리에 저장합니다 (user/samples.json).")
        b_del = button("삭제", tooltip="선택한 사용자 시료를 라이브러리에서 지웁니다 (기본 프리셋은 지울 수 없음).")
        b_save.clicked.connect(self._save_preset)
        b_del.clicked.connect(self._delete_preset)
        self.method = combo(METHOD_NAMES)
        self.center = dspin(520.7, -5000, 5000, 1, 1.0, " cm⁻¹")
        self.width = dspin(14.0, 0.5, 2000, 1, 1.0, " cm⁻¹")
        self.contrast = dspin(20.0, 0, 100, 0, 5.0, " %",
                              tooltip="신호 변화가 이보다 작으면 '표면 못 찾음'으로 처리합니다.")
        self.from_defs = QToolButton()
        self.from_defs.setText("분석 구간에서")
        self.from_defs.setToolTip("라이브 탭의 분석 구간(채널) 위치를 그대로 가져옵니다.")
        self.from_defs.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._defs_menu = QMenu(self.from_defs)
        self.from_defs.setMenu(self._defs_menu)
        self._defs_menu.aboutToShow.connect(self._fill_defs_menu)

        f = QFormLayout()
        f.setHorizontalSpacing(8)
        f.setVerticalSpacing(4)
        f.addRow("시료", self.preset)
        f.addRow("", hbox(b_save, b_del, None))
        f.addRow("판정", self.method)
        compact(self.center, 70)
        compact(self.width, 60)
        self.center.setToolTip("밴드 중심 (cm⁻¹)")
        self.width.setToolTip("밴드 폭 (cm⁻¹)")
        f.addRow("밴드 중심·폭", hbox(self.center, self.width, spacing=3))
        f.addRow("", self.from_defs)
        f.addRow("최소 대비", self.contrast)

        self.hint = label("", "hint", wrap=True)
        self.plot = make_plot(None, "Z (기준 대비, µm)")
        self.plot.setFixedHeight(120)
        self.plot.hideAxis("left")
        self.plot.setMouseEnabled(False, False)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.curve = self.plot.plot(pen=None, symbol="o", symbolSize=4,
                                    symbolBrush=theme.ACCENT, symbolPen=None)
        self.line = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.WARN, width=2))
        self.plot.addItem(self.line)
        self.tag = pg.TextItem("", color=theme.WARN, anchor=(0, 0))
        self.plot.addItem(self.tag)
        self.result = label("", "muted", wrap=True)
        b_test = button("현재 위치에서 시험 스윕",
                        tooltip="지금 XY에서 Z를 한 번 스윕해 이 규칙으로 표면을 찾아봅니다.")
        self.b_test = b_test

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(4)
        lay.addWidget(label("<b>표면 찾기</b> — Z 스윕에서 기준 Z를 고르는 규칙"))
        lay.addLayout(f)
        lay.addWidget(self.hint)
        lay.addWidget(label("예시 (가짜 데이터)", "muted"))
        lay.addWidget(self.plot)
        lay.addWidget(self.result)
        lay.addWidget(b_test)

        self.preset.currentIndexChanged.connect(self._apply_preset)
        for w in (self.method, self.center, self.width, self.contrast):
            sig = getattr(w, "currentIndexChanged", None) or w.valueChanged
            sig.connect(self._on_edit)
        self.z_range = (-5.0, 15.0, 0.5)
        self._apply_preset(0)

    # ---------------------------------------------------------------- 값
    def rule(self):
        return {"method": METHOD_KEYS[self.method.currentIndex()],
                "band": (self.center.value(), self.width.value()),
                "min_contrast": self.contrast.value() / 100.0}

    def set_rule(self, rule):
        """저장된 규칙을 화면에 반영 (재개·설정 복원)."""
        self._busy = True
        try:
            self.method.setCurrentIndex(METHOD_KEYS.index(rule.get("method", "peak")))
            c, w = rule.get("band", (520.7, 14.0))
            self.center.setValue(float(c))
            self.width.setValue(float(w))
            self.contrast.setValue(float(rule.get("min_contrast", 0.2)) * 100.0)
        finally:
            self._busy = False
        self._on_edit()

    def show_measured(self, z, signal, result):
        """실제 시험 스윕 결과를 예시 그래프 자리에 그린다."""
        z = np.asarray(z, dtype=float)
        sig = np.asarray(signal, dtype=float)
        self.curve.setData(z, sig)
        self.plot.setXRange(float(z.min()), float(z.max()), padding=0.02)
        ok = bool(np.isfinite(result["surface_z"]))
        self.line.setVisible(ok)
        if ok:
            self.line.setPos(result["surface_z"])
            self.tag.setText(" 표면")
            self.tag.setPos(result["surface_z"], float(np.nanmax(sig)))
        self.result.setText((f"→ 실측: 표면 Z = {result['surface_z']:+.2f} µm (대비 {result['contrast']:.0%})"
                             if result["surface_ok"] else f"→ 실측: 못 찾음: {result['surface_reason']}"))

    def _fill_presets(self, select=None):
        self.preset.blockSignals(True)
        self.preset.clear()
        for smp in self.samples:
            self.preset.addItem(smp["name"] + ("" if smp.get("builtin") else "  ★"))
        self.preset.addItem(CUSTOM)
        if select is not None:
            self.preset.setCurrentIndex(select)
        self.preset.blockSignals(False)

    def _save_preset(self):
        name, ok = QInputDialog.getText(self, "시료 저장", "시료 이름 (같은 이름이 있으면 덮어씁니다)")
        name = name.strip()
        if not ok or not name:
            return
        if any(s_["name"] == name and s_.get("builtin") for s_ in self.samples):
            QMessageBox.information(self, "시료 저장", "기본 프리셋과 같은 이름은 쓸 수 없습니다.")
            return
        r = self.rule()
        entry = {"name": name, "surface": {"method": r["method"], "band": list(r["band"]),
                                           "min_contrast": r["min_contrast"]}}
        self.samples = [s_ for s_ in self.samples if s_["name"] != name] + [entry]
        config.save_user_samples(self.samples)
        self._fill_presets(select=len(self.samples) - 1)

    def _delete_preset(self):
        i = self.preset.currentIndex()
        if i >= len(self.samples) or self.samples[i].get("builtin"):
            QMessageBox.information(self, "시료 삭제", "사용자가 저장한 시료(★)만 지울 수 있습니다.")
            return
        del self.samples[i]
        config.save_user_samples(self.samples)
        self._fill_presets(select=0)
        self._apply_preset(0)

    def set_z_range(self, start, end, step):
        self.z_range = (start, end, step)
        self._redraw()

    # ---------------------------------------------------------------- 동작
    def _apply_preset(self, idx):
        if idx < 0 or idx >= len(self.samples):
            self._redraw()
            return
        rule = self.samples[idx]["surface"]
        self._busy = True
        self.method.setCurrentIndex(METHOD_KEYS.index(rule["method"]))
        self.center.setValue(float(rule["band"][0]))
        self.width.setValue(float(rule["band"][1]))
        self.contrast.setValue(float(rule.get("min_contrast", 0.2)) * 100.0)
        self._busy = False
        self._redraw()
        self.changed.emit()

    def _on_edit(self, *_):
        if self._busy:
            return
        # 프리셋과 다른 값으로 바꾸면 '사용자 정의'로 표시한다.
        r = self.rule()
        match = [i for i, smp in enumerate(self.samples)
                 if smp["surface"]["method"] == r["method"]
                 and abs(smp["surface"]["band"][0] - r["band"][0]) < 1e-6
                 and abs(smp["surface"]["band"][1] - r["band"][1]) < 1e-6
                 and abs(smp["surface"].get("min_contrast", 0.2) - r["min_contrast"]) < 1e-6]
        self.preset.blockSignals(True)
        self.preset.setCurrentIndex(match[0] if match else len(self.samples))
        self.preset.blockSignals(False)
        self._redraw()
        self.changed.emit()

    def _fill_defs_menu(self):
        self._defs_menu.clear()
        chans = [d for d in self.defs.items if d.kind == "channel"]
        if not chans:
            a = self._defs_menu.addAction("(정의된 채널 없음)")
            a.setEnabled(False)
        for d in chans:
            a = self._defs_menu.addAction(f"{d.name}  ({d.center:.1f} ± {d.width / 2:.1f})")
            a.triggered.connect(lambda _=False, dd=d: (self.center.setValue(dd.center),
                                                       self.width.setValue(dd.width)))

    def _redraw(self):
        m = METHOD_KEYS[self.method.currentIndex()]
        self.hint.setText(METHOD_HINT[m])
        start, end, step = self.z_range
        if end <= start or step <= 0:
            return
        z = np.arange(start, end + step / 2, step)
        true_surface = start + 0.3 * (end - start)
        y = demo_profile(z, m, surface=true_surface)
        r = detect_surface(z, y, m, min_contrast=self.contrast.value() / 100.0)
        self.curve.setData(z, y)
        self.plot.setXRange(start, end, padding=0.02)
        self.line.setVisible(bool(np.isfinite(r.z)))
        if np.isfinite(r.z):
            self.line.setPos(r.z)
            self.tag.setText(" 표면")
            self.tag.setPos(r.z, float(np.nanmax(y)))
        if r.ok:
            self.result.setText(f"→ 표면 Z = {r.z:+.2f} µm (대비 {r.contrast:.0%})")
        else:
            self.result.setText(f"→ 못 찾음: {r.reason}")
