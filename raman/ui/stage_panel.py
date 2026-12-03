"""스테이지(피에조) 제어 패널 (도킹 패널). 모든 명령은 DeviceManager의 스테이지 스레드로 보낸다."""

import math

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QFormLayout, QGridLayout, QInputDialog, QListWidget, QListWidgetItem,
                             QMessageBox, QSizePolicy, QVBoxLayout, QWidget)

from .. import hardware
from . import theme
from .widgets import (LockBanner, Section, StatusLight, button, check, combo, dspin, hbox, label,
                      scroll_column, set_role)

LARGE_MOVE_UM = 500.0


class StagePanel(QWidget):
    log = pyqtSignal(str)

    def __init__(self, dm):
        super().__init__()
        self.dm = dm
        self._locked = False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.lock = LockBanner()

        # 연결 -----------------------------------------------------------
        conn = Section("연결")
        self.light = StatusLight("연결 안 됨")
        self.port = combo([], tooltip="스테이지(Z 또는 XYZ) 컨트롤러 포트")
        self.port.setEditable(True)
        self.xy_port = combo([], tooltip="MF XY 컨트롤러 포트 (하이브리드 셋업)")
        self.xy_port.setEditable(True)
        b_refresh = button("↻")
        b_refresh.setMaximumWidth(30)
        b_refresh.setToolTip("포트 목록 새로고침")
        b_refresh.clicked.connect(self.refresh_ports)
        self.btn_conn = button("연결", "primary")
        self.btn_conn.clicked.connect(self._toggle_connect)
        fc = QFormLayout()
        fc.setHorizontalSpacing(8)
        fc.addRow("포트", hbox(self.port, b_refresh))
        fc.addRow("XY 포트", self.xy_port)
        self._xy_row = fc
        conn.add_layout(fc)
        conn.add_layout(hbox(self.light, None, self.btn_conn))

        # 현재 위치 -------------------------------------------------------
        pos = Section("현재 위치")
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(0)
        self.pos_labels = []
        for r, axis in enumerate("XYZ"):
            val = theme.scaled(label("--", "mono"), 1.3, bold=True)
            val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(label(axis, "muted"), r, 0)
            grid.addWidget(val, r, 1)
            grid.addWidget(label("µm", "muted"), r, 2)
            self.pos_labels.append(val)
        grid.setColumnStretch(1, 1)
        pos.add_layout(grid)
        self.chk_abs = check("하드웨어 절대좌표로 보기")
        self.chk_auto = check("자동 갱신", True, tooltip="위치를 주기적으로 읽습니다. 맵핑 중에는 자동으로 멈춥니다.")
        self.chk_abs.toggled.connect(lambda: self.show_position(*self.dm.pos))
        self.chk_auto.toggled.connect(self.dm.set_polling)
        pos.add_layout(hbox(self.chk_auto, None, self.chk_abs))

        # Jog --------------------------------------------------------------
        jog = Section("이동 (Jog)")
        self.step = dspin(10.0, 0.001, 10000.0, 3, 1.0, " µm")
        presets = hbox(*[self._preset_btn(v) for v in (0.1, 1, 10, 100)], spacing=3)
        self.speed = dspin(1000.0, 0.1, 10000.0, 1, 100.0, " µm/s",
                           tooltip="수동 이동 속도. 셋업 프로파일의 검증된 상한을 넘으면 그 값으로 제한합니다.")
        self.speed.valueChanged.connect(self._speed)
        f = QFormLayout()
        f.setHorizontalSpacing(8)
        f.setVerticalSpacing(4)
        f.addRow("스텝", self.step)
        f.addRow("", presets)
        f.addRow("속도", self.speed)
        jog.add_layout(f)
        pad = QGridLayout()
        pad.setSpacing(3)
        self._jog_buttons = []

        def jb(text, dx, dy, dz, tip):
            b = button(text, "jog", tooltip=tip)
            b.setMinimumSize(40, 30)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            b.clicked.connect(lambda: self.jog(dx, dy, dz))
            self._jog_buttons.append(b)
            return b

        pad.addWidget(jb("▲\n+Y", 0, 1, 0, "↑ 키"), 0, 1)
        pad.addWidget(jb("◀ −X", -1, 0, 0, "← 키"), 1, 0)
        stop = button("정지", "danger", tooltip="모든 축 즉시 정지 (대기 중인 명령도 취소)")
        stop.setMinimumSize(40, 30)
        stop.clicked.connect(self._stop)
        pad.addWidget(stop, 1, 1)
        pad.addWidget(jb("+X ▶", 1, 0, 0, "→ 키"), 1, 2)
        pad.addWidget(jb("▼\n−Y", 0, -1, 0, "↓ 키"), 2, 1)
        pad.addWidget(jb("▲ +Z", 0, 0, 1, "Page Up · Z+ = 시료가 대물렌즈 쪽으로"), 0, 4)
        pad.addWidget(label("Z", "muted"), 1, 4, Qt.AlignmentFlag.AlignCenter)
        pad.addWidget(jb("▼ −Z", 0, 0, -1, "Page Down"), 2, 4)
        pad.setColumnMinimumWidth(3, 6)
        jog.add_layout(pad)
        self.kbd_hint = label("클릭 후 방향키·PgUp/PgDn으로 이동", "hint", wrap=True)
        jog.add(self.kbd_hint)

        # Go To ------------------------------------------------------------
        go = Section("좌표로 이동")
        self.go = [dspin(0.0, -100000.0, 100000.0, 3, 1.0, " µm") for _ in range(3)]
        g = QFormLayout()
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(4)
        for axis, w in zip("XYZ", self.go):
            g.addRow(axis, w)
            w.valueChanged.connect(self._update_distance)
        go.add_layout(g)
        self.lbl_dist = label("이동 거리 0.0 µm", "muted")
        btn_here = button("현재 위치")
        btn_here.clicked.connect(self._fill_current)
        self.btn_go = button("이동", "primary")
        self.btn_go.clicked.connect(self.go_to)
        go.add_layout(hbox(self.lbl_dist, None, btn_here, self.btn_go))

        # 북마크 -----------------------------------------------------------
        bm = Section("위치 북마크", collapsed=True)
        self.bookmarks = QListWidget()
        self.bookmarks.setMaximumHeight(100)
        self.bookmarks.itemDoubleClicked.connect(lambda _i: self._go_bookmark())
        b_save, b_go, b_del = button("현재 위치 저장"), button("이동"), button("삭제")
        b_save.clicked.connect(self._save_bookmark)
        b_go.clicked.connect(self._go_bookmark)
        b_del.clicked.connect(lambda: self.bookmarks.takeItem(self.bookmarks.currentRow()))
        bm.add(self.bookmarks)
        bm.add_layout(hbox(b_save, None, b_go, b_del))

        # 영점 / 기준점 ----------------------------------------------------
        zero = Section("영점 · 기준점", collapsed=True)
        b_zero = button("현재 위치를 영점으로")
        b_index = button("Find Index / Reference")
        b_zero.clicked.connect(self._set_zero)
        b_index.clicked.connect(self._find_index)
        zero.add(b_zero)
        zero.add(b_index)
        zero.add(label("Find Index는 축을 끝까지 움직입니다. 대물렌즈와 시료 간섭을 확인하세요.", "hint", wrap=True))

        area, _ = scroll_column(conn, pos, jog, go, bm, zero)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.lock)
        lay.addWidget(area, 1)
        self.refresh_ports()
        dm.position.connect(self.show_position)
        dm.stage_state.connect(self._on_state)

    # ---------------------------------------------------------------- 셋업 / 저장
    def set_setup(self, setup):
        hybrid = setup["stage"].get("driver") == "hybrid"
        self.xy_port.setVisible(hybrid)
        self._xy_row.labelForField(self.xy_port).setVisible(hybrid)
        self.speed.setMaximum(float(setup["limits"]["max_speed_um_s"]))
        if not self.port.currentText():
            self.port.setCurrentText(setup["stage"].get("port", ""))
        if hybrid and not self.xy_port.currentText():
            self.xy_port.setCurrentText(setup["stage"].get("xy_port", ""))

    def state(self):
        return {"port": self.port.currentText(), "xy_port": self.xy_port.currentText(),
                "step": self.step.value(), "speed": self.speed.value(),
                "bookmarks": [self.bookmarks.item(i).data(Qt.ItemDataRole.UserRole)
                              for i in range(self.bookmarks.count())]}

    def restore(self, s):
        if s.get("port"):
            self.port.setCurrentText(s["port"])
        if s.get("xy_port"):
            self.xy_port.setCurrentText(s["xy_port"])
        self.step.setValue(s.get("step", 10.0))
        self.speed.blockSignals(True)
        self.speed.setValue(s.get("speed", 1000.0))
        self.speed.blockSignals(False)
        self.bookmarks.clear()
        for b in s.get("bookmarks", []):
            self._add_bookmark(b)

    def refresh_ports(self):
        ports = hardware.list_serial_ports()
        for c in (self.port, self.xy_port):
            cur = c.currentText()
            c.blockSignals(True)
            c.clear()
            c.addItems(ports)
            c.setCurrentText(cur)
            c.blockSignals(False)

    # ---------------------------------------------------------------- 연결
    def _toggle_connect(self):
        if self.dm.stage_connected:
            self.dm.disconnect_stage()
            return
        self.btn_conn.setEnabled(False)
        try:
            self.dm.connect_stage(self.port.currentText().strip() or None,
                                  self.xy_port.currentText().strip() or None)
            if self.dm.stage_connected:
                self._speed(self.speed.value())
        finally:
            self.btn_conn.setEnabled(True)

    def _on_state(self, ok, msg):
        self.light.set_state("ok" if ok else "off", msg)
        self.light._text.setText(msg if ok else "연결 안 됨")
        self.btn_conn.setText("연결 끊기" if ok else "연결")
        set_role(self.btn_conn, None if ok else "primary")

    # ---------------------------------------------------------------- 표시
    def _preset_btn(self, value):
        b = button(f"{value:g}")
        b.setMinimumWidth(34)
        b.clicked.connect(lambda: self.step.setValue(float(value)))
        return b

    def show_position(self, x, y, z):
        vals = [x, y, z]
        st = self.dm.stage
        if self.chk_abs.isChecked() and st is not None:
            vals = [x + st.offset_x, y + st.offset_y, z + st.offset_z]
        for lbl, v in zip(self.pos_labels, vals):
            lbl.setText(f"{v:,.3f}")
        self._update_distance()

    def _update_distance(self, *_):
        d = math.dist(self.dm.pos, [w.value() for w in self.go])
        self.lbl_dist.setText(f"이동 거리 {d:,.1f} µm")
        set_role(self.lbl_dist, "pending" if d > LARGE_MOVE_UM else "muted")

    # ---------------------------------------------------------------- 동작
    def _speed(self, v):
        if self.dm.stage_connected:
            lim = float(self.dm.setup["limits"]["max_speed_um_s"])
            self.dm.stage_cmd("속도", lambda: self.dm.stage.set_speed(min(v, lim)))

    def jog(self, dx, dy, dz):
        if self._locked:
            return
        s = self.step.value()
        self.dm.stage_cmd("Jog", lambda: self.dm.stage.move_relative(dx * s, dy * s, dz * s))

    def go_to(self):
        target = [w.value() for w in self.go]
        d = math.dist(self.dm.pos, target)
        if d > LARGE_MOVE_UM:
            r = QMessageBox.question(self, "큰 이동 확인",
                                     f"{d:,.0f} µm 이동합니다.\n대물렌즈와 시료가 부딪히지 않는지 확인하셨나요?")
            if r != QMessageBox.StandardButton.Yes:
                return
        if self.dm.stage_cmd("좌표 이동", lambda: self.dm.stage.move_to_logical(*target, wait_ack=True)):
            self.log.emit(f"좌표 이동 ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}) µm")

    def _stop(self):
        self.dm.stop_stage_now()
        self.log.emit("스테이지 정지")

    def _fill_current(self):
        for w, v in zip(self.go, self.dm.pos):
            w.setValue(v)

    def _add_bookmark(self, b):
        it = QListWidgetItem(f"{b['name']}  ({b['x']:.3f}, {b['y']:.3f}, {b['z']:.3f})")
        it.setData(Qt.ItemDataRole.UserRole, b)
        self.bookmarks.addItem(it)

    def _save_bookmark(self):
        name, ok = QInputDialog.getText(self, "북마크", "이름", text=f"위치 {self.bookmarks.count() + 1}")
        if ok:
            x, y, z = self.dm.pos
            self._add_bookmark({"name": name or "위치", "x": x, "y": y, "z": z})

    def _go_bookmark(self):
        it = self.bookmarks.currentItem()
        if it is None:
            return
        b = it.data(Qt.ItemDataRole.UserRole)
        for w, k in zip(self.go, "xyz"):
            w.setValue(b[k])
        self.go_to()

    def _set_zero(self):
        r = QMessageBox.question(self, "영점 설정", "현재 위치를 논리 영점(0, 0, 0)으로 둡니다.\n"
                                 "북마크와 저장된 맵 좌표는 이전 영점 기준입니다. 계속할까요?")
        if r == QMessageBox.StandardButton.Yes:
            self.dm.stage_cmd("영점", self.dm.stage.set_zero)
            self.log.emit("영점 재설정")

    def _find_index(self):
        r = QMessageBox.warning(
            self, "Find Index",
            "모든 축이 기준 위치를 찾아 끝까지 이동합니다.\n대물렌즈를 올리고 시료와의 간섭을 확인하세요.\n\n진행할까요?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        if r == QMessageBox.StandardButton.Yes:
            self.dm.stage_cmd("Find Index", self.dm.stage.find_index)
            self.log.emit("Find Index 시작")

    def set_locked(self, reason):
        self._locked = bool(reason)
        self.lock.set_reason(reason)
        for w in self._jog_buttons + self.go + [self.btn_go, self.step, self.speed, self.btn_conn]:
            w.setEnabled(not reason)

    # ---------------------------------------------------------------- 키보드
    def keyPressEvent(self, ev):  # noqa: N802
        keys = {Qt.Key.Key_Left: (-1, 0, 0), Qt.Key.Key_Right: (1, 0, 0), Qt.Key.Key_Up: (0, 1, 0),
                Qt.Key.Key_Down: (0, -1, 0), Qt.Key.Key_PageUp: (0, 0, 1), Qt.Key.Key_PageDown: (0, 0, -1)}
        if ev.key() in keys and self.hasFocus():
            self.jog(*keys[ev.key()])
            return
        super().keyPressEvent(ev)

    def focusInEvent(self, ev):  # noqa: N802
        self.kbd_hint.setText("키보드 이동 켜짐: 방향키 XY · PgUp/PgDn Z")
        set_role(self.kbd_hint, "pending")
        super().focusInEvent(ev)

    def focusOutEvent(self, ev):  # noqa: N802
        self.kbd_hint.setText("클릭 후 방향키·PgUp/PgDn으로 이동")
        set_role(self.kbd_hint, "hint")
        super().focusOutEvent(ev)

    def mousePressEvent(self, ev):  # noqa: N802
        self.setFocus()
        super().mousePressEvent(ev)
