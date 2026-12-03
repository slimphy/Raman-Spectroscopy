"""맵핑 탭: 기존 Mapping & Scan · Z-Corrected Mapping · Homoepi 탭을 하나로 합친 측정 화면.

스캔 순서(XY 우선 / Z 우선) × Z 기준(고정 / 보정면 / 표면 추적) × 취득 방식(장비에 맞춰 자동).
측정은 ScanWorker(QThread)가 ScanEngine을 돌리고, 맵 계산은 ProcessWorker가 따로 한다.
"""

from __future__ import annotations

import queue
import time
import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (QButtonGroup, QFileDialog, QFormLayout, QGridLayout, QLineEdit, QMessageBox,
                             QProgressBar, QRadioButton, QSplitter, QVBoxLayout, QWidget)

from .. import config
from ..acquisition.engine import ScanEngine
from ..acquisition.plan import ScanPlan, estimate_seconds, resolve_mode
from ..acquisition.zsurface import ZSurfaceModel, zc_load_surface_plane
from ..analysis.spectral import band_signal
from ..analysis.surface import detect_surface
from ..storage.maps import MapBuilder
from ..storage.scan_store import ScanStore, StoreError
from . import theme
from .surface_rule import SurfaceRuleBox
from .widgets import (FitStack, Section, button, check, combo, compact, dspin, hbox, ispin, label, make_plot,
                      scroll_column, set_role, vline)

MODE_TEXT = {
    "fly": ("HW fly", "빠른 축을 등속으로 움직이며 스테이지 위치 트리거로 촬영합니다. 줄마다 받은 프레임 수를 "
                      "확인하고, 모자라면 속도를 낮춰 그 줄을 다시 찍습니다."),
    "zfly": ("Z fly", "각 XY 포인트에서 Z를 등속으로 움직이며 Z 위치 트리거로 촬영합니다."),
    "hwstep": ("HW 트리거 스텝", "한 칸씩 이동하고 이동 끝에 위치 트리거로 촬영합니다. "
                                "SP로 속도가 바뀌지 않는 컨트롤러용입니다."),
    "sw": ("SW 스텝", "이동 → 대기 → 소프트웨어 트리거 → 새 프레임 번호 확인. "
                      "트리거 출력이 없는 장비에서도 위치와 스펙트럼이 어긋나지 않습니다."),
}
MODE_CHOICES = ["자동 (권장)", "HW fly", "HW 트리거 스텝", "SW 스텝"]
MODE_KEYS = ["auto", "fly", "hwstep", "sw"]
ZREF_KEYS = ["fixed", "surface", "track"]


def fmt_duration(sec):
    sec = int(round(max(0, sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}시간 {m:02d}분" if h else (f"{m}분 {s:02d}초" if m else f"{s}초")


# ====================================================================== 워커
class ScanWorker(QThread):
    unit = pyqtSignal(int, object, object)
    status = pyqtSignal(str)
    progress = pyqtSignal(int, int)
    ended = pyqtSignal(str, str)   # 결과, 오류 메시지

    def __init__(self, engine):
        super().__init__()
        self.engine = engine
        engine.on_unit = lambda i, a, m: self.unit.emit(i, a, m)
        engine.on_status = self.status.emit
        engine.on_progress = self.progress.emit

    def stop(self):
        self.engine.stop_event.set()

    def run(self):
        try:
            outcome, err = self.engine.run(), ""
        except Exception as exc:
            outcome, err = "error", f"{exc}\n\n{traceback.format_exc()}"
        self.ended.emit(outcome, err)


class FocusWorker(QThread):
    point = pyqtSignal(int, float, float, object, object)
    ended = pyqtSignal(str)

    def __init__(self, engine, points, start_z, track=True):
        super().__init__()
        self.engine, self.points, self.start_z, self.track = engine, points, start_z, track

    def stop(self):
        self.engine.stop_event.set()

    def run(self):
        try:
            self.engine.focus_points(self.points, self.start_z,
                                     on_point=lambda i, x, y, z, r: self.point.emit(i, x, y, z, r),
                                     track=self.track)
            self.ended.emit("")
        except Exception as exc:
            self.ended.emit(f"{exc}\n\n{traceback.format_exc()}")


class ProcessWorker(QThread):
    """맵 레이어 계산을 측정 스레드·GUI 스레드와 분리한다 (ALS 등 무거운 계산이 측정을 늦추지 않게)."""
    updated = pyqtSignal()

    def __init__(self, builder):
        super().__init__()
        self.builder = builder
        self.q = queue.Queue()

    def push(self, i, arrays, meta):
        self.q.put((i, arrays, meta))

    def finish(self):
        self.q.put(None)

    def run(self):
        last = 0.0
        while True:
            item = self.q.get()
            if item is None:
                break
            try:
                self.builder.add_unit(*item)
            except Exception:
                traceback.print_exc()
            if time.monotonic() - last > 0.2 or self.q.empty():
                last = time.monotonic()
                self.updated.emit()
        self.updated.emit()


# ====================================================================== 탭
class MappingTab(QWidget):
    scan_started = pyqtSignal(str)
    scan_progress = pyqtSignal(float, str)
    scan_finished = pyqtSignal(str)
    log = pyqtSignal(str)

    def __init__(self, dm, defs, setup):
        super().__init__()
        self.dm = dm
        self.defs = defs
        self.setup = setup
        self.surface_model = None
        self.worker = None
        self.focus_worker = None
        self.proc = None
        self.builder = None
        self.store = None
        self._last_pt = None
        self._t0 = 0.0
        self._done0 = 0
        self._was_live = False
        self._map_rect = QRectF(-1, -1, 2, 2)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self._build_settings())
        split.addWidget(self._build_view())
        split.setStretchFactor(1, 1)
        split.setSizes([330, 900])
        split.setCollapsible(0, False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(split)

        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.timeout.connect(self._draw_map)
        self._on_order()
        self._on_zref(self.z_ref.currentIndex())
        self.set_surface(None)
        self.update_summary()

    # ================================================================ 설정 열
    def _build_settings(self):
        area = Section("① 스캔 영역")
        g = QGridLayout()
        g.setHorizontalSpacing(4)
        g.setVerticalSpacing(4)
        for c, h in enumerate(["µm", "시작", "끝", "간격"]):
            g.addWidget(label(h, "muted"), 0, c)
        self.x_start, self.x_end = dspin(-20.0, -50000, 50000, 3), dspin(20.0, -50000, 50000, 3)
        self.x_step = dspin(1.0, 0.001, 10000, 3, 0.1)
        self.y_start, self.y_end = dspin(-15.0, -50000, 50000, 3), dspin(15.0, -50000, 50000, 3)
        self.y_step = dspin(1.0, 0.001, 10000, 3, 0.1)
        for r, (name, ws) in enumerate((("X", (self.x_start, self.x_end, self.x_step)),
                                        ("Y", (self.y_start, self.y_end, self.y_step))), start=1):
            g.addWidget(label(name, "muted"), r, 0)
            for c, w in enumerate(ws, start=1):
                compact(w, 58)
                g.addWidget(w, r, c)
                w.valueChanged.connect(self.update_summary)
        area.add_layout(g)
        self.lbl_points = label("", "badge")
        b_center = button("현재 위치 중심", tooltip="스테이지 현재 위치를 영역 중심으로 옮깁니다.")
        b_center.clicked.connect(self._center_here)
        self.b_vision = button("Vision ROI에서", tooltip="Vision 패널의 '선택 영역 → 맵핑 영역'과 같습니다.")
        self.b_vision.setEnabled(False)
        area.add_layout(hbox(self.lbl_points, None))
        area.add_layout(hbox(b_center, self.b_vision))

        order = Section("② 스캔 순서")
        self.rb_xy = QRadioButton("XY 우선")
        self.rb_z = QRadioButton("Z 우선")
        descs = ("면을 먼저 찍고 Z를 옮깁니다. 일반 맵핑·보정면 맵핑·Z-stack",
                 "XY 포인트마다 Z를 스윕합니다. 깊이 프로파일·두께(Homoepi)·Z 1D")
        for rb, desc in zip((self.rb_xy, self.rb_z), descs):
            rb.setObjectName("orderCard")
            rb.setSizePolicy(rb.sizePolicy().horizontalPolicy().Ignored, rb.sizePolicy().verticalPolicy().Fixed)
            order.add(rb)
            d = label(desc, "hint", wrap=True)
            d.setContentsMargins(22, 0, 0, 2)
            order.add(d)
        self.rb_xy.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.rb_xy)
        grp.addButton(self.rb_z)
        self.rb_xy.toggled.connect(self._on_order)

        self.z_stack = FitStack()
        w_xy = QWidget()
        lx = QVBoxLayout(w_xy)
        lx.setContentsMargins(0, 4, 0, 0)
        lx.setSpacing(4)
        self.z_planes = combo(["단일 평면", "Z-stack (여러 평면)"])
        self.z_plane_off = dspin(0.0, -1000, 1000, 3, 0.1, " µm",
                                 tooltip="기준 Z에서 얼마나 떨어진 면을 찍을지. 0이면 기준면 그대로. Z+ = 시료 안쪽.")
        f = QFormLayout()
        f.setHorizontalSpacing(8)
        f.addRow("Z 평면", self.z_planes)
        f.addRow("기준 대비 Z", self.z_plane_off)
        self._xy_form = f
        lx.addLayout(f)
        self.zs_start, self.zs_end, self.zs_step, self._zs_grid = self._z_range_grid(-2.0, 2.0, 1.0)
        lx.addWidget(self._zs_grid)
        self.z_planes.currentIndexChanged.connect(self._on_planes)
        self.z_plane_off.valueChanged.connect(self.update_summary)
        w_z = QWidget()
        lz = QVBoxLayout(w_z)
        lz.setContentsMargins(0, 4, 0, 0)
        lz.setSpacing(2)
        self.zr_start, self.zr_end, self.zr_step, zr_grid = self._z_range_grid(-5.0, 15.0, 0.5)
        lz.addWidget(zr_grid)
        self.lbl_zr = label("", "muted", wrap=True)
        lz.addWidget(self.lbl_zr)
        self.z_stack.addWidget(w_xy)
        self.z_stack.addWidget(w_z)
        order.add(self.z_stack)

        zref = Section("③ Z 기준")
        self.z_ref = combo(["고정 Z", "보정면 따라가기 (기울기·휨 보정)", "포인트마다 표면 추적 (Homoepi)"])
        self.z_ref.currentIndexChanged.connect(self._on_zref)
        zref.add(self.z_ref)
        self.zref_stack = FitStack()
        w0 = QWidget()
        f0 = QFormLayout(w0)
        f0.setContentsMargins(0, 2, 0, 0)
        self.z_fixed = compact(dspin(0.0, -1000, 1000, 3, 0.1, " µm", tooltip="스테이지 논리 좌표의 절대 Z"), 70)
        b_fz = button("현재 Z")
        b_fz.clicked.connect(lambda: self.z_fixed.setValue(self.dm.pos[2]))
        f0.addRow("기준 Z", hbox(self.z_fixed, b_fz))
        w1 = QWidget()
        l1 = QVBoxLayout(w1)
        l1.setContentsMargins(0, 2, 0, 0)
        self.lbl_surface = label("", "pending", wrap=True)
        b_points = button("기준점 · 자동 초점…", tooltip="기준점을 배치하고 각 점에서 아래 규칙으로 표면 Z를 찾아 면을 맞춥니다.")
        b_points.clicked.connect(self._open_surface_dialog)
        b_load = button("파일에서…")
        b_load.clicked.connect(self._load_surface)
        l1.addWidget(self.lbl_surface)
        l1.addLayout(hbox(b_points, b_load))
        w2 = QWidget()
        f2b = QFormLayout(w2)
        f2b.setContentsMargins(0, 2, 0, 0)
        f2b.setHorizontalSpacing(8)
        self.z_center = compact(dspin(0.0, -1000, 1000, 3, 0.1, " µm",
                                      tooltip="첫 포인트의 기준 Z. 이후에는 직전 포인트에서 찾은 표면을 씁니다."), 70)
        b_here = button("현재 Z")
        b_here.clicked.connect(lambda: self.z_center.setValue(self.dm.pos[2]))
        self.track_when = combo(["표면을 찾으면 갱신", "표면·계면 모두 찾으면 갱신 (기존 Homoepi)"])
        self.track_jump = dspin(2.0, 0.1, 100, 1, 0.5, " µm",
                                tooltip="직전 기준과 이보다 크게 다르면 잘못 찾은 것으로 보고 갱신하지 않습니다.")
        f2b.addRow("시작 기준 Z", hbox(self.z_center, b_here))
        f2b.addRow("갱신 조건", self.track_when)
        f2b.addRow("최대 변화", self.track_jump)
        f2b.addRow(label("못 찾거나 변화가 너무 크면 직전 기준을 그대로 쓰고, '표면 찾음' 레이어에 0으로 남깁니다.",
                         "hint", wrap=True))
        for w in (w0, w1, w2):
            self.zref_stack.addWidget(w)
        zref.add(self.zref_stack)
        self.rule_box = SurfaceRuleBox(self.defs)
        self.rule_box.changed.connect(lambda: self._last_pt and self._show_point(*self._last_pt))
        self.rule_box.b_test.clicked.connect(self._test_sweep)
        zref.add(self.rule_box)
        self.z_min = compact(dspin(-50.0, -10000, 10000, 2, 1.0, " µm"), 60)
        self.z_max = compact(dspin(50.0, -10000, 10000, 2, 1.0, " µm"), 60)
        self.z_min.valueChanged.connect(self.update_summary)
        self.z_max.valueChanged.connect(self.update_summary)
        zref.add_layout(hbox(label("Z 안전 범위", "muted"), self.z_min, label("~"), self.z_max))

        acq = Section("④ 취득 방식")
        self.mode = combo(MODE_CHOICES)
        self.mode.currentIndexChanged.connect(self.update_summary)
        self.lbl_mode = label("", "badge")
        self.lbl_mode_desc = label("", "hint", wrap=True)
        acq.add_layout(hbox(self.mode, self.lbl_mode))
        acq.add(self.lbl_mode_desc)
        f4 = QFormLayout()
        f4.setHorizontalSpacing(8)
        self.fast_axis = combo(["X", "Y"], tooltip="한 줄을 따라 측정하는 축")
        self.fast_axis.currentIndexChanged.connect(self.update_summary)
        self.unidir = check("단방향 (모든 줄을 같은 방향으로)",
                            tooltip="스틱슬립 스테이지는 같은 방향에서 접근해야 줄마다 밀림이 생기지 않습니다.")
        self.retries = ispin(2, 0, 10, " 회", tooltip="프레임 수가 모자라거나 도착에 실패한 줄을 자동으로 다시 찍는 횟수")
        self.settle = dspin(0.005, 0.0, 5.0, 3, 0.005, " s", tooltip="SW 스텝: 이동 명령 뒤 촬영 전 대기")
        self.n_avg = ispin(1, 1, 100, " 장", tooltip="SW 스텝: 한 점에서 평균할 프레임 수")
        self.pipeline = check("노출이 끝나면 바로 다음 이동 (실험)",
                              tooltip="SW 스텝에서 프레임 판독·전송을 기다리지 않고 이동을 시작해 시간을 줄입니다.")
        self.travel = dspin(1000.0, 1.0, 20000.0, 0, 100.0, " µm/s", tooltip="줄 사이 이동·복귀 속도")
        for w in (self.settle, self.n_avg, self.travel):
            w.valueChanged.connect(self.update_summary)
        self.unidir.toggled.connect(self.update_summary)
        f4.addRow("빠른 축", self.fast_axis)
        f4.addRow("", self.unidir)
        f4.addRow("줄 재측정", self.retries)
        f4.addRow("이동 속도", self.travel)
        f4.addRow("SW 대기", self.settle)
        f4.addRow("SW 평균", self.n_avg)
        f4.addRow("", self.pipeline)
        acq.add_layout(f4)

        calc = Section("⑤ 맵 계산", collapsed=True)
        self.map_gauss = check("Gaussian 평활 후 계산")
        self.map_als = check("ALS 배경 제거 후 계산", tooltip="점마다 계산이 무거워 표시가 늦어질 수 있습니다 (측정 속도에는 영향 없음).")
        self.intf_c = compact(dspin(975.0, -5000, 5000, 1, 1.0, " cm⁻¹"), 60)
        self.intf_w = compact(dspin(50.0, 1, 2000, 1, 1.0, " cm⁻¹"), 60)
        calc.add(label("레이어: 전체 강도, 적용 Z, 라이브 탭 '분석 구간'의 온도·채널·수식 "
                       "(Z 우선은 표면·계면·두께 추가). 원본 스펙트럼은 그대로 저장합니다.", "hint", wrap=True))
        calc.add(self.map_gauss)
        calc.add(self.map_als)
        calc.add_layout(hbox(label("계면 밴드", "muted"), self.intf_c, self.intf_w))

        save = Section("⑥ 저장")
        self.folder = QLineEdit(str(config.DEFAULT_DATA_DIR))
        b_browse = button("…")
        b_browse.setMaximumWidth(32)
        b_browse.clicked.connect(self._browse)
        save.add_layout(hbox(self.folder, b_browse))
        self.name = QLineEdit("sample01")
        f6 = QFormLayout()
        f6.addRow("이름", self.name)
        save.add_layout(f6)
        self.chk_home = check("끝나면 시작 위치로 복귀", False)
        save.add(self.chk_home)

        scroll, _ = scroll_column(area, order, zref, acq, calc, save)
        self.lbl_summary = label("", "summary", wrap=True)
        self.lbl_warn = label("", "pending", wrap=True)
        self.lbl_warn.hide()
        self.btn_start = button("▶  맵핑 시작", "primary")
        self.btn_start.setMinimumHeight(38)
        self.btn_start.clicked.connect(self._toggle_scan)
        b_resume = button("이어서 측정…", tooltip="중단된 측정 폴더를 골라 마지막 완료 단위 다음부터 계속합니다.")
        b_resume.clicked.connect(self._resume)
        col = QWidget()
        lay = QVBoxLayout(col)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(scroll, 1)
        foot = QVBoxLayout()
        foot.setContentsMargins(6, 0, 6, 4)
        foot.setSpacing(4)
        foot.addWidget(self.lbl_summary)
        foot.addWidget(self.lbl_warn)
        foot.addLayout(hbox(self.btn_start, b_resume))
        lay.addLayout(foot)
        self.settings_col = col
        self.apply_scale(theme.font_scale())
        return col

    def apply_scale(self, scale):
        self.settings_col.setMinimumWidth(int(290 * scale))
        self.settings_col.setMaximumWidth(int(470 * scale))

    def _z_range_grid(self, start, end, step):
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(0, 0, 0, 0)
        g.setHorizontalSpacing(4)
        g.setVerticalSpacing(2)
        for c, h in enumerate(["µm", "시작", "끝", "간격"]):
            g.addWidget(label(h, "muted"), 0, c)
        spins = (dspin(start, -1000, 1000, 3, 0.5), dspin(end, -1000, 1000, 3, 0.5), dspin(step, 0.01, 100, 3, 0.1))
        g.addWidget(label("Z", "muted"), 1, 0)
        for c, sp in enumerate(spins, start=1):
            compact(sp, 58)
            sp.setToolTip("기준 Z 대비 상대값 (기준은 ③ Z 기준). Z+ = 시료가 대물렌즈 쪽으로 = 초점이 시료 안으로")
            g.addWidget(sp, 1, c)
            sp.valueChanged.connect(self.update_summary)
        return (*spins, w)

    # ================================================================ 결과 보기
    def _build_view(self):
        self.layer_combo = combo([])
        self.layer_combo.setMinimumContentsLength(9)
        self.layer_combo.currentIndexChanged.connect(self._draw_map)
        self.plane = combo(["Z 평면 1"])
        self.plane.currentIndexChanged.connect(self._draw_map)
        self.plane.hide()
        self.cmap = combo(["viridis", "inferno", "magma", "cividis", "turbo"])
        self.cmap.currentIndexChanged.connect(lambda: self.cbar.setColorMap(pg.colormap.get(self.cmap.currentText())))
        self.chk_shift = check("행 밀림 보정",
                               tooltip="왕복 스캔에서 짝수/홀수 행이 한 칸씩 밀려 보일 때 표시만 보정합니다 (원본은 그대로).")
        self.chk_shift.toggled.connect(self._draw_map)
        b_export = button("이미지 저장")
        b_export.clicked.connect(self._export_png)
        bar = hbox(label("레이어", "muted"), self.layer_combo, self.plane, label("색", "muted"), self.cmap,
                   self.chk_shift, None, b_export, spacing=6, margins=(4, 2, 4, 2))

        self.map_plot = make_plot("Y (µm)", "X (µm)")
        self.map_plot.setAspectLocked(True)
        self.map_img = pg.ImageItem(axisOrder="row-major")
        self.map_plot.addItem(self.map_img)
        self.cbar = pg.ColorBarItem(values=(0, 1), colorMap=pg.colormap.get("viridis"), width=14, interactive=True)
        self.cbar.setImageItem(self.map_img, insert_in=self.map_plot.getPlotItem())
        self.marker = pg.ScatterPlotItem(size=11, symbol="+", pen=pg.mkPen("#ffffff", width=2))
        self.map_plot.addItem(self.marker)
        self.map_plot.scene().sigMouseClicked.connect(self._on_map_click)
        self.placeholder = pg.TextItem("‘▶ 맵핑 시작’을 누르면 여기에 맵이 한 줄씩 채워집니다.",
                                       color=theme.MUTED, anchor=(0.5, 0.5))
        self.map_plot.addItem(self.placeholder)
        self.map_plot.getPlotItem().vb.setRange(xRange=(-20, 20), yRange=(-15, 15))
        self.lbl_hover = label("맵을 클릭하면 그 지점의 스펙트럼(Z 우선이면 Z 프로파일)이 아래에 나옵니다.", "hint")

        self.pt_spec = make_plot("강도", "Raman shift (cm⁻¹)")
        self.pt_curve = self.pt_spec.plot(pen=pg.mkPen("#ffffff", width=1.2))
        self.z_prof = make_plot("표면 신호", "Z (µm)")
        self.z_curve = self.z_prof.plot(pen=pg.mkPen(theme.ACCENT, width=1), symbol="o", symbolSize=4,
                                        symbolBrush=theme.ACCENT, symbolPen=None)
        self.z_line = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.WARN, width=2))
        self.z_line_i = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.DANGER, width=1.5, style=Qt.PenStyle.DashLine))
        for ln in (self.z_line, self.z_line_i):
            ln.hide()
            self.z_prof.addItem(ln)
        bottom = QSplitter(Qt.Orientation.Horizontal)
        bottom.addWidget(self.pt_spec)
        bottom.addWidget(self.z_prof)
        bottom.setSizes([600, 300])
        vsplit = QSplitter(Qt.Orientation.Vertical)
        vsplit.addWidget(self.map_plot)
        vsplit.addWidget(bottom)
        vsplit.setSizes([520, 220])

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFormat("대기 중")
        self.lbl_eta = label("", "muted")
        self.lbl_timing = label("", "muted")
        self.lbl_timing.setSizePolicy(self.lbl_timing.sizePolicy().horizontalPolicy().Ignored,
                                      self.lbl_timing.sizePolicy().verticalPolicy().Preferred)
        self.lbl_timing.setMinimumWidth(80)
        self.lbl_status = label("", "muted", wrap=True)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        lay.addLayout(bar)
        lay.addWidget(vsplit, 1)
        lay.addWidget(self.lbl_hover)
        lay.addWidget(self.lbl_status)
        lay.addLayout(hbox(self.progress, self.lbl_eta, vline(), self.lbl_timing, spacing=8, margins=(4, 0, 4, 2)))
        return w

    # ================================================================ 셋업 / 저장
    def set_setup(self, setup):
        self.setup = setup
        self.b_vision.setEnabled("vision" in setup["features"])
        d = setup.get("defaults", {})
        self.fast_axis.setCurrentIndex(1 if d.get("fast_axis", "x") == "y" else 0)
        self.unidir.setChecked(bool(d.get("unidirectional", setup["caps"].get("stick_slip", False))))
        self.settle.setValue(float(setup["limits"].get("sw_settle_s", 0.005)))
        self.travel.setMaximum(float(setup["limits"]["max_speed_um_s"]))
        self.update_summary()

    def state(self):
        return {"plan": self.build_plan().to_dict(), "folder": self.folder.text(),
                "map_gauss": self.map_gauss.isChecked(), "map_als": self.map_als.isChecked()}

    def restore(self, s):
        if not s:
            return
        try:
            self.load_plan(ScanPlan.from_dict(s["plan"]))
        except Exception:
            pass
        self.folder.setText(s.get("folder", self.folder.text()))
        self.map_gauss.setChecked(s.get("map_gauss", False))
        self.map_als.setChecked(s.get("map_als", False))

    def build_plan(self):
        z_first = self.rb_z.isChecked()
        stack = (self.zs_start.value(), self.zs_end.value(), self.zs_step.value()) \
            if (not z_first and self.z_planes.currentIndex() == 1) else None
        return ScanPlan(
            x=(self.x_start.value(), self.x_end.value(), self.x_step.value()),
            y=(self.y_start.value(), self.y_end.value(), self.y_step.value()),
            order="z" if z_first else "xy", z_ref=ZREF_KEYS[self.z_ref.currentIndex()],
            z_fixed=self.z_fixed.value(), z_offset=self.z_plane_off.value(), z_stack=stack,
            z_sweep=(self.zr_start.value(), self.zr_end.value(), self.zr_step.value()),
            track_start=self.z_center.value(),
            track_update="surface+interface" if self.track_when.currentIndex() == 1 else "surface",
            track_max_jump=self.track_jump.value(), surface_rule=self.rule_box.rule(),
            surface_model=self.surface_model, mode=MODE_KEYS[self.mode.currentIndex()],
            fast_axis=self.fast_axis.currentText().lower(), unidirectional=self.unidir.isChecked(),
            retries=self.retries.value(), exposure=self.dm.exposure, n_avg=self.n_avg.value(),
            pipeline=self.pipeline.isChecked(), z_limits=(self.z_min.value(), self.z_max.value()),
            travel_speed=self.travel.value(), settle_s=self.settle.value(), return_home=self.chk_home.isChecked(),
            name=self.name.text().strip() or "scan", interface_band=(self.intf_c.value(), self.intf_w.value()))

    def load_plan(self, p: ScanPlan):
        for w, v in zip((self.x_start, self.x_end, self.x_step), p.x):
            w.setValue(v)
        for w, v in zip((self.y_start, self.y_end, self.y_step), p.y):
            w.setValue(v)
        (self.rb_z if p.order == "z" else self.rb_xy).setChecked(True)
        self.z_ref.setCurrentIndex(ZREF_KEYS.index(p.z_ref))
        self.z_fixed.setValue(p.z_fixed)
        self.z_plane_off.setValue(p.z_offset)
        self.z_planes.setCurrentIndex(1 if p.z_stack else 0)
        if p.z_stack:
            for w, v in zip((self.zs_start, self.zs_end, self.zs_step), p.z_stack):
                w.setValue(v)
        for w, v in zip((self.zr_start, self.zr_end, self.zr_step), p.z_sweep):
            w.setValue(v)
        self.z_center.setValue(p.track_start)
        self.track_when.setCurrentIndex(1 if p.track_update == "surface+interface" else 0)
        self.track_jump.setValue(p.track_max_jump)
        self.rule_box.set_rule(p.surface_rule)
        self.set_surface(p.surface_model)
        self.mode.setCurrentIndex(MODE_KEYS.index(p.mode))
        self.fast_axis.setCurrentIndex(1 if p.fast_axis == "y" else 0)
        self.unidir.setChecked(p.unidirectional)
        self.retries.setValue(p.retries)
        self.n_avg.setValue(p.n_avg)
        self.pipeline.setChecked(p.pipeline)
        self.z_min.setValue(p.z_limits[0])
        self.z_max.setValue(p.z_limits[1])
        self.travel.setValue(p.travel_speed)
        self.settle.setValue(p.settle_s)
        self.chk_home.setChecked(p.return_home)
        self.name.setText(p.name)
        self.intf_c.setValue(p.interface_band[0])
        self.intf_w.setValue(p.interface_band[1])

    def set_surface(self, model_dict):
        self.surface_model = model_dict
        if model_dict:
            m = ZSurfaceModel.from_dict(model_dict)
            self.lbl_surface.setText(m.describe().split("\n")[0])
            set_role(self.lbl_surface, "muted")
        else:
            self.lbl_surface.setText("보정면 없음 · 기준점을 측정하거나 파일에서 불러오세요")
            set_role(self.lbl_surface, "pending")
        self.update_summary()

    def set_area(self, x0, x1, y0, y1):
        self.x_start.setValue(x0)
        self.x_end.setValue(x1)
        self.y_start.setValue(y0)
        self.y_end.setValue(y1)

    # ================================================================ 화면 전환
    def _on_order(self, *_):
        z_first = self.rb_z.isChecked()
        self.z_stack.setCurrentIndex(1 if z_first else 0)
        self.z_ref.model().item(2).setEnabled(z_first)
        if not z_first and self.z_ref.currentIndex() == 2:
            self.z_ref.setCurrentIndex(0)
        self._on_planes()
        self.update_summary()

    def _on_planes(self, *_):
        stack = self.z_planes.currentIndex() == 1
        self._zs_grid.setVisible(stack)
        self.z_plane_off.setVisible(not stack)
        self._xy_form.labelForField(self.z_plane_off).setVisible(not stack)
        self.update_summary()

    def _on_zref(self, idx):
        self.zref_stack.setCurrentIndex(idx)
        self.rule_box.setVisible(idx in (1, 2))
        self.update_summary()

    def _center_here(self):
        x, y, _z = self.dm.pos
        hx = (self.x_end.value() - self.x_start.value()) / 2
        hy = (self.y_end.value() - self.y_start.value()) / 2
        self.set_area(x - hx, x + hx, y - hy, y + hy)

    def _browse(self):
        path = QFileDialog.getExistingDirectory(self, "저장 폴더", self.folder.text())
        if path:
            self.folder.setText(path)

    # ================================================================ 요약
    def update_summary(self, *_):
        if not hasattr(self, "lbl_summary"):
            return None, []
        plan = self.build_plan()
        mode, problem = resolve_mode(plan, self.setup["caps"])
        name, desc = MODE_TEXT[mode]
        self.lbl_mode.setText(name)
        self.lbl_mode_desc.setText(desc)
        nx, ny, nz = len(plan.xs), len(plan.ys), len(plan.z_rel)
        self.lbl_points.setText(f"{nx} × {ny} = {nx * ny:,} 포인트")
        total, per_pt = estimate_seconds(plan, self.setup["caps"], self.setup["limits"])
        if plan.order == "z":
            a, b = plan.z_sweep[0], plan.z_sweep[1]
            self.lbl_zr.setText(f"기준 {a:+g} ~ {b:+g} µm · 폭 {b - a:g} µm · 포인트당 Z {nz}개")
            self.rule_box.set_z_range(a, b, plan.z_sweep[2])
            shape = f"{nx} × {ny} 포인트 × Z {nz} (기준 {a:+g}~{b:+g} µm)"
        else:
            shape = f"{nx} × {ny}" + (f" × Z 평면 {nz}" if nz > 1 else "")
        n_spec = plan.n_spectra()
        n_pix = int(np.asarray(self.dm.last_spectrum).size) if self.dm.last_spectrum is not None else 2304
        gb = n_spec * n_pix * 4 / 1e9
        self.lbl_summary.setText(
            f"<b>{shape}</b> = 스펙트럼 {n_spec:,}개 (약 {gb:.2f} GB)<br>"
            f"방식 <b>{name}</b> · 노출 {plan.exposure * 1000:.1f} ms<br>"
            f"예상 소요 <b>{fmt_duration(total)}</b> "
            f"<span style='color:{theme.MUTED}'>(포인트당 ≈ {per_pt * 1000:.0f} ms, 대략값)</span>")
        problems = ([problem] if problem else []) + plan.validate()
        if problems:
            self.lbl_warn.setText("⚠ " + "\n⚠ ".join(problems))
            self.lbl_warn.show()
        else:
            self.lbl_warn.hide()
        if self.worker is None:
            self.btn_start.setEnabled(not problems)
        return plan, problems

    # ================================================================ 측정
    def _meta(self):
        dm = self.dm
        st = dm.stage
        return {"setup": self.setup.get("title"), "caps": self.setup["caps"], "limits": self.setup["limits"],
                "calibration": dm.calibration, "laser_nm": dm.calibration.get("laser", 532.0),
                "camera_geometry": dm.cam.geometry() if dm.cam_connected else {},
                "offsets": {a: float(getattr(st, f"offset_{a}", 0.0)) for a in "xyz"} if st else {},
                "items": self.defs.as_items(),
                "dark": None if dm.dark is None else np.asarray(dm.dark).tolist()}

    def _frame_width(self):
        """파수축 길이 = 카메라 스펙트럼 폭. 라이브 프레임이 있으면 그 폭, 없으면 한 장 찍어 본다."""
        if self.dm.last_spectrum is not None:
            return int(np.asarray(self.dm.last_spectrum).size)
        cam = self.dm.cam
        cam.set_trigger_mode("INTERNAL")
        cam.set_exposure(self.dm.exposure)
        cam.start_capture(4)
        try:
            f = None
            for _ in range(20):
                f = cam.grab_latest(500)
                if f is not None:
                    break
        finally:
            cam.stop_capture()
        if f is None:
            raise RuntimeError("카메라에서 프레임을 받지 못해 스펙트럼 폭을 알 수 없습니다.")
        return int(np.asarray(f).shape[-1])

    def _toggle_scan(self):
        if self.worker is not None:
            self.worker.stop()
            self.lbl_status.setText("중단 요청 — 지금 단위를 마치고 멈춥니다.")
            return
        plan, problems = self.update_summary()
        if problems:
            return
        if not (self.dm.cam_connected and self.dm.stage_connected):
            QMessageBox.warning(self, "맵핑", "카메라와 스테이지를 먼저 연결하세요.")
            return
        if not self.dm.calibrated:
            r = QMessageBox.question(self, "맵핑", "파수축 보정이 없습니다. 픽셀 축으로 저장하고 계속할까요?\n"
                                     "(분석 구간·표면 찾기 밴드는 cm⁻¹ 기준이라 맞지 않을 수 있습니다)")
            if r != QMessageBox.StandardButton.Yes:
                return
        mode, _ = resolve_mode(plan, self.setup["caps"])
        total, _ = estimate_seconds(plan, self.setup["caps"], self.setup["limits"])
        msg = (f"아래 조건으로 맵핑을 시작합니다.\n\n"
               f"• 포인트: {len(plan.xs)} × {len(plan.ys)}"
               + (f" × Z {len(plan.z_rel)}" if len(plan.z_rel) > 1 else "") + f" (스펙트럼 {plan.n_spectra():,}개)\n"
               f"• 순서: {'Z 우선' if plan.order == 'z' else 'XY 우선'}, Z 기준: {self.z_ref.currentText()}\n"
               f"• 취득 방식: {MODE_TEXT[mode][0]}\n• 예상 소요: {fmt_duration(total)}\n"
               f"• 저장: {self.folder.text()}\\{plan.name}_<날짜>\n\n"
               f"측정 중에는 라이브, 위치 자동 갱신, 수동 이동이 잠깁니다.")
        if QMessageBox.question(self, "맵핑 시작 확인", msg) != QMessageBox.StandardButton.Yes:
            return
        self._was_live = self.dm.live_running
        try:
            n_pix = self._frame_width()
            self.dm.begin_scan()
            waves = self.dm.waves(n_pix)
            ScanStore.check_disk(self.folder.text(), plan.n_spectra(), n_pix)
            store = ScanStore.create(self.folder.text(), plan.name, plan.to_dict(), self._meta(), waves)
        except Exception as exc:
            self.dm.end_scan()
            QMessageBox.critical(self, "맵핑", f"시작하지 못했습니다:\n{exc}")
            return
        self._launch(plan, store)

    def _resume(self):
        if self.busy():
            return
        path = QFileDialog.getExistingDirectory(self, "이어서 측정할 폴더", self.folder.text())
        if not path:
            return
        try:
            store = ScanStore(path)
        except StoreError as exc:
            QMessageBox.warning(self, "이어서 측정", str(exc))
            return
        plan = ScanPlan.from_dict(store.plan)
        done = len(store.completed())
        if plan.order == "xy":
            total = (len(plan.ys) if plan.fast_axis == "x" else len(plan.xs)) * len(plan.z_rel)
        else:
            total = len(plan.xs) * len(plan.ys)
        if done >= total:
            QMessageBox.information(self, "이어서 측정", "이미 끝난 측정입니다. 데이터 탭에서 열어 보세요.")
            return
        offs = store.meta.get("offsets", {})
        st_ = self.dm.stage
        cur = {a: float(getattr(st_, f"offset_{a}", 0.0)) for a in "xyz"} if st_ else {}
        diff = bool(offs and cur) and any(abs(offs.get(a, 0) - cur.get(a, 0)) > 1e-6 for a in "xyz")
        msg = (f"{Path(path).name}\n완료 {done}/{total} 단위 · 상태 {store.read_status().get('state', '?')}\n\n"
               "시료와 물리적 기준점이 그대로인지 확인하세요. 자동 재홈·원점 복귀는 하지 않습니다.")
        if diff:
            msg += ("\n\n저장된 영점 오프셋이 지금과 다릅니다. 계속하면 저장된 오프셋으로 맞춥니다.\n"
                    f"저장: {offs}\n현재: {cur}")
        if QMessageBox.question(self, "이어서 측정", msg) != QMessageBox.StandardButton.Yes:
            return
        if not (self.dm.cam_connected and self.dm.stage_connected):
            QMessageBox.warning(self, "이어서 측정", "카메라와 스테이지를 먼저 연결하세요.")
            return
        self._was_live = self.dm.live_running
        try:
            self.dm.begin_scan()
            if offs and st_ is not None:
                for a in "xyz":
                    setattr(st_, f"offset_{a}", float(offs.get(a, 0.0)))
            if store.meta.get("calibration"):
                self.dm.set_calibration(store.meta["calibration"])
        except Exception as exc:
            self.dm.end_scan()
            QMessageBox.critical(self, "이어서 측정", str(exc))
            return
        self.load_plan(plan)
        self._launch(plan, store)

    def _launch(self, plan, store):
        self.store = store
        items = store.meta.get("items") or self.defs.as_items()
        self.builder = MapBuilder(plan, store.waves, items, store.meta.get("laser_nm", 532.0),
                                  {"gaussian": self.map_gauss.isChecked(), "als": self.map_als.isChecked()},
                                  store.meta.get("dark"))
        for i in store.completed():   # 재개: 이미 찍은 단위부터 채운다
            self.builder.add_unit(i, *store.load(i))
        self.proc = ProcessWorker(self.builder)
        self.proc.updated.connect(lambda: self._redraw_timer.start(50))
        self.proc.start()
        self._prepare_view(plan)
        try:
            engine = ScanEngine(plan, self.dm.cam, self.dm.stage, store, self.setup, store.waves)
        except Exception as exc:
            self._finish("error", str(exc))
            return
        self.worker = ScanWorker(engine)
        self.worker.unit.connect(self._on_unit)
        self.worker.status.connect(self._on_status)
        self.worker.progress.connect(self._on_progress)
        self.worker.ended.connect(self._finish)
        self._t0 = time.monotonic()
        self._done0 = len(store.completed())
        self._last_pt = None
        self.btn_start.setText("■  중단")
        set_role(self.btn_start, "danger")
        self.btn_start.setEnabled(True)
        self.scan_started.emit("맵핑 중에는 잠깁니다 (맵핑 탭의 ■ 중단으로 멈춤)")
        self.log.emit(f"맵핑 시작: {store.path}")
        self.worker.start()

    def _prepare_view(self, plan):
        xs, ys = plan.xs, plan.ys
        nx, ny = len(xs), len(ys)
        dx = (xs[-1] - xs[0]) / (nx - 1) if nx > 1 else plan.x[2]
        dy = (ys[-1] - ys[0]) / (ny - 1) if ny > 1 else plan.y[2]
        self._map_rect = QRectF(xs[0] - dx / 2, ys[0] - dy / 2, dx * nx, dy * ny)
        self.placeholder.hide()
        self.layer_combo.blockSignals(True)
        self.layer_combo.clear()
        self.layer_combo.addItems(self.builder.names())
        self.layer_combo.blockSignals(False)
        self.plane.blockSignals(True)
        self.plane.clear()
        self.plane.addItems([f"Z {z:+g} µm" for z in (plan.z_rel if plan.order == "xy" else [0.0])])
        self.plane.setVisible(plan.order == "xy" and len(plan.z_rel) > 1)
        self.plane.blockSignals(False)
        self.map_plot.getPlotItem().vb.setRange(self._map_rect, padding=0.02)
        self.z_prof.setVisible(plan.order == "z")
        self.progress.setValue(0)
        self.lbl_status.setText("")

    def _on_unit(self, i, arrays, meta):
        if self.proc is not None:
            self.proc.push(i, arrays, meta)
        ms = meta.get("ms_per_point")
        if ms is not None:
            extra = f" · 재측정 {meta['attempts'] - 1}회" if meta.get("attempts", 1) > 1 else ""
            self.lbl_timing.setText(f"최근 단위: 포인트당 {ms:.1f} ms · {meta.get('how', '')}{extra}")

    def _on_status(self, s):
        self.lbl_status.setText(s)
        self.log.emit(s)

    def _on_progress(self, done, total):
        frac = done / max(1, total)
        self.progress.setValue(int(frac * 1000))
        self.progress.setFormat(f"{done} / {total} 단위 ({frac * 100:.0f}%)")
        new = done - self._done0
        if new > 0:
            eta = (time.monotonic() - self._t0) / new * (total - done)
            self.lbl_eta.setText(f"남은 시간 {fmt_duration(eta)}")
            self.scan_progress.emit(frac, f"남은 시간 {fmt_duration(eta)}")

    def _finish(self, outcome, err):
        self.worker = None
        if self.proc is not None:
            self.proc.finish()
            self.proc.wait(10000)
            self.proc = None
        self.dm.end_scan()
        self.btn_start.setText("▶  맵핑 시작")
        set_role(self.btn_start, "primary")
        text = {"completed": "완료", "stopped": "중단 — 완료된 단위는 저장됨",
                "error": "오류로 멈춤 — 완료된 단위는 저장됨"}.get(outcome, outcome)
        self.progress.setFormat(text)
        if self.store is not None:
            self.lbl_eta.setText(f"저장: {self.store.path}")
        self._draw_map()
        self.scan_finished.emit(text)
        self.log.emit(f"맵핑 {text}")
        if outcome == "error":
            QMessageBox.critical(self, "맵핑 오류", err.split("\n\n")[0] + "\n\n자세한 내용은 logs/raman.log를 보세요."
                                 "\n'이어서 측정'으로 마지막 완료 단위 다음부터 계속할 수 있습니다.")
        if self._was_live:
            self.dm.start_live()
        self.update_summary()

    # ================================================================ 보정면 / 시험 스윕
    def focus_engine(self, z_sweep):
        """기준점 측정·시험 스윕용 엔진 (저장소 없음)."""
        plan = self.build_plan()
        plan.order = "z"
        plan.z_ref = "fixed"
        plan.z_sweep = tuple(z_sweep)
        plan.retries = 1
        return ScanEngine(plan, self.dm.cam, self.dm.stage, None, self.setup, self.dm.waves(self._frame_width()))

    def _test_sweep(self):
        if self.busy():
            return
        if not (self.dm.cam_connected and self.dm.stage_connected):
            QMessageBox.warning(self, "시험 스윕", "카메라와 스테이지를 먼저 연결하세요.")
            return
        self._was_live = self.dm.live_running
        try:
            engine = self.focus_engine((self.zr_start.value(), self.zr_end.value(), self.zr_step.value()))
            self.dm.begin_scan()
        except Exception as exc:
            self.dm.end_scan()
            QMessageBox.warning(self, "시험 스윕", str(exc))
            return
        x, y, z = self.dm.pos
        self.focus_worker = FocusWorker(engine, [(x, y)], z, track=False)
        self.focus_worker.point.connect(lambda i, x_, y_, zz, r: self.rule_box.show_measured(zz, r["signal"], r))
        self.focus_worker.ended.connect(self._focus_done)
        self.rule_box.b_test.setEnabled(False)
        self.focus_worker.start()

    def _focus_done(self, err):
        self.focus_worker = None
        self.dm.end_scan()
        self.rule_box.b_test.setEnabled(True)
        if err:
            QMessageBox.warning(self, "시험 스윕", err.split("\n\n")[0])
        if self._was_live:
            self.dm.start_live()

    def _open_surface_dialog(self):
        from .surface_dialog import SurfaceDialog
        SurfaceDialog(self).exec()

    def _load_surface(self):
        path, _ = QFileDialog.getOpenFileName(self, "보정면 불러오기", self.folder.text(), "보정면 (*.json *.csv)")
        if not path:
            return
        try:
            model, _payload = zc_load_surface_plane(path)
            self.set_surface(model.to_dict())
            self.log.emit(f"보정면 불러옴: {Path(path).name}")
        except Exception as exc:
            QMessageBox.warning(self, "보정면", str(exc))

    # ================================================================ 맵 그리기
    def _draw_map(self, *_):
        if self.builder is None:
            return
        data = self.builder.layers.get(self.layer_combo.currentText())
        if data is None:
            return
        k = max(0, self.plane.currentIndex()) if data.shape[0] > 1 else 0
        shown = np.array(data[k], dtype=float)
        if self.chk_shift.isChecked():
            shown[1::2] = np.roll(shown[1::2], 1, axis=1)
            shown[1::2, 0] = np.nan
        finite = shown[np.isfinite(shown)]
        if finite.size:
            lo, hi = float(finite.min()), float(finite.max())
            hi = hi if hi > lo else lo + 1
            self.map_img.setImage(shown, autoLevels=False, levels=(lo, hi))
            self.map_img.setRect(self._map_rect)
            self.cbar.setLevels((lo, hi))

    def _export_png(self):
        path, _ = QFileDialog.getSaveFileName(self, "맵 이미지 저장", "map.png", "PNG (*.png)")
        if path:
            import pyqtgraph.exporters as ex
            ex.ImageExporter(self.map_plot.getPlotItem()).export(path)

    def _on_map_click(self, ev):
        if self.builder is None:
            return
        p = self.map_plot.getPlotItem().vb.mapSceneToView(ev.scenePos())
        r = self._map_rect
        _nz, ny, nx = self.builder.shape
        xi = int(np.clip((p.x() - r.left()) / r.width() * nx, 0, nx - 1))
        yi = int(np.clip((p.y() - r.top()) / r.height() * ny, 0, ny - 1))
        self._show_point(float(self.builder.plan.xs[xi]), float(self.builder.plan.ys[yi]))

    def _show_point(self, x, y):
        b = self.builder
        if b is None or self.store is None:
            return
        self._last_pt = (x, y)
        xi = int(np.argmin(np.abs(b.plan.xs - x)))
        yi = int(np.argmin(np.abs(b.plan.ys - y)))
        self.marker.setData([x], [y])
        k = max(0, self.plane.currentIndex()) if b.shape[0] > 1 else 0
        loc = b.locator.get((k, yi, xi))
        name = self.layer_combo.currentText()
        val = b.layers[name][k, yi, xi] if name in b.layers else np.nan
        self.lbl_hover.setText(f"X {x:.3f} µm, Y {y:.3f} µm · {name} = {val:.4g}" if np.isfinite(val)
                               else f"X {x:.3f} µm, Y {y:.3f} µm · 아직 측정 안 됨")
        if loc is None:
            return
        try:
            arrays, meta = self.store.load(loc[0])
        except Exception:
            return
        waves = self.store.waves
        if b.z_first:
            z, sp = arrays["z"], arrays["spectra"]
            sz = meta.get("surface_z")
            kk = int(np.argmin(np.abs(z - sz))) if sz is not None and np.isfinite(sz) else int(np.argmax(sp.max(axis=1)))
            self.pt_curve.setData(waves, sp[kk])
            self.pt_spec.setTitle(f"Z = {z[kk]:.2f} µm 스펙트럼", size="8pt", color=theme.MUTED)
            rule = self.rule_box.rule()
            sig = band_signal(waves, sp, *rule["band"])
            res = detect_surface(z, sig, rule["method"], rule["min_contrast"])
            self.z_curve.setData(z, sig)
            self.z_line.setVisible(bool(np.isfinite(res.z)))
            if np.isfinite(res.z):
                self.z_line.setPos(res.z)
            zi = meta.get("interface_z")
            ok_i = zi is not None and np.isfinite(zi)
            self.z_line_i.setVisible(bool(ok_i))
            if ok_i:
                self.z_line_i.setPos(zi)
            self.z_prof.setTitle(f"표면 {res.z:+.2f} µm" if res.ok else f"표면 못 찾음: {res.reason}",
                                 size="8pt", color=theme.MUTED if res.ok else theme.WARN)
        else:
            self.pt_curve.setData(waves, arrays["spectra"][loc[1]])
            self.pt_spec.setTitle(f"Z = {arrays['z'][loc[1]]:.2f} µm", size="8pt", color=theme.MUTED)

    # ================================================================ 종료
    def busy(self):
        return self.worker is not None or self.focus_worker is not None

    def stop_all(self):
        for w in (self.worker, self.focus_worker):
            if w is not None:
                w.stop()
