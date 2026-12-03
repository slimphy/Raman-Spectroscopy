#!/usr/bin/env python3
"""PyQt6 GUI for a 1D retarded inverse-square toy curvature model.

This is an educational scalar toy model, not general relativity.  Units are
chosen so that c = 1.  A uniformly moving source follows x_s(t) = beta * t and
is at x = 0 at observation time t = 0.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import numpy as np
from matplotlib import font_manager, rcParams
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True)
class ModelParameters:
    beta: float = 0.60
    softening: float = 0.20
    x_range: float = 6.0
    observation_distance: float = 2.0
    gm: float = 1.0

    def validate(self) -> None:
        if not -0.99 < self.beta < 0.99:
            raise ValueError("β는 -0.99와 0.99 사이여야 합니다.")
        if not math.isfinite(self.softening) or self.softening <= 0:
            raise ValueError("완화 길이 a는 0보다 큰 유한수여야 합니다.")
        if not math.isfinite(self.x_range) or self.x_range <= 0:
            raise ValueError("x 범위는 0보다 큰 유한수여야 합니다.")
        if not math.isfinite(self.observation_distance) or self.observation_distance <= 0:
            raise ValueError("관측 거리는 0보다 큰 유한수여야 합니다.")
        if not math.isfinite(self.gm) or self.gm <= 0:
            raise ValueError("GM은 0보다 큰 유한수여야 합니다.")


def configure_matplotlib_fonts() -> None:
    """Prefer an installed Korean-capable font without requiring one specific OS."""
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    for candidate in ("Malgun Gothic", "Noto Sans KR", "AppleGothic", "NanumGothic"):
        if candidate in installed:
            rcParams["font.family"] = candidate
            break
    rcParams["axes.unicode_minus"] = False


def retarded_time(x: np.ndarray | float, beta: float) -> np.ndarray:
    """Return t_r at observation time 0 for x_s(t)=beta*t and c=1."""
    values = np.asarray(x, dtype=float)
    return np.where(values >= 0.0, -values / (1.0 - beta), values / (1.0 + beta))


def calculate_fields(params: ModelParameters, samples: int = 1601):
    """Calculate x, retarded time/distance, magnitude, and signed inward field."""
    params.validate()
    if samples < 101:
        raise ValueError("표본 수는 101 이상이어야 합니다.")

    x = np.linspace(-params.x_range, params.x_range, samples)
    tr = retarded_time(x, params.beta)
    r_ret = -tr  # c=1 and t_obs=0, so r_ret = |t_obs-t_r|.
    magnitude = params.gm / (r_ret * r_ret + params.softening**2)
    signed = -np.sign(x) * magnitude
    signed[np.isclose(x, 0.0)] = 0.0
    return x, tr, r_ret, magnitude, signed


class CurvatureCanvas(FigureCanvas):
    def __init__(self) -> None:
        self.figure = Figure(figsize=(10.5, 8.2), constrained_layout=True)
        super().__init__(self.figure)
        self.setToolTip(
            "위: 곡률 크기, 가운데: 부호 있는 안쪽 장, 아래: 지연 사건의 시공간 도식"
        )

    def update_figure(self, params: ModelParameters) -> None:
        x, _tr, _r_ret, magnitude, signed = calculate_fields(params)
        self.figure.clear()
        grid = self.figure.add_gridspec(3, 1, height_ratios=(1.0, 1.0, 1.25))
        ax_mag = self.figure.add_subplot(grid[0, 0])
        ax_signed = self.figure.add_subplot(grid[1, 0], sharex=ax_mag)
        ax_space = self.figure.add_subplot(grid[2, 0])

        source_x = 0.0
        ax_mag.plot(x, magnitude, color="#2c7fb8", linewidth=2.0)
        ax_mag.axvline(source_x, color="0.45", linewidth=0.9, linestyle="--")
        ax_mag.set_ylabel("곡률 크기 κ")
        ax_mag.set_title(
            rf"지연 역제곱 곡률  $\kappa=GM/(r_{{ret}}^2+a^2)$   (β={params.beta:.2f})"
        )
        ax_mag.grid(True, alpha=0.25)

        ax_signed.plot(x, signed, color="#d95f0e", linewidth=2.0)
        ax_signed.axhline(0.0, color="0.45", linewidth=0.9)
        ax_signed.axvline(source_x, color="0.45", linewidth=0.9, linestyle="--")
        ax_signed.set_xlabel("현재 질량 위치로부터의 x  (c=1 단위)")
        ax_signed.set_ylabel("안쪽 장 F(x)")
        ax_signed.set_title("부호 있는 안쪽 방향 장  (x>0: 왼쪽, x<0: 오른쪽)")
        ax_signed.grid(True, alpha=0.25)

        self._draw_spacetime(ax_space, params)
        self.draw_idle()

    @staticmethod
    def _draw_spacetime(ax, params: ModelParameters) -> None:
        d = params.observation_distance
        observations = (-d, d)
        colors = ("#1b9e77", "#7570b3")
        events = []

        for obs_x, color in zip(observations, colors):
            tr = float(retarded_time(obs_x, params.beta))
            src_x = params.beta * tr
            events.append((obs_x, tr, src_x, color))

        t_min = min(event[1] for event in events)
        t_floor = min(-0.5, 1.18 * t_min)
        times = np.linspace(t_floor, 0.0, 400)
        ax.plot(params.beta * times, times, color="#222222", linewidth=2.2,
                label="질량의 세계선  x=βt")

        for index, (obs_x, tr, src_x, color) in enumerate(events, start=1):
            ax.plot([src_x, obs_x], [tr, 0.0], color=color, linewidth=1.8,
                    label=f"관측점 {index}의 과거방향 빛 경로")
            ax.scatter([src_x], [tr], color=color, marker="o", s=45, zorder=5)
            ax.scatter([obs_x], [0.0], color=color, marker="D", s=45, zorder=5)
            ax.annotate(
                f"지연 사건\n(x={src_x:.2f}, t={tr:.2f})",
                (src_x, tr), xytext=(7, -4), textcoords="offset points", fontsize=8,
            )
            ax.annotate(
                f"관측 {obs_x:+.2f}", (obs_x, 0.0), xytext=(5, 6),
                textcoords="offset points", fontsize=8,
            )

        all_x = [event[0] for event in events] + [event[2] for event in events]
        margin = max(0.5, 0.12 * (max(all_x) - min(all_x) or 1.0))
        ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
        ax.set_ylim(t_floor, max(0.12, -0.04 * t_floor))
        ax.set_xlabel("x  (c=1 단위)")
        ax.set_ylabel("시간 t  (관측 시각 = 0)")
        ax.set_title("시공간 도식: 관측점에 도달한 정보가 출발한 지연 소스 사건")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("1차원 지연 곡률 Toy Model")
        self.resize(1180, 900)
        self._build_ui()
        self.reset_defaults()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)

        warning = QLabel(
            "주의: 교육용 1차원 스칼라 장난감 모델입니다. 일반상대론의 중력장, "
            "중력 수차 상쇄, 속도·가속도 항을 구현한 것이 아닙니다."
        )
        warning.setWordWrap(True)
        warning.setStyleSheet(
            "QLabel { background:#fff3cd; color:#5f4500; border:1px solid #e2c46d; "
            "padding:8px; border-radius:4px; }"
        )
        warning.setFont(QFont("", 10, QFont.Weight.DemiBold))
        outer.addWidget(warning)

        content = QHBoxLayout()
        outer.addLayout(content, stretch=1)

        controls = QFrame()
        controls.setFrameShape(QFrame.Shape.StyledPanel)
        controls.setMaximumWidth(285)
        panel = QVBoxLayout(controls)
        form = QFormLayout()
        panel.addLayout(form)

        self.beta_slider = QSlider(Qt.Orientation.Horizontal)
        self.beta_slider.setRange(-95, 95)
        self.beta_slider.setSingleStep(1)
        self.beta_slider.setPageStep(5)
        self.beta_slider.setToolTip("질량의 등속도 β=v/c. 범위는 -0.95~0.95입니다.")
        self.beta_value = QLabel("0.60")
        beta_box = QHBoxLayout()
        beta_box.addWidget(self.beta_slider, stretch=1)
        beta_box.addWidget(self.beta_value)
        form.addRow("속도 β = v/c", beta_box)

        self.softening = self._spin(0.001, 20.0, 0.01, 3,
                                    "원점의 발산을 막는 완화 길이 a입니다.")
        form.addRow("완화 길이 a", self.softening)

        self.x_range = self._spin(0.2, 1000.0, 0.5, 2,
                                  "장 그래프에 표시할 -X~+X 범위입니다.")
        form.addRow("x 범위 ±X", self.x_range)

        self.obs_distance = self._spin(0.01, 1000.0, 0.1, 2,
                                       "시공간 도식의 두 관측점 거리 ±d입니다.")
        form.addRow("관측 거리 d", self.obs_distance)

        self.gm = self._spin(0.0001, 1_000_000.0, 0.1, 4,
                             "곡률 전체 크기를 정하는 GM입니다.")
        form.addRow("GM", self.gm)

        reset = QPushButton("기본값으로 되돌리기")
        reset.setToolTip("모든 매개변수를 시작값으로 복원합니다.")
        reset.clicked.connect(self.reset_defaults)
        panel.addWidget(reset)

        formula = QLabel(
            "가정\n"
            "• c = 1, 관측 시각 t = 0\n"
            "• xₛ(t) = βt\n"
            "• −tᵣ = |x − xₛ(tᵣ)|\n"
            "• κ = GM/(rᵣₑₜ² + a²)\n\n"
            "β가 양수이면 오른쪽으로 움직입니다. 그래프는 입력을 바꾸는 즉시 갱신됩니다."
        )
        formula.setWordWrap(True)
        formula.setToolTip("지연시간은 과거 빛원뿔 조건으로 결정됩니다.")
        panel.addWidget(formula)
        panel.addStretch(1)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        panel.addWidget(self.status)

        content.addWidget(controls)
        self.canvas = CurvatureCanvas()
        content.addWidget(self.canvas, stretch=1)

        self.beta_slider.valueChanged.connect(self._on_beta_changed)
        for spin in (self.softening, self.x_range, self.obs_distance, self.gm):
            spin.valueChanged.connect(self.refresh_plot)

    @staticmethod
    def _spin(minimum, maximum, step, decimals, tooltip) -> QDoubleSpinBox:
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setSingleStep(step)
        widget.setDecimals(decimals)
        widget.setKeyboardTracking(False)
        widget.setToolTip(tooltip)
        return widget

    def _on_beta_changed(self, value: int) -> None:
        self.beta_value.setText(f"{value / 100.0:.2f}")
        self.refresh_plot()

    def current_parameters(self) -> ModelParameters:
        return ModelParameters(
            beta=self.beta_slider.value() / 100.0,
            softening=self.softening.value(),
            x_range=self.x_range.value(),
            observation_distance=self.obs_distance.value(),
            gm=self.gm.value(),
        )

    def refresh_plot(self) -> None:
        try:
            params = self.current_parameters()
            params.validate()
            self.canvas.update_figure(params)
            if params.observation_distance > params.x_range:
                self.status.setText("참고: 관측 거리 d가 장 그래프의 x 범위보다 큽니다.")
                self.status.setStyleSheet("color:#8a5a00;")
            else:
                self.status.setText("입력값 정상")
                self.status.setStyleSheet("color:#267326;")
        except (ValueError, FloatingPointError) as exc:
            self.status.setText(f"입력 오류: {exc}")
            self.status.setStyleSheet("color:#a40000;")
        except Exception as exc:  # Keep bad UI state from crashing the application.
            self.status.setText(f"그래프를 갱신하지 못했습니다: {exc}")
            self.status.setStyleSheet("color:#a40000;")

    def reset_defaults(self) -> None:
        defaults = ModelParameters()
        widgets = (self.beta_slider, self.softening, self.x_range,
                   self.obs_distance, self.gm)
        for widget in widgets:
            widget.blockSignals(True)
        self.beta_slider.setValue(round(defaults.beta * 100))
        self.softening.setValue(defaults.softening)
        self.x_range.setValue(defaults.x_range)
        self.obs_distance.setValue(defaults.observation_distance)
        self.gm.setValue(defaults.gm)
        for widget in widgets:
            widget.blockSignals(False)
        self.beta_value.setText(f"{defaults.beta:.2f}")
        self.refresh_plot()


def main() -> int:
    configure_matplotlib_fonts()
    app = QApplication(sys.argv)
    app.setApplicationName("Retarded Curvature Toy Model")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ImportError as exc:
        print("필수 패키지가 없습니다. 'pip install PyQt6 matplotlib numpy'를 실행하세요.")
        print(exc)
        raise
