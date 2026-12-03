"""Tkinter GUI for constrained two-peak MoS2 Raman map analysis."""

from __future__ import annotations

import os
import queue
import sys
import threading
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
import tkinter as tk
from PIL import Image, ImageDraw, ImageTk
from tkinter import filedialog, messagebox, ttk

from mos2_analysis import (
    AnalysisCancelled,
    AnalysisConfig,
    AnalysisResult,
    LAYER_NAMES,
    LoadedMap,
    PreparedMap,
    export_result_csv,
    fit_map,
    load_mapping_csv,
    prepare_map,
    selected_spectrum_dataframe,
    summary_text,
)


APP_TITLE = "MoS₂ Raman Layer Map Analyzer"

MAP_MODES = {
    "층수 후보": "layer",
    "피크 간격 Δ (cm⁻¹)": "delta",
    "E 피크 위치 (cm⁻¹)": "center_e",
    "A 피크 위치 (cm⁻¹)": "center_a",
    "E 피크 세기": "amplitude_e",
    "A 피크 세기": "amplitude_a",
    "최소 피크 SNR": "snr",
    "피팅 R²": "r2",
    "Δ 표준불확도 (cm⁻¹)": "delta_se",
    "피팅 RMSE": "rmse",
    "MoS₂ signal score": "signal",
    "유효 피팅 마스크": "valid",
}

CONTINUOUS_PALETTE = np.array(
    [
        [68, 1, 84],
        [59, 82, 139],
        [33, 145, 140],
        [94, 201, 98],
        [253, 231, 37],
    ],
    dtype=float,
)

LAYER_COLORS = np.array(
    [
        [45, 45, 48],       # unclassified
        [47, 126, 216],     # 1L
        [54, 171, 95],      # 2L
        [245, 166, 35],     # 3L
        [220, 72, 67],      # 4L+
        [151, 93, 196],     # boundary / ambiguous
    ],
    dtype=np.uint8,
)


def _interpolate_palette(normalized: np.ndarray) -> np.ndarray:
    normalized = np.clip(normalized, 0.0, 1.0)
    position = normalized * (len(CONTINUOUS_PALETTE) - 1)
    lower = np.floor(position).astype(int)
    upper = np.minimum(lower + 1, len(CONTINUOUS_PALETTE) - 1)
    fraction = (position - lower)[..., None]
    return ((1.0 - fraction) * CONTINUOUS_PALETTE[lower] + fraction * CONTINUOUS_PALETTE[upper]).astype(np.uint8)


def colorize_map(
    grid: np.ndarray,
    categorical: bool = False,
    display_range: Optional[tuple[float, float]] = None,
) -> tuple[Image.Image, tuple[float, float]]:
    grid = np.asarray(grid)
    if categorical:
        codes = np.nan_to_num(grid, nan=0.0).astype(int)
        codes = np.clip(codes, 0, len(LAYER_COLORS) - 1)
        rgb = LAYER_COLORS[codes]
        return Image.fromarray(rgb.astype(np.uint8), mode="RGB"), (0.0, 5.0)

    valid = np.isfinite(grid)
    if not np.any(valid):
        return Image.fromarray(np.full((*grid.shape, 3), 45, dtype=np.uint8), mode="RGB"), (0.0, 1.0)
    if display_range is None:
        low, high = np.percentile(grid[valid], [2.0, 98.0])
    else:
        low, high = display_range
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low = float(np.nanmin(grid))
        high = float(np.nanmax(grid))
    if high <= low:
        high = low + 1.0
    normalized = (grid - low) / (high - low)
    rgb = _interpolate_palette(np.nan_to_num(normalized, nan=0.0))
    rgb[~valid] = np.array([45, 45, 48], dtype=np.uint8)
    return Image.fromarray(rgb, mode="RGB"), (float(low), float(high))


class SpectrumCanvas(tk.Canvas):
    def __init__(self, master: tk.Misc, **kwargs):
        super().__init__(master, background="#ffffff", highlightthickness=1, highlightbackground="#bbbbbb", **kwargs)
        self._series: list[tuple[np.ndarray, np.ndarray, str, str]] = []
        self._title = "대표 스펙트럼"
        self.bind("<Configure>", lambda _event: self.redraw())

    def set_data(
        self,
        title: str,
        series: list[tuple[np.ndarray, np.ndarray, str, str]],
    ) -> None:
        self._title = title
        self._series = series
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        width = max(self.winfo_width(), 320)
        height = max(self.winfo_height(), 240)
        left, right, top, bottom = 58, 18, 32, 46
        self.create_text(width / 2, 15, text=self._title, font=("Segoe UI", 10, "bold"), fill="#222222")
        if not self._series:
            self.create_text(width / 2, height / 2, text="스펙트럼을 불러오면 여기에 표시됩니다.", fill="#777777")
            return

        all_x = np.concatenate([item[0][np.isfinite(item[0])] for item in self._series])
        all_y = np.concatenate([item[1][np.isfinite(item[1])] for item in self._series])
        if not len(all_x) or not len(all_y):
            return
        xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
        ymin, ymax = np.percentile(all_y, [1.0, 99.5])
        if ymax <= ymin:
            ymax = ymin + 1.0

        plot_w = max(width - left - right, 10)
        plot_h = max(height - top - bottom, 10)

        def px(value: np.ndarray | float) -> np.ndarray | float:
            return left + (np.asarray(value) - xmin) / max(xmax - xmin, 1e-9) * plot_w

        def py(value: np.ndarray | float) -> np.ndarray | float:
            return top + (ymax - np.asarray(value)) / max(ymax - ymin, 1e-9) * plot_h

        for tick in np.linspace(xmin, xmax, 6):
            x_pos = float(px(tick))
            self.create_line(x_pos, top, x_pos, top + plot_h, fill="#eeeeee")
            self.create_text(x_pos, top + plot_h + 17, text=f"{tick:.0f}", fill="#555555", font=("Segoe UI", 8))
        for tick in np.linspace(ymin, ymax, 5):
            y_pos = float(py(tick))
            self.create_line(left, y_pos, left + plot_w, y_pos, fill="#eeeeee")
            self.create_text(left - 7, y_pos, text=f"{tick:.0f}", anchor="e", fill="#555555", font=("Segoe UI", 8))
        self.create_line(left, top, left, top + plot_h, fill="#333333")
        self.create_line(left, top + plot_h, left + plot_w, top + plot_h, fill="#333333")
        self.create_text(left + plot_w / 2, height - 8, text="Raman shift (cm⁻¹)", fill="#333333", font=("Segoe UI", 9))

        legend_x = left + 8
        for index, (x_data, y_data, color, label) in enumerate(self._series):
            valid = np.isfinite(x_data) & np.isfinite(y_data)
            if np.count_nonzero(valid) < 2:
                continue
            points = np.column_stack((px(x_data[valid]), py(y_data[valid]))).ravel().tolist()
            self.create_line(*points, fill=color, width=2 if index else 1)
            legend_y = top + 10 + index * 18
            self.create_line(legend_x, legend_y, legend_x + 22, legend_y, fill=color, width=2)
            self.create_text(legend_x + 28, legend_y, text=label, anchor="w", fill="#222222", font=("Segoe UI", 8))


class MoS2MapAnalyzerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1500x900")
        self.minsize(1180, 720)

        self.events: queue.Queue[tuple] = queue.Queue()
        self.cancel_event: Optional[threading.Event] = None
        self.worker: Optional[threading.Thread] = None
        self.loaded: Optional[LoadedMap] = None
        self.prepared: Optional[PreparedMap] = None
        self.result: Optional[AnalysisResult] = None
        self.selected_row: Optional[int] = None
        self.map_photo: Optional[ImageTk.PhotoImage] = None
        self.map_native_image: Optional[Image.Image] = None
        self.map_bbox: Optional[tuple[int, int, int, int]] = None
        self.current_grid: Optional[np.ndarray] = None
        self.current_range: tuple[float, float] = (0.0, 1.0)

        self._make_variables()
        self._build_ui()
        self.after(100, self._poll_events)

    def _make_variables(self) -> None:
        default_file = Path.cwd() / "MoS2_20000x20000_100um_100ms.csv"
        self.file_var = tk.StringVar(value=str(default_file) if default_file.exists() else "")
        self.status_var = tk.StringVar(value="CSV 파일을 선택한 뒤 ‘파일 불러오기’를 누르세요.")
        self.progress_var = tk.DoubleVar(value=0.0)
        self.map_mode_var = tk.StringVar(value="층수 후보")
        self.range_min_var = tk.StringVar(value="")
        self.range_max_var = tk.StringVar(value="")
        self.auto_range_var = tk.BooleanVar(value=True)
        self.spatial_bin_var = tk.IntVar(value=3)
        self.top_percent_var = tk.DoubleVar(value=5.0)
        self.despike_var = tk.BooleanVar(value=True)
        self.axis_offset_var = tk.DoubleVar(value=0.0)
        self.fit_min_var = tk.DoubleVar(value=365.0)
        self.fit_max_var = tk.DoubleVar(value=425.0)
        self.e_min_var = tk.DoubleVar(value=375.0)
        self.e_max_var = tk.DoubleVar(value=397.0)
        self.a_min_var = tk.DoubleVar(value=397.0)
        self.a_max_var = tk.DoubleVar(value=423.0)
        self.min_snr_var = tk.DoubleVar(value=3.0)
        self.min_r2_var = tk.DoubleVar(value=0.60)
        self.max_se_var = tk.DoubleVar(value=0.80)
        self.se_floor_var = tk.DoubleVar(value=0.35)
        self.layer_1_var = tk.DoubleVar(value=21.5)
        self.layer_2_var = tk.DoubleVar(value=23.5)
        self.layer_3_var = tk.DoubleVar(value=24.5)

    def _build_ui(self) -> None:
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))

        top = ttk.Frame(self, padding=(10, 8))
        top.pack(fill="x")
        ttk.Label(top, text="파일").pack(side="left")
        ttk.Entry(top, textvariable=self.file_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(top, text="찾아보기…", command=self._browse_file).pack(side="left", padx=3)
        self.load_button = ttk.Button(top, text="파일 불러오기", style="Accent.TButton", command=self._start_load)
        self.load_button.pack(side="left", padx=3)

        progress_frame = ttk.Frame(self, padding=(10, 0, 10, 8))
        progress_frame.pack(fill="x")
        ttk.Progressbar(progress_frame, variable=self.progress_var, maximum=100.0).pack(side="left", fill="x", expand=True)
        self.cancel_button = ttk.Button(progress_frame, text="취소", command=self._cancel, state="disabled")
        self.cancel_button.pack(side="left", padx=(8, 0))
        ttk.Label(progress_frame, textvariable=self.status_var, width=62).pack(side="left", padx=(10, 0))

        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        control_outer = ttk.Frame(body, width=320)
        visual_outer = ttk.Panedwindow(body, orient="horizontal")
        body.add(control_outer, weight=0)
        body.add(visual_outer, weight=1)

        self._build_controls(control_outer)

        map_frame = ttk.Labelframe(visual_outer, text="2D Map", padding=6)
        spectrum_frame = ttk.Labelframe(visual_outer, text="Spectrum & Fit", padding=6)
        visual_outer.add(map_frame, weight=3)
        visual_outer.add(spectrum_frame, weight=2)

        map_toolbar = ttk.Frame(map_frame)
        map_toolbar.pack(fill="x", pady=(0, 5))
        ttk.Label(map_toolbar, text="표시 항목").pack(side="left")
        mode_combo = ttk.Combobox(
            map_toolbar,
            textvariable=self.map_mode_var,
            values=list(MAP_MODES),
            state="readonly",
            width=24,
        )
        mode_combo.pack(side="left", padx=5)
        mode_combo.bind("<<ComboboxSelected>>", lambda _event: self._render_map())
        ttk.Checkbutton(map_toolbar, text="자동 범위", variable=self.auto_range_var, command=self._render_map).pack(side="left", padx=(10, 2))
        ttk.Entry(map_toolbar, textvariable=self.range_min_var, width=8).pack(side="left")
        ttk.Label(map_toolbar, text="–").pack(side="left")
        ttk.Entry(map_toolbar, textvariable=self.range_max_var, width=8).pack(side="left")
        ttk.Button(map_toolbar, text="적용", command=self._render_map).pack(side="left", padx=4)

        self.map_canvas = tk.Canvas(map_frame, background="#202124", highlightthickness=0)
        self.map_canvas.pack(fill="both", expand=True)
        self.map_canvas.bind("<Configure>", lambda _event: self._render_map())
        self.map_canvas.bind("<Button-1>", self._on_map_click)
        self.map_range_label = ttk.Label(map_frame, text="표시 범위: —")
        self.map_range_label.pack(fill="x", pady=(4, 0))

        self.spectrum_canvas = SpectrumCanvas(spectrum_frame, height=420)
        self.spectrum_canvas.pack(fill="both", expand=True)
        self.info_text = tk.Text(spectrum_frame, height=15, wrap="word", font=("Consolas", 9))
        self.info_text.pack(fill="x", pady=(6, 0))
        self.info_text.insert("1.0", "분석 전입니다.")
        self.info_text.configure(state="disabled")

    def _build_controls(self, parent: ttk.Frame) -> None:
        canvas = tk.Canvas(parent, highlightthickness=0, width=320)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        controls = ttk.Frame(canvas, padding=(4, 0, 8, 8))
        controls.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=controls, anchor="nw", width=305)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        preprocessing = ttk.Labelframe(controls, text="1. 전처리", padding=8)
        preprocessing.pack(fill="x", pady=(0, 8))
        self._combo_row(preprocessing, "공간 평균", self.spatial_bin_var, [1, 3, 5, 7], suffix="× 동일 크기")
        self._entry_row(preprocessing, "대표 상위 비율", self.top_percent_var, suffix="%")
        self._entry_row(preprocessing, "파수축 offset", self.axis_offset_var, suffix="cm⁻¹ 빼기")
        ttk.Checkbutton(preprocessing, text="cosmic spike 억제", variable=self.despike_var).pack(anchor="w", pady=2)

        fitting = ttk.Labelframe(controls, text="2. 두 피크 동시 피팅", padding=8)
        fitting.pack(fill="x", pady=(0, 8))
        self._range_row(fitting, "피팅 구간", self.fit_min_var, self.fit_max_var)
        self._range_row(fitting, "E 피크 구간", self.e_min_var, self.e_max_var)
        self._range_row(fitting, "A 피크 구간", self.a_min_var, self.a_max_var)
        ttk.Label(
            fitting,
            text="대표 고신호 스펙트럼에서 pseudo-Voigt\n선폭을 먼저 구하고 픽셀별 선폭은 고정합니다.",
            foreground="#555555",
            justify="left",
        ).pack(anchor="w", pady=(5, 0))

        quality = ttk.Labelframe(controls, text="3. 신뢰도 기준", padding=8)
        quality.pack(fill="x", pady=(0, 8))
        self._entry_row(quality, "최소 SNR", self.min_snr_var)
        self._entry_row(quality, "최소 R²", self.min_r2_var)
        self._entry_row(quality, "최대 Δ SE", self.max_se_var, suffix="cm⁻¹")
        self._entry_row(quality, "불확도 floor", self.se_floor_var, suffix="cm⁻¹")

        layer = ttk.Labelframe(controls, text="4. Reference-free 층수 경계", padding=8)
        layer.pack(fill="x", pady=(0, 8))
        self._entry_row(layer, "1L/2L", self.layer_1_var, suffix="cm⁻¹")
        self._entry_row(layer, "2L/3L", self.layer_2_var, suffix="cm⁻¹")
        self._entry_row(layer, "3L/4L+", self.layer_3_var, suffix="cm⁻¹")
        ttk.Label(
            layer,
            text="95% Δ 신뢰구간이 경계를 넘으면\n‘경계/불확실’로 표시합니다.",
            foreground="#7a3e00",
            justify="left",
        ).pack(anchor="w", pady=(5, 0))

        self.analyze_button = ttk.Button(
            controls,
            text="전체 맵 분석",
            style="Accent.TButton",
            command=self._start_analysis,
            state="disabled",
        )
        self.analyze_button.pack(fill="x", ipady=5, pady=(2, 6))
        self.export_button = ttk.Button(controls, text="결과 CSV 저장…", command=self._export_result, state="disabled")
        self.export_button.pack(fill="x", pady=3)
        self.export_map_button = ttk.Button(controls, text="현재 맵 PNG 저장…", command=self._export_map, state="disabled")
        self.export_map_button.pack(fill="x", pady=3)
        self.export_spectrum_button = ttk.Button(
            controls,
            text="선택 스펙트럼 CSV 저장…",
            command=self._export_selected_spectrum,
            state="disabled",
        )
        self.export_spectrum_button.pack(fill="x", pady=3)

    @staticmethod
    def _entry_row(parent: ttk.Widget, label: str, variable: tk.Variable, suffix: str = "") -> None:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label).pack(side="left")
        if suffix:
            ttk.Label(row, text=suffix).pack(side="right")
        ttk.Entry(row, textvariable=variable, width=9).pack(side="right", padx=(4, 4 if suffix else 0))

    @staticmethod
    def _range_row(parent: ttk.Widget, label: str, low_var: tk.Variable, high_var: tk.Variable) -> None:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label).pack(side="left")
        ttk.Label(row, text="cm⁻¹").pack(side="right")
        ttk.Entry(row, textvariable=high_var, width=7).pack(side="right", padx=(2, 4))
        ttk.Label(row, text="–").pack(side="right")
        ttk.Entry(row, textvariable=low_var, width=7).pack(side="right", padx=2)

    @staticmethod
    def _combo_row(parent: ttk.Widget, label: str, variable: tk.Variable, values: list[int], suffix: str = "") -> None:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label).pack(side="left")
        if suffix:
            ttk.Label(row, text=suffix).pack(side="right")
        ttk.Combobox(row, textvariable=variable, values=values, state="readonly", width=5).pack(side="right", padx=4)

    def _browse_file(self) -> None:
        path = filedialog.askopenfilename(
            title="MoS₂ mapping CSV 선택",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if path:
            self.file_var.set(path)

    def _config(self) -> AnalysisConfig:
        config = AnalysisConfig(
            fit_min=float(self.fit_min_var.get()),
            fit_max=float(self.fit_max_var.get()),
            e_bounds=(float(self.e_min_var.get()), float(self.e_max_var.get())),
            a_bounds=(float(self.a_min_var.get()), float(self.a_max_var.get())),
            spatial_bin=int(self.spatial_bin_var.get()),
            top_percent=float(self.top_percent_var.get()),
            despike=bool(self.despike_var.get()),
            axis_offset=float(self.axis_offset_var.get()),
            min_snr=float(self.min_snr_var.get()),
            min_r2=float(self.min_r2_var.get()),
            max_delta_se=float(self.max_se_var.get()),
            uncertainty_floor=float(self.se_floor_var.get()),
            layer_thresholds=(
                float(self.layer_1_var.get()),
                float(self.layer_2_var.get()),
                float(self.layer_3_var.get()),
            ),
        )
        config.validate()
        return config

    def _set_busy(self, busy: bool) -> None:
        state = "disabled" if busy else "normal"
        self.load_button.configure(state=state)
        self.analyze_button.configure(state="disabled" if busy or self.loaded is None else "normal")
        self.cancel_button.configure(state="normal" if busy else "disabled")
        if busy:
            self.export_button.configure(state="disabled")
            self.export_map_button.configure(state="disabled")
            self.export_spectrum_button.configure(state="disabled")
        else:
            self.export_button.configure(state="normal" if self.result is not None else "disabled")
            self.export_map_button.configure(state="normal" if self.current_grid is not None else "disabled")
            self.export_spectrum_button.configure(
                state="normal" if self.result is not None and self.selected_row is not None else "disabled"
            )

    def _start_worker(self, target, *args) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        self.cancel_event = threading.Event()
        self._set_busy(True)

        def run() -> None:
            try:
                target(*args)
            except AnalysisCancelled as exc:
                self.events.put(("cancelled", str(exc)))
            except Exception as exc:  # GUI must surface worker exceptions.
                self.events.put(("error", str(exc), traceback.format_exc()))

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def _progress_callback(self, fraction: float, message: str) -> None:
        self.events.put(("progress", fraction, message))

    def _start_load(self) -> None:
        path = self.file_var.get().strip()
        if not path or not os.path.isfile(path):
            messagebox.showerror(APP_TITLE, "올바른 CSV 파일을 선택하세요.")
            return
        try:
            config = self._config()
        except Exception as exc:
            messagebox.showerror(APP_TITLE, str(exc))
            return
        self.progress_var.set(0.0)
        self.status_var.set("파일 불러오기 시작…")
        self.result = None
        self.selected_row = None
        self._start_worker(self._worker_load, path, config)

    def _worker_load(self, path: str, config: AnalysisConfig) -> None:
        loaded = load_mapping_csv(path, config, self._progress_callback, self.cancel_event)
        prepared = prepare_map(loaded, config, self._progress_callback, self.cancel_event)
        self.events.put(("loaded", loaded, prepared))

    def _start_analysis(self) -> None:
        if self.loaded is None:
            return
        try:
            config = self._config()
        except Exception as exc:
            messagebox.showerror(APP_TITLE, str(exc))
            return
        if self.prepared is not None and not np.isclose(
            config.axis_offset, self.prepared.config.axis_offset
        ):
            messagebox.showinfo(
                APP_TITLE,
                "파수축 offset이 변경되었습니다. 변경값으로 ‘파일 불러오기’를 다시 실행하세요.",
            )
            return
        self.progress_var.set(45.0)
        self.status_var.set("분석 설정 적용 중…")
        self.result = None
        self.selected_row = None
        self._start_worker(self._worker_analyze, self.loaded, config)

    def _worker_analyze(self, loaded: LoadedMap, config: AnalysisConfig) -> None:
        prepared = prepare_map(loaded, config, self._progress_callback, self.cancel_event)
        result = fit_map(prepared, self._progress_callback, self.cancel_event)
        self.events.put(("analyzed", prepared, result))

    def _cancel(self) -> None:
        if self.cancel_event is not None:
            self.cancel_event.set()
            self.status_var.set("현재 batch가 끝나면 취소합니다…")

    def _poll_events(self) -> None:
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "progress":
                    self.progress_var.set(event[1] * 100.0)
                    self.status_var.set(event[2])
                elif kind == "loaded":
                    self.loaded, self.prepared = event[1], event[2]
                    self.result = None
                    self.progress_var.set(58.0)
                    self.status_var.set("파일 로드 및 대표 피크 피팅 완료. ‘전체 맵 분석’을 누르세요.")
                    self._set_busy(False)
                    self.map_mode_var.set("MoS₂ signal score")
                    self._show_representative()
                    self._render_map()
                    self._set_info(self._prepared_summary())
                elif kind == "analyzed":
                    self.prepared, self.result = event[1], event[2]
                    self.progress_var.set(100.0)
                    self.status_var.set("MoS₂ 맵 분석 완료")
                    self._set_busy(False)
                    self.map_mode_var.set("층수 후보")
                    self._render_map()
                    self._show_representative()
                    self._set_info(summary_text(self.result))
                elif kind == "cancelled":
                    self.status_var.set(event[1])
                    self._set_busy(False)
                elif kind == "error":
                    self.status_var.set("오류 발생")
                    self._set_busy(False)
                    messagebox.showerror(APP_TITLE, f"{event[1]}\n\n자세한 내용:\n{event[2]}")
        except queue.Empty:
            pass
        self.after(100, self._poll_events)

    def _prepared_summary(self) -> str:
        assert self.prepared is not None
        loaded = self.prepared.loaded
        fit = self.prepared.global_fit
        sampling = float(np.median(np.diff(self.prepared.fit_x)))
        return (
            f"파일: {Path(loaded.path).name}\n"
            f"맵: {loaded.shape[1]} × {loaded.shape[0]} ({loaded.point_count:,} spectra)\n"
            f"파수 sampling: {sampling:.3f} cm⁻¹\n"
            f"대표 E 피크: {fit.center_e:.3f} cm⁻¹\n"
            f"대표 A 피크: {fit.center_a:.3f} cm⁻¹\n"
            f"대표 Δ: {fit.delta:.3f} cm⁻¹\n"
            f"FWHM(E/A): {fit.fwhm_e:.2f} / {fit.fwhm_a:.2f} cm⁻¹\n"
            f"pseudo-Voigt η: {fit.eta:.2f}\n\n"
            "대표 피팅이 합리적인지 오른쪽 그래프에서 확인한 후\n"
            "‘전체 맵 분석’을 실행하세요."
        )

    def _set_info(self, text: str) -> None:
        self.info_text.configure(state="normal")
        self.info_text.delete("1.0", "end")
        self.info_text.insert("1.0", text)
        self.info_text.configure(state="disabled")

    def _show_representative(self) -> None:
        if self.prepared is None:
            return
        self.spectrum_canvas.set_data(
            "고신호 대표 스펙트럼과 전역 2-peak fit",
            [
                (self.prepared.fit_x, self.prepared.representative, "#3169b3", "대표 spectrum"),
                (self.prepared.fit_x, self.prepared.global_fit.model, "#d9413b", "pseudo-Voigt fit"),
            ],
        )

    def _display_range(self) -> Optional[tuple[float, float]]:
        if self.auto_range_var.get():
            return None
        try:
            low = float(self.range_min_var.get())
            high = float(self.range_max_var.get())
        except ValueError:
            return None
        return (low, high) if high > low else None

    def _render_map(self) -> None:
        if self.loaded is None:
            return
        metric = MAP_MODES.get(self.map_mode_var.get(), "signal")
        if self.result is None:
            if self.prepared is None:
                return
            if metric != "signal":
                self.map_mode_var.set("MoS₂ signal score")
                metric = "signal"
            grid = self.loaded.grid(self.prepared.signal_score)
        else:
            mask_invalid = metric not in ("layer", "signal", "valid")
            grid = self.result.grid(metric, mask_invalid=mask_invalid)

        # PIL row zero is the top; map Y should increase upwards.
        shown_grid = grid[::-1]
        categorical = metric == "layer"
        image, value_range = colorize_map(
            shown_grid,
            categorical=categorical,
            display_range=None if categorical else self._display_range(),
        )
        self.current_grid = grid
        self.current_range = value_range
        self.map_native_image = image

        canvas_w = max(self.map_canvas.winfo_width(), 200)
        canvas_h = max(self.map_canvas.winfo_height(), 200)
        margin = 18
        scale = min((canvas_w - 2 * margin) / max(image.width, 1), (canvas_h - 2 * margin) / max(image.height, 1))
        display_w = max(int(image.width * scale), 1)
        display_h = max(int(image.height * scale), 1)
        resized = image.resize((display_w, display_h), Image.Resampling.NEAREST)
        self.map_photo = ImageTk.PhotoImage(resized)
        x0 = (canvas_w - display_w) // 2
        y0 = (canvas_h - display_h) // 2
        self.map_bbox = (x0, y0, display_w, display_h)
        self.map_canvas.delete("all")
        self.map_canvas.create_image(x0, y0, image=self.map_photo, anchor="nw")
        self.map_canvas.create_rectangle(x0, y0, x0 + display_w, y0 + display_h, outline="#dddddd")
        if self.selected_row is not None:
            ix = int(self.loaded.row_grid_x[self.selected_row])
            iy = int(self.loaded.row_grid_y[self.selected_row])
            px = x0 + (ix + 0.5) / len(self.loaded.x_values) * display_w
            py = y0 + (len(self.loaded.y_values) - iy - 0.5) / len(self.loaded.y_values) * display_h
            self.map_canvas.create_oval(px - 5, py - 5, px + 5, py + 5, outline="white", width=2)
            self.map_canvas.create_oval(px - 7, py - 7, px + 7, py + 7, outline="black", width=1)

        if categorical:
            self.map_range_label.configure(
                text="  ".join(f"{LAYER_NAMES[i]}" for i in range(1, 6))
            )
        else:
            self.range_min_var.set(f"{value_range[0]:.4g}")
            self.range_max_var.set(f"{value_range[1]:.4g}")
            self.map_range_label.configure(text=f"표시 범위: {value_range[0]:.4g} – {value_range[1]:.4g}")
        self._set_busy(False) if self.worker is None or not self.worker.is_alive() else None

    def _on_map_click(self, event: tk.Event) -> None:
        if self.loaded is None or self.map_bbox is None:
            return
        x0, y0, width, height = self.map_bbox
        if not (x0 <= event.x < x0 + width and y0 <= event.y < y0 + height):
            return
        ix = min(int((event.x - x0) / width * len(self.loaded.x_values)), len(self.loaded.x_values) - 1)
        top_iy = min(int((event.y - y0) / height * len(self.loaded.y_values)), len(self.loaded.y_values) - 1)
        iy = len(self.loaded.y_values) - 1 - top_iy
        matches = np.flatnonzero((self.loaded.row_grid_x == ix) & (self.loaded.row_grid_y == iy))
        if not len(matches):
            return
        self.selected_row = int(matches[0])
        self._render_map()
        self._show_selected()
        self.export_spectrum_button.configure(state="normal" if self.result is not None else "disabled")

    def _show_selected(self) -> None:
        if self.selected_row is None or self.prepared is None:
            return
        row = self.selected_row
        x_coord = self.prepared.loaded.x[row]
        y_coord = self.prepared.loaded.y[row]
        series = [
            (self.prepared.fit_x, self.prepared.fit_spectra[row], "#3169b3", "baseline-corrected"),
        ]
        info = [f"선택 좌표: X={x_coord:g}, Y={y_coord:g}"]
        if self.result is not None:
            series.append((self.prepared.fit_x, self.result.fit_models[row], "#d9413b", "two-peak fit"))
            info.extend(
                [
                    f"E peak = {self.result.center_e[row]:.3f} cm⁻¹",
                    f"A peak = {self.result.center_a[row]:.3f} cm⁻¹",
                    f"Δ = {self.result.delta[row]:.3f} ± {self.result.delta_se[row]:.3f} cm⁻¹ (SE)",
                    f"95% CI = [{self.result.delta[row]-1.96*self.result.delta_se[row]:.3f}, "
                    f"{self.result.delta[row]+1.96*self.result.delta_se[row]:.3f}] cm⁻¹",
                    f"SNR(min peak) = {self.result.snr[row]:.2f}",
                    f"R² = {self.result.r2[row]:.4f}",
                    f"판정 = {LAYER_NAMES[self.result.layer_code[row]]}",
                    f"유효 피팅 = {bool(self.result.valid[row])}",
                    "",
                    "층수는 reference-free 후보 판정입니다.",
                ]
            )
        self.spectrum_canvas.set_data(f"X={x_coord:g}, Y={y_coord:g}", series)
        self._set_info("\n".join(info))

    def _export_result(self) -> None:
        if self.result is None:
            return
        initial = str(Path(self.result.prepared.loaded.path).with_suffix("")) + "_mos2_fit_map.csv"
        path = filedialog.asksaveasfilename(
            title="MoS₂ 분석 결과 저장",
            initialfile=Path(initial).name,
            initialdir=str(Path(initial).parent),
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if path:
            export_result_csv(self.result, path)
            self.status_var.set(f"결과 저장: {path}")

    def _export_map(self) -> None:
        if self.map_native_image is None:
            return
        source = Path(self.loaded.path if self.loaded else "mos2_map.csv")
        metric = MAP_MODES.get(self.map_mode_var.get(), "map")
        path = filedialog.asksaveasfilename(
            title="현재 맵 PNG 저장",
            initialfile=f"{source.stem}_{metric}.png",
            initialdir=str(source.parent),
            defaultextension=".png",
            filetypes=[("PNG image", "*.png")],
        )
        if path:
            scale = max(1, min(8, int(1000 / max(self.map_native_image.size))))
            image = self.map_native_image.resize(
                (self.map_native_image.width * scale, self.map_native_image.height * scale),
                Image.Resampling.NEAREST,
            )
            image.save(path)
            self.status_var.set(f"맵 이미지 저장: {path}")

    def _export_selected_spectrum(self) -> None:
        if self.result is None or self.selected_row is None:
            return
        row = self.selected_row
        loaded = self.result.prepared.loaded
        initial = f"spectrum_X{loaded.x[row]:g}_Y{loaded.y[row]:g}_mos2_fit.csv"
        path = filedialog.asksaveasfilename(
            title="선택 스펙트럼 저장",
            initialfile=initial,
            initialdir=str(Path(loaded.path).parent),
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if path:
            selected_spectrum_dataframe(self.result, row).to_csv(path, index=False, encoding="utf-8-sig")
            self.status_var.set(f"선택 스펙트럼 저장: {path}")


def main() -> int:
    app = MoS2MapAnalyzerApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
