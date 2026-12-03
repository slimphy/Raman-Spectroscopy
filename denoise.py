import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import savgol_filter


class CompleteDataFilterApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Ga2O3 에피 데이터 필터링 툴 (전체 필터링 / Z=0 모니터링)")
        self.root.geometry("1100x800")

        # 데이터 저장 변수
        self.df_raw = None
        self.df_filtered = None

        self.wavelengths = None  # X축 (파장/에너지 변수들)
        self.spec_cols = []  # 실제 스펙트럼 데이터가 들어있는 열 이름들

        self.closest_z_idx = None  # Z가 0에 가장 가까운 행의 인덱스
        self.actual_z_val = 0.0

        self.setup_ui()

    def setup_ui(self):
        # 상단 제어 패널
        control_frame = ttk.LabelFrame(self.root, text="제어 및 필터 설정", padding=10)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        # 파일 불러오기
        btn_load = ttk.Button(
            control_frame, text="CSV 파일 불러오기", command=self.load_file
        )
        btn_load.pack(side=tk.LEFT, padx=5)

        self.lbl_status = ttk.Label(
            control_frame, text="파일을 선택해 주세요.", foreground="blue"
        )
        self.lbl_status.pack(side=tk.LEFT, padx=10)

        # 필터 선택
        ttk.Label(control_frame, text="필터 종류:").pack(side=tk.LEFT, padx=5)
        self.filter_var = tk.StringVar(value="Median")
        combo_filter = ttk.Combobox(
            control_frame,
            textvariable=self.filter_var,
            values=["Median", "Gaussian", "Savitzky-Golay (SGF)"],
            state="readonly",
            width=20,
        )
        combo_filter.pack(side=tk.LEFT, padx=5)
        combo_filter.bind("<<ComboboxSelected>>", self.on_filter_change)

        # 필터 파라미터 설정 프레임
        self.param_frame = ttk.Frame(control_frame)
        self.param_frame.pack(side=tk.LEFT, padx=15)

        self.lbl_param1 = ttk.Label(self.param_frame, text="Kernel Size (홀수):")
        self.lbl_param1.pack(side=tk.LEFT, padx=2)
        self.ent_param1 = ttk.Entry(self.param_frame, width=5)
        self.ent_param1.insert(0, "5")
        self.ent_param1.pack(side=tk.LEFT, padx=2)

        self.lbl_param2 = ttk.Label(self.param_frame, text="")
        self.lbl_param2.pack(side=tk.LEFT, padx=2)
        self.ent_param2 = ttk.Entry(self.param_frame, width=5)
        self.ent_param2.pack(side=tk.LEFT, padx=2)
        self.lbl_param2.pack_forget()
        self.ent_param2.pack_forget()

        # 적용 및 저장 버튼
        btn_apply = ttk.Button(
            control_frame, text="전체 데이터에 필터 적용", command=self.apply_filter
        )
        btn_apply.pack(side=tk.LEFT, padx=10)

        btn_save = ttk.Button(
            control_frame,
            text="필터링된 원본 폼 데이터 저장",
            command=self.save_file,
        )
        btn_save.pack(side=tk.RIGHT, padx=5)

        # 메인 화면 (그래프 영역)
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Matplotlib 단일 레이아웃 구성
        self.fig, self.ax = plt.subplots(figsize=(8, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.main_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.toolbar = NavigationToolbar2Tk(self.canvas, self.main_frame)
        self.toolbar.update()

    def on_filter_change(self, event=None):
        selected = self.filter_var.get()
        if selected == "Median":
            self.lbl_param1.config(text="Kernel Size (홀수):")
            self.ent_param1.delete(0, tk.END)
            self.ent_param1.insert(0, "5")
            self.lbl_param2.pack_forget()
            self.ent_param2.pack_forget()
        elif selected == "Gaussian":
            self.lbl_param1.config(text="Sigma:")
            self.ent_param1.delete(0, tk.END)
            self.ent_param1.insert(0, "2.0")
            self.lbl_param2.pack_forget()
            self.ent_param2.pack_forget()
        elif selected == "Savitzky-Golay (SGF)":
            self.lbl_param1.config(text="Window Length (홀수):")
            self.ent_param1.delete(0, tk.END)
            self.ent_param1.insert(0, "15")
            self.lbl_param2.pack(side=tk.LEFT, padx=2)
            self.lbl_param2.config(text="Polyorder:")
            self.ent_param2.pack(side=tk.LEFT, padx=2)
            self.ent_param2.delete(0, tk.END)
            self.ent_param2.insert(0, "2")

    def load_file(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
        )
        if not file_path:
            return

        try:
            self.df_raw = pd.read_csv(file_path)

            if "Z(um)" not in self.df_raw.columns:
                messagebox.showerror(
                    "데이터 오류", "파일에 'Z(um)' 열이 존재하지 않습니다."
                )
                return

            # 1. 시각화용: Z가 0에 가장 가까운 행(Row) 정보 매핑
            self.df_raw["abs_z"] = np.abs(self.df_raw["Z(um)"])
            self.closest_z_idx = self.df_raw["abs_z"].idxmin()
            self.actual_z_val = self.df_raw.loc[self.closest_z_idx, "Z(um)"]
            self.df_raw.drop(columns=["abs_z"], inplace=True)  # 원본 폼 유지

            # 2. 메타데이터 열 제외하고 순수 스펙트럼(파장) 열만 선별 및 정렬
            meta_cols = ["X(um)", "Y(um)", "Z(um)"]
            all_spec_cols = [c for c in self.df_raw.columns if c not in meta_cols]

            raw_wavelengths = []
            valid_cols = []
            for c in all_spec_cols:
                try:
                    raw_wavelengths.append(float(c))
                    valid_cols.append(c)
                except ValueError:
                    continue

            if not valid_cols:
                messagebox.showerror(
                    "데이터 오류", "스펙트럼 데이터를 찾을 수 없습니다."
                )
                return

            # X축 정렬 꼬임 방지
            sorted_pairs = sorted(zip(raw_wavelengths, valid_cols))
            self.wavelengths = [p[0] for p in sorted_pairs]
            self.spec_cols = [p[1] for p in sorted_pairs]

            # 초기화
            self.df_filtered = None

            self.lbl_status.config(
                text=f"로드 완료: {os.path.basename(file_path)} (총 {len(self.df_raw)}행 / 모니터링 Z = {self.actual_z_val:.4f} um)",
                foreground="green",
            )

            self.plot_spectrum_at_z0()

        except Exception as e:
            messagebox.showerror(
                "오류", f"파일을 읽는 도중 오류가 발생했습니다:\n{str(e)}"
            )

    def plot_spectrum_at_z0(self):
        if self.df_raw is None:
            return

        self.ax.clear()

        # 원본 데이터에서 Z=0 부근의 스펙트럼 선 추출 (회색)
        raw_z0_spectrum = self.df_raw.loc[
            self.closest_z_idx, self.spec_cols
        ].values.astype(float)
        self.ax.plot(
            self.wavelengths,
            raw_z0_spectrum,
            label="Original Raw (Z≈0)",
            color="gray",
            alpha=0.6,
            linewidth=1.5,
        )

        # 필터 적용된 데이터가 존재하면 Z=0 부근 스펙트럼 선 추가 (빨간색)
        if self.df_filtered is not None:
            filtered_z0_spectrum = self.df_filtered.loc[
                self.closest_z_idx, self.spec_cols
            ].values.astype(float)
            self.ax.plot(
                self.wavelengths,
                filtered_z0_spectrum,
                label=f"Filtered ({self.filter_var.get()}) (Z≈0)",
                color="red",
                linewidth=2.0,
            )

        self.ax.set_title(
            f"Ga2O3 Spectrum Monitor (at Z = {self.actual_z_val:.4f} um)"
        )
        self.ax.set_xlabel("Wavelength / Energy")
        self.ax.set_ylabel("Intensity")
        self.ax.legend(loc="upper right")
        self.ax.grid(True, linestyle="--", alpha=0.5)

        self.fig.tight_layout()
        self.canvas.draw()

    def apply_filter(self):
        if self.df_raw is None:
            messagebox.showwarning("경고", "먼저 데이터를 로드해 주세요.")
            return

        filter_type = self.filter_var.get()
        self.df_filtered = self.df_raw.copy()

        # 순수 스펙트럼 행렬 데이터 분리 추출 (행: 각 측정포인트, 열: 파장별 강도)
        matrix_data = self.df_raw[self.spec_cols].values.astype(float)
        filtered_matrix = np.zeros_like(matrix_data)

        try:
            # 1. Median Filter
            if filter_type == "Median":
                size = int(self.ent_param1.get())
                if size % 2 == 0:
                    raise ValueError("Kernel Size는 홀수여야 합니다.")
                # 모든 행(각 좌표 스펙트럼 신호)에 대해 1D 필터 일괄 적용
                for i in range(matrix_data.shape[0]):
                    filtered_matrix[i, :] = median_filter(
                        matrix_data[i, :], size=size
                    )

            # 2. Gaussian Filter
            elif filter_type == "Gaussian":
                sigma = float(self.ent_param1.get())
                for i in range(matrix_data.shape[0]):
                    filtered_matrix[i, :] = gaussian_filter1d(
                        matrix_data[i, :], sigma=sigma
                    )

            # 3. Savitzky-Golay Filter (SGF)
            elif filter_type == "Savitzky-Golay (SGF)":
                window_length = int(self.ent_param1.get())
                polyorder = int(self.ent_param2.get())

                if window_length % 2 == 0:
                    raise ValueError("Window Length는 홀수여야 합니다.")
                if polyorder >= window_length:
                    raise ValueError(
                        "Polyorder는 Window Length보다 작아야 합니다."
                    )

                for i in range(matrix_data.shape[0]):
                    filtered_matrix[i, :] = savgol_filter(
                        matrix_data[i, :],
                        window_length=window_length,
                        polyorder=polyorder,
                    )

            # 필터링된 행렬 값을 데이터프레임의 스펙트럼 영역에 그대로 대입 (X, Y, Z 열 폼 유지)
            self.df_filtered[self.spec_cols] = filtered_matrix

            # Z=0 지점 스펙트럼 업데이트하여 시각화 변경
            self.plot_spectrum_at_z0()
            messagebox.showinfo(
                "필터 완료",
                f"전체 {matrix_data.shape[0]}개 데이터 포인트에 필터 적용 완료!",
            )

        except ValueError as ve:
            messagebox.showerror("파라미터 에러", str(ve))
        except Exception as e:
            messagebox.showerror("필터 적용 에러", f"오류 발생: {str(e)}")

    def save_file(self):
        if self.df_filtered is None:
            messagebox.showwarning(
                "경고", "필터가 적용된 데이터가 없습니다."
            )
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if not file_path:
            return

        try:
            # 원본 데이터 프레임 구조(X, Y, Z 헤더 포함) 그대로 저장
            self.df_filtered.to_csv(file_path, index=False)
            messagebox.showinfo(
                "저장 완료",
                f"원본과 동일한 포맷으로 전체 필터링 데이터 저장 완료:\n{file_path}",
            )
        except Exception as e:
            messagebox.showerror(
                "저장 에러", f"파일을 저장하는 중 오류가 발생했습니다:\n{str(e)}"
            )


if __name__ == "__main__":
    root = tk.Tk()
    app = CompleteDataFilterApp(root)
    root.mainloop()