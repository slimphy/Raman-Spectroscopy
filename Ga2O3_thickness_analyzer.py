import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter


class SplineThicknessCalculatorApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Ga2O3 에피 두께 계산기 (큐빅 스플라인 보간 기술)")
        self.root.geometry("1200x850")

        self.df = None
        self.wavelengths = []
        self.spec_cols = []

        self.setup_ui()

    def setup_ui(self):
        control_frame = ttk.LabelFrame(self.root, text="스플라인 분석 및 두께 설정", padding=10)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        # 파일 로드
        btn_load = ttk.Button(
            control_frame, text="CSV 파일 불러오기", command=self.load_file
        )
        btn_load.pack(side=tk.LEFT, padx=5)

        self.lbl_status = ttk.Label(
            control_frame, text="파일을 선택해 주세요.", foreground="blue"
        )
        self.lbl_status.pack(side=tk.LEFT, padx=10)

        # 1차 스펙트럼 노이즈 제거 (SGF Window)
        ttk.Label(control_frame, text="스펙트럼 SGF Window:").pack(side=tk.LEFT, padx=5)
        self.ent_spec_win = ttk.Entry(control_frame, width=4)
        self.ent_spec_win.insert(0, "25")
        self.ent_spec_win.pack(side=tk.LEFT, padx=2)

        # ★ 281 피크 노이즈 차단을 위한 Z-Profile 사전 스무딩 설정 (홀수)
        ttk.Label(control_frame, text="Z-Profile 평활화 Window (홀수):").pack(
            side=tk.LEFT, padx=15
        )
        self.ent_z_win = ttk.Entry(control_frame, width=4)
        self.ent_z_win.insert(0, "7")  # 노이즈 상태에 따라 5, 7, 9 등으로 조절
        self.ent_z_win.pack(side=tk.LEFT, padx=2)

        # 분석 및 계산 버튼
        btn_calc = ttk.Button(
            control_frame, text="스플라인 두께 계산 실행", command=self.calculate_thickness
        )
        btn_calc.pack(side=tk.RIGHT, padx=5)

        # 결과 표시 패널
        self.lbl_result = ttk.Label(
            control_frame,
            text="계산 결과: - um",
            font=("Helvetica", 11, "bold"),
            foreground="purple",
        )
        self.lbl_result.pack(side=tk.RIGHT, padx=20)

        # 메인 프레임
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True, padx=10, pady=5)

        # 레이아웃 생성
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(11, 5))
        self.ax2_twin = self.ax2.twinx()

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.main_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.toolbar = NavigationToolbar2Tk(self.canvas, self.main_frame)
        self.toolbar.update()

    def load_file(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
        )
        if not file_path:
            return

        try:
            self.df = pd.read_csv(file_path)

            if "Z(um)" not in self.df.columns:
                messagebox.showerror(
                    "오류", "데이터에 'Z(um)' 열이 없습니다."
                )
                return

            # Z축 정렬 및 인덱스 초기화
            self.df.sort_values(by="Z(um)", inplace=True)
            self.df.reset_index(drop=True, inplace=True)

            meta_cols = ["X(um)", "Y(um)", "Z(um)"]
            all_spec_cols = [c for c in self.df.columns if c not in meta_cols]

            raw_wavelengths = []
            valid_cols = []
            for c in all_spec_cols:
                try:
                    raw_wavelengths.append(float(c))
                    valid_cols.append(c)
                except ValueError:
                    continue

            sorted_pairs = sorted(zip(raw_wavelengths, valid_cols))
            self.wavelengths = np.array([p[0] for p in sorted_pairs])
            self.spec_cols = [p[1] for p in sorted_pairs]

            self.lbl_status.config(
                text=f"로드 성공: {os.path.basename(file_path)} ({len(self.df)} 포인트)",
                foreground="green",
            )

            self.ax1.clear()
            self.ax2.clear()
            self.ax2_twin.clear()
            self.canvas.draw()

        except Exception as e:
            messagebox.showerror("오류", f"파일 로드 실패:\n{str(e)}")

    def find_closest_col(self, target_val):
        idx = (np.abs(self.wavelengths - target_val)).argmin()
        return idx, self.spec_cols[idx]

    def calculate_thickness(self):
        if self.df is None:
            messagebox.showwarning("경고", "파일을 먼저 불러와 주세요.")
            return

        try:
            spec_win = int(self.ent_spec_win.get())
            z_win = int(self.ent_z_win.get())

            if z_win % 2 == 0:
                raise ValueError(
                    "Z-Profile 평활화 Window는 반드시 홀수여야 합니다."
                )

            z_profiles = self.df["Z(um)"].values
            matrix_data = self.df[self.spec_cols].values.astype(float)

            # 1. 개별 스펙트럼 2차 미분 구하기 (SGF)
            dx = np.mean(np.diff(self.wavelengths))
            deriv2_matrix = np.zeros_like(matrix_data)
            for i in range(matrix_data.shape[0]):
                deriv2_matrix[i, :] = savgol_filter(
                    matrix_data[i, :],
                    window_length=spec_win,
                    polyorder=3,
                    deriv=2,
                    delta=dx,
                )

            idx_204, _ = self.find_closest_col(204)
            idx_281, _ = self.find_closest_col(281)

            y_204_raw = -deriv2_matrix[:, idx_204]
            y_281_raw = -deriv2_matrix[:, idx_281]

            # 2. Z-Profile 자체의 노이즈를 잡기 위한 1차 평활화 (SGF 사용으로 시프트 왜곡 최소화)
            # 데이터 포인트 개수가 윈도우 크기보다 커야 하므로 예외 처리
            if len(z_profiles) > z_win:
                y_204_filtered = savgol_filter(
                    y_204_raw, window_length=z_win, polyorder=2
                )
                y_281_filtered = savgol_filter(
                    y_281_raw, window_length=z_win, polyorder=2
                )
            else:
                y_204_filtered = y_204_raw.copy()
                y_281_filtered = y_281_raw.copy()

            # 3. ★ 핵심: 큐빅 스플라인 보간 (Cubic Spline Interpolation) 적용
            cs_204 = CubicSpline(z_profiles, y_204_filtered)
            cs_281 = CubicSpline(z_profiles, y_281_filtered)

            # 0.2 um 간격을 깨고 0.001 um 단위의 초미세 가상 그리드 생성
            z_dense = np.linspace(min(z_profiles), max(z_profiles), 2000)
            y_204_dense = cs_204(z_dense)
            y_281_dense = cs_281(z_dense)

            # 4. 미세 그리드 상에서 1차 미분(Gradient)을 수행하여 정밀 변곡점 추출
            grad_204_dense = np.abs(np.gradient(y_204_dense, z_dense))
            grad_281_dense = np.abs(np.gradient(y_281_dense, z_dense))

            idx_max_204 = np.argmax(grad_204_dense)
            idx_max_281 = np.argmax(grad_281_dense)

            # 0.2 단위로 끊기지 않는 소수점 아래 미세 Z 위치 획득
            z_sub_204 = z_dense[idx_max_204]
            z_sub_281 = z_dense[idx_max_281]

            # 두 변곡점 사이의 간격(두께) 계산
            thickness = np.abs(z_sub_204 - z_sub_281)

            # 상단 라벨 결과 업데이트
            self.lbl_result.config(
                text=f"두께 계산 결과: {thickness:.3f} um  (|{z_sub_204:.3f} - {z_sub_281:.3f}|)"
            )

            # ---------------- 왼쪽 창 (2차 미분 스펙트럼 시각화) ----------------
            self.ax1.clear()
            step = max(1, len(self.df) // 6)
            for idx in range(0, len(self.df), step):
                self.ax1.plot(
                    self.wavelengths,
                    -deriv2_matrix[idx, :],
                    alpha=0.6,
                    label=f"Z={self.df.loc[idx, 'Z(um)']:.1f}",
                )
            self.ax1.set_title("2nd Derivative Spectrum")
            self.ax1.set_xlabel("Raman Shift / Wavelength")
            self.ax1.set_ylabel("Intensity")
            self.ax1.grid(True, alpha=0.3)

            # ---------------- 오른쪽 창 (큐빅 스플라인 곡선 및 미세 변곡점) ----------------
            self.ax2.clear()
            self.ax2_twin.clear()

            # 204 cm-1 스플라인 연속 곡선 (검은색 실선) 및 원본 측정 포인트 (연한 점)
            self.ax2.plot(
                z_dense,
                y_204_dense,
                "-",
                color="black",
                linewidth=2,
                label="204 cm-1 Spline",
            )
            self.ax2.plot(
                z_profiles,
                y_204_raw,
                "o",
                color="black",
                alpha=0.2,
                markersize=4,
            )
            self.ax2.set_xlabel("Z Depth (um)")
            self.ax2.set_ylabel("204 cm-1 Intensity", color="black")
            self.ax2.tick_params(axis="y", labelcolor="black")

            # 281 cm-1 스플라인 연속 곡선 (빨간색 실선) 및 원본 측정 포인트 (연한 네모)
            self.ax2_twin.plot(
                z_dense,
                y_281_dense,
                "-",
                color="red",
                linewidth=2,
                label="281 cm-1 Spline",
            )
            self.ax2_twin.plot(
                z_profiles, y_281_raw, "s", color="red", alpha=0.2, markersize=4
            )
            self.ax2_twin.set_ylabel("281 cm-1 Intensity", color="red")
            self.ax2_twin.tick_params(axis="y", labelcolor="red")

            # ★ 추정된 정밀 소수점 변곡점 위치에 수세 점선 표시
            self.ax2.axvline(
                x=z_sub_204,
                color="black",
                linestyle="--",
                linewidth=1.5,
                label=f"Inflection ({z_sub_204:.3f}um)",
            )
            self.ax2_twin.axvline(
                x=z_sub_281,
                color="red",
                linestyle="--",
                linewidth=1.5,
                label=f"Inflection ({z_sub_281:.3f}um)",
            )

            # 범례 병합
            lines1, labels1 = self.ax2.get_legend_handles_labels()
            lines2, labels2 = self.ax2_twin.get_legend_handles_labels()
            self.ax2.legend(
                lines1 + lines2, labels1 + labels2, loc="upper right"
            )

            self.ax2.set_title("Z-Profile Cubic Spline Analysis")
            self.ax2.grid(True, alpha=0.3)

            self.fig.tight_layout()
            self.canvas.draw()

            messagebox.showinfo(
                "분석 완료",
                "큐빅 스플라인 보간법을 통해 0.2 um 경계를 깬 미세 변곡점 탐색이 완료되었습니다.",
            )

        except ValueError as ve:
            messagebox.showerror("파라미터 에러", str(ve))
        except Exception as e:
            messagebox.showerror("오류", f"분석 중 오류 발생:\n{str(e)}")


if __name__ == "__main__":
    root = tk.Tk()
    app = SplineThicknessCalculatorApp(root)
    root.mainloop()