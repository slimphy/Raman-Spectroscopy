import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mos2_analysis import (
    AnalysisConfig,
    LoadedMap,
    classify_layers,
    fit_map,
    load_mapping_csv,
    prepare_map,
    pseudo_voigt,
)


class MoS2AnalysisTests(unittest.TestCase):
    def _synthetic_map(self) -> tuple[LoadedMap, np.ndarray]:
        rng = np.random.default_rng(41)
        shifts = np.arange(335.0, 465.1, 0.9)
        nx, ny = 8, 6
        grid_x, grid_y = np.meshgrid(np.arange(nx), np.arange(ny))
        point_count = nx * ny
        spectra = np.empty((point_count, len(shifts)), dtype=np.float32)
        true_delta = np.empty(point_count, dtype=float)
        background = 1500.0 + 0.25 * (shifts - 400.0)

        for row in range(point_count):
            delta = 19.6 if row < point_count // 2 else 22.0
            center_e = 388.7 + rng.normal(0.0, 0.12)
            center_a = center_e + delta
            spectra[row] = (
                background
                + 650.0 * pseudo_voigt(shifts, center_e, 9.0, 0.55)
                + 1050.0 * pseudo_voigt(shifts, center_a, 10.5, 0.55)
                + rng.normal(0.0, 10.0, len(shifts))
            )
            true_delta[row] = delta

        loaded = LoadedMap(
            path="synthetic.csv",
            coordinate_names=("X", "Y", "Z"),
            x=grid_x.ravel().astype(float),
            y=grid_y.ravel().astype(float),
            z=np.zeros(point_count),
            shifts=shifts,
            spectra=spectra,
            x_values=np.arange(nx),
            y_values=np.arange(ny),
            row_grid_y=grid_y.ravel(),
            row_grid_x=grid_x.ravel(),
        )
        return loaded, true_delta

    def test_two_peak_fit_recovers_one_and_two_layer_like_separations(self) -> None:
        loaded, true_delta = self._synthetic_map()
        config = AnalysisConfig(
            spatial_bin=1,
            top_percent=50.0,
            min_snr=3.0,
            min_r2=0.5,
            max_delta_se=1.2,
            uncertainty_floor=0.15,
            fit_iterations=15,
        )
        result = fit_map(prepare_map(loaded, config))
        split = len(true_delta) // 2

        self.assertAlmostEqual(float(np.median(result.delta[:split])), 19.6, delta=0.35)
        self.assertAlmostEqual(float(np.median(result.delta[split:])), 22.0, delta=0.35)
        self.assertGreater(float(np.median(result.r2)), 0.98)
        self.assertTrue(np.all(result.layer_code[:split] == 1))
        self.assertTrue(np.all(result.layer_code[split:] == 2))

    def test_confidence_interval_crossing_boundary_is_ambiguous(self) -> None:
        config = AnalysisConfig(uncertainty_floor=0.0)
        delta = np.array([19.5, 21.45, 22.0, 24.0, 25.0])
        delta_se = np.array([0.1, 0.1, 0.1, 0.1, 0.1])
        ones = np.full(5, 10.0)
        layer, valid = classify_layers(delta, delta_se, ones, np.full(5, 0.99), ones, ones, config)
        self.assertTrue(np.all(valid))
        self.assertEqual(layer.tolist(), [1, 5, 2, 3, 4])

    def test_streaming_csv_loader_reads_only_selected_window_and_sorts_axis(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tiny_map.csv"
            descending = list(range(470, 329, -5))
            header = ["X(um)", "Y(um)", "Z_applied(um)", *map(str, descending)]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(header)
                writer.writerow([0, 0, 0, *descending])
                writer.writerow([1, 0, 0, *[value + 1000 for value in descending]])

            config = AnalysisConfig(load_min=340.0, load_max=460.0)
            loaded = load_mapping_csv(path, config, chunksize=1)
            self.assertEqual(loaded.point_count, 2)
            self.assertEqual(loaded.shifts.tolist(), list(map(float, range(340, 461, 5))))
            self.assertEqual(loaded.spectra[0].tolist(), list(map(float, range(340, 461, 5))))


if __name__ == "__main__":
    unittest.main()
