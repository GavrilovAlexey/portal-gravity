import cupy as cp

from .heatmap_quantity import HeatmapQuantity


class Potential(HeatmapQuantity):
    def calculate(self, grid: cp.ndarray, out: cp.ndarray):
        values = cp.zeros_like(grid, cp.complex64)
        self._engine.calculator.complex_potentials(grid, values)

        out += values.real
