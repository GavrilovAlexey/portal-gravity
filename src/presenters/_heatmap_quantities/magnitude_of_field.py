import cupy as cp

from .heatmap_quantity import HeatmapQuantity


class MagnitudeOfField(HeatmapQuantity):
    def calculate(self, grid: cp.ndarray, out: cp.ndarray):
        values = cp.zeros_like(grid, cp.complex64)
        self._engine.calculator.field_strengths(grid, values)

        out += cp.abs(values)
