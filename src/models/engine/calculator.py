from typing import TYPE_CHECKING
import numpy as np
import numpy.typing as npt
import cupy as cp

if TYPE_CHECKING:
    from .engine import Engine


class Calculator:
    __slots__ = ("engine",)

    def __init__(self, engine: Engine):
        self.engine = engine

    def complex_potentials(self, points: cp.ndarray, out: cp.ndarray):
        out += -cp.conj(self.engine.external_field) * points
        for physical_object in self.engine.physical_objects:
            physical_object.complex_potentials(points, out)

    def field_strengths(self, points: cp.ndarray, out: cp.ndarray):
        out += self.engine.external_field
        for physical_object in self.engine.physical_objects:
            physical_object.field_strengths(points, out)

    def potential_differences(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            out: npt.NDArray[np.float32]
    ):
        out += (np.conj(self.engine.external_field) * (second_points - first_points)).real
        for classical_physical_object in self.engine.classical_physical_objects:
            classical_physical_object.potential_differences(first_points, second_points, out)

    def flux_differences(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            first_normals: npt.NDArray[np.complex64],
            second_normals: npt.NDArray[np.complex64],
            out: npt.NDArray[np.float32]
    ):
        out += (self.engine.external_field * np.conj(first_normals - second_normals)).real
        for classical_physical_object in self.engine.classical_physical_objects:
            classical_physical_object.flux_differences(first_points, second_points, first_normals, second_normals, out)
