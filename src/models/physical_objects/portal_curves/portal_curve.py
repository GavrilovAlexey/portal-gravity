from abc import ABC, abstractmethod
import numpy as np
import numpy.typing as npt
import cupy as cp
from models.physical_objects import PhysicalObject


class PortalCurve(PhysicalObject, ABC):
    def __init__(self, number_of_parameters: int, is_inverted: bool):
        self._number_of_parameters = number_of_parameters
        self._parameters = cp.zeros(self._number_of_parameters, dtype=cp.float32)

        self._is_inverted = is_inverted

    def potential_differences(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            out: npt.NDArray[np.float32]
    ):
        values = np.zeros_like(first_points, np.complex64)
        self.complex_potentials(first_points, values)
        out += values

        values.fill(0)
        self.complex_potentials(second_points, values)
        out -= values

    def flux_differences(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            first_normals: npt.NDArray[np.complex64],
            second_normals: npt.NDArray[np.complex64],
            out: npt.NDArray[np.float32]
    ):
        values = np.zeros_like(first_points, np.complex64)
        self.field_strengths(first_points, values)
        out += (values * np.conj(first_normals)).real()

        values.fill(0)
        self.field_strengths(second_points, values)
        out -= (values * np.conj(second_normals)).real()

    @property
    @abstractmethod
    def segments(self) -> npt.NDArray[np.float32]:
        pass

    @abstractmethod
    def points(self, ts: npt.NDArray[np.float32]) -> npt.NDArray[np.complex64]:
        pass

    @abstractmethod
    def normals(self, ts: npt.NDArray[np.float32]) -> npt.NDArray[np.complex64]:
        pass

    @abstractmethod
    def potential_difference_coefficients(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            is_upper: bool,
            out: cp.ndarray
    ):
        pass

    @abstractmethod
    def flux_difference_coefficients(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            first_normals: npt.NDArray[np.complex64],
            second_normals: npt.NDArray[np.complex64],
            is_upper: bool,
            out: cp.ndarray
    ):
        pass

    @property
    def is_inverted(self) -> bool:
        return self._is_inverted

    @property
    def number_of_parameters(self) -> int:
        return self._number_of_parameters

    @property
    def parameters(self) -> cp.ndarray:
        return self._parameters.copy()

    @parameters.setter
    def parameters(self, value: cp.ndarray):
        self._parameters = value.copy()
