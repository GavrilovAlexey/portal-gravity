from abc import ABC, abstractmethod
import numpy as np
import numpy.typing as npt
import cupy as cp

from models.geometric_objects import GeometricObject


class PhysicalObject(GeometricObject, ABC):
    @abstractmethod
    def complex_potentials(self, points: cp.ndarray, out: cp.ndarray):
        pass

    @abstractmethod
    def field_strengths(self, points: cp.ndarray, out: cp.ndarray):
        pass

    @abstractmethod
    def potential_differences(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            out: npt.NDArray[np.float32]
    ):
        pass

    @abstractmethod
    def flux_differences(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            first_normals: npt.NDArray[np.complex64],
            second_normals: npt.NDArray[np.complex64],
            out: npt.NDArray[np.float32]
    ):
        pass

    @abstractmethod
    def update_velocity(self, dt: float, accelerations: npt.NDArray[np.complex64]):
        pass

    @property
    @abstractmethod
    def number_of_acceleration_points(self) -> int:
        pass

    @property
    @abstractmethod
    def acceleration_points(self) -> npt.NDArray[np.complex64]:
        pass
