from abc import ABC, abstractmethod
import numpy as np
import numpy.typing as npt
import cupy as cp

from config import G, TOLERANCE
from models.geometric_objects import Point
from models.physical_objects import PhysicalObject


class PointParticle(Point, PhysicalObject, ABC):
    def __init__(self, position: complex, mass: float):
        Point.__init__(self, position)
        self._mass = np.float32(mass)

    def complex_potentials(self, points: cp.ndarray, out: cp.ndarray):
        out += G * self._mass * cp.log(self._position - points)

    def field_strengths(self, points: cp.ndarray, out: cp.ndarray):
        out += cp.where(cp.abs(self._position - points) <= TOLERANCE, np.complex64(0),
                        G * self._mass / cp.conj(self._position - points))

    def potential_differences(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            out: npt.NDArray[np.float32]
    ):
        out += G * self._mass * np.log(np.abs(self._position - first_points) / np.abs(self._position - second_points))

    def flux_differences(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            first_normals: npt.NDArray[np.complex64],
            second_normals: npt.NDArray[np.complex64],
            out: npt.NDArray[np.float32]
    ):
        out += G * self._mass * (np.conj(first_normals) / np.conj(self._position - first_points)).real
        out -= G * self._mass * (np.conj(second_normals) / np.conj(self._position - second_points)).real
