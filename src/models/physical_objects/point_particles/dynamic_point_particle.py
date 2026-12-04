import numpy as np
import numpy.typing as npt

from models.geometric_objects import DynamicPoint

from .point_particle import PointParticle


class DynamicPointParticle(DynamicPoint, PointParticle):
    def __init__(self, position: complex, velocity: complex, mass: float):
        DynamicPoint.__init__(self, position, velocity)
        PointParticle.__init__(self, position, mass)

    def update_velocity(self, dt: float, accelerations: npt.NDArray[np.complex64]):
        self._velocity += accelerations[0] * dt

    @property
    def number_of_acceleration_points(self) -> int:
        return 1

    @property
    def acceleration_points(self) -> npt.NDArray[np.complex64]:
        return np.array([self._position], np.complex64)
