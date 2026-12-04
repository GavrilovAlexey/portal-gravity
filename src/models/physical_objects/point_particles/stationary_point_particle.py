import numpy as np
from numpy import typing as npt

from models.geometric_objects import StationaryPoint

from .point_particle import PointParticle


class StationaryPointParticle(StationaryPoint, PointParticle):
    def __init__(self, position: complex, mass: float):
        StationaryPoint.__init__(self, position)
        PointParticle.__init__(self, position, mass)

    def update_velocity(self, dt: float, accelerations: npt.NDArray[np.complex64]):
        pass

    @property
    def number_of_acceleration_points(self) -> int:
        return 0

    @property
    def acceleration_points(self) -> npt.NDArray[np.complex64]:
        return np.array([], np.complex64)
