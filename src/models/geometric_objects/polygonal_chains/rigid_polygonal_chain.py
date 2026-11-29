import numpy as np
import numpy.typing as npt

from .polygonal_chain import PolygonalChain


class RigidPolygonalChain(PolygonalChain):
    def __init__(
            self,
            vertices: npt.NDArray[np.complex64],
            center: complex,
            velocity: complex,
            angular_velocity: float
    ):
        PolygonalChain.__init__(self, vertices)
        self._center = np.complex64(center)
        self._velocity = np.complex64(velocity)
        self._angular_velocity = np.float32(angular_velocity)

    def update_position(self, dt: float):
        dt = np.float32(dt)

        self._vertices = self._center + (self._vertices - self._center) * np.exp(1j * self._angular_velocity * dt)
        self._center += self._velocity * dt
        self._vertices += self._velocity * dt
