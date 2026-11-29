import numpy as np

from .point import Point


class DynamicPoint(Point):
    def __init__(self, position: complex, velocity: complex):
        Point.__init__(self, position)
        self._velocity = np.complex64(velocity)

    def update_position(self, dt: float):
        dt = np.float32(dt)
        self._position += self._velocity * dt
