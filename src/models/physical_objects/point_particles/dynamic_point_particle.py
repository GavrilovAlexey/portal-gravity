from models.geometric_objects import DynamicPoint

from .point_particle import PointParticle


class DynamicPointParticle(DynamicPoint, PointParticle):
    def __init__(self, position: complex, velocity: complex, mass: float):
        DynamicPoint.__init__(self, position, velocity)
        PointParticle.__init__(self, position, mass)
