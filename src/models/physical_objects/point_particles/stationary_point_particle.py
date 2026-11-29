from models.geometric_objects import StationaryPoint

from .point_particle import PointParticle


class StationaryPointParticle(StationaryPoint, PointParticle):
    def __init__(self, position: complex, mass: float):
        StationaryPoint.__init__(self, position)
        PointParticle.__init__(self, position, mass)
