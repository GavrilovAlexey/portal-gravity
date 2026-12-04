import numpy as np
from numpy import typing as npt

from models.geometric_objects import StationaryPolygonalChain

from .polygonal_chain_portal_curve import PolygonalChainPortalCurve


class StationaryPolygonalChainPortalCurve(StationaryPolygonalChain, PolygonalChainPortalCurve):
    def update_velocity(self, dt: float, accelerations: npt.NDArray[np.complex64]):
        pass

    @property
    def number_of_acceleration_points(self) -> int:
        return 0

    @property
    def acceleration_points(self) -> npt.NDArray[np.complex64]:
        return np.array([], np.complex64)
