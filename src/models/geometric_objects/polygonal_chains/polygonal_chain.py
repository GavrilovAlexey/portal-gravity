from abc import ABC
import numpy as np
import numpy.typing as npt

from models.geometric_objects import GeometricObject


class PolygonalChain(GeometricObject, ABC):
    def __init__(self, vertices: npt.NDArray[np.complex64]):
        self._vertices = vertices.copy()
