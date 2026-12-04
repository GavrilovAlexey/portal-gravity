from abc import ABC, abstractmethod
import numpy as np

from models.geometric_objects import GeometricObject


class Point(GeometricObject, ABC):
    def __init__(self, position: complex):
        self._position = np.complex64(position)
