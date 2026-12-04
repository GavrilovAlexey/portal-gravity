import numpy as np

from models.physical_objects import PhysicalObject

from ._find_time_of_collision import find_time_of_collision
from ._resolve_collision import resolve_collision


class Collision:
    __slots__ = ("_first_object", "_second_object", "_time_of_collision")

    def __init__(self, first_object: PhysicalObject, second_object: PhysicalObject):
        self._first_object = first_object
        self._second_object = second_object
        self._time_of_collision = find_time_of_collision(first_object, second_object)

    def __bool__(self):
        return not np.isnan(self._time_of_collision)

    def resolve(self):
        resolve_collision(self._first_object, self._second_object)

    @property
    def time_of_collision(self):
        return self._time_of_collision
