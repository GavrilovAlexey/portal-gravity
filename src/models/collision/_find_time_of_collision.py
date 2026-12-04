from multipledispatch import dispatch
import numpy as np

from models.geometric_objects import *

from config import TOLERANCE


@dispatch(GeometricObject, GeometricObject)
def find_time_of_collision(first_object: GeometricObject, second_object: GeometricObject) -> float:
    return np.nan
