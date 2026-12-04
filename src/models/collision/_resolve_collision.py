from multipledispatch import dispatch

from models.physical_objects import *


@dispatch(PhysicalObject, PhysicalObject)
def resolve_collision(first_object: PhysicalObject, second_object: PhysicalObject):
    pass