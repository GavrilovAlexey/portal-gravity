import numpy as np

from models.physical_objects import PhysicalObject
from models.portal import Portal

from .calculator import Calculator
from .portal_gravity_solver import PortalGravitySolver
from .updater import Updater


class Engine:
    __slots__ = (
        "calculator", "portal_gravity_solver", "updater",
        "_physical_objects", "_classical_physical_objects", "_portals",
        "_external_field",
    )

    def __init__(self):
        self.calculator = Calculator(self)
        self.portal_gravity_solver = PortalGravitySolver(self)
        self.updater = Updater(self)

        self._physical_objects: list[PhysicalObject] = []
        self._classical_physical_objects: list[PhysicalObject] = []
        self._portals: list[Portal] = []

        self._external_field = np.complex64(0 + 0j)

    def add_classical_physical_object(self, classical_physical_objects: PhysicalObject):
        self._physical_objects.append(classical_physical_objects)
        self._classical_physical_objects.append(classical_physical_objects)

    def add_portal(self, portal: Portal):
        self._physical_objects.append(portal.first_portal_curve)
        self._physical_objects.append(portal.second_portal_curve)
        self._portals.append(portal)

    @property
    def physical_objects(self) -> list[PhysicalObject]:
        return self._physical_objects.copy()

    @property
    def portals(self) -> list[Portal]:
        return self._portals.copy()

    @property
    def classical_physical_objects(self) -> list[PhysicalObject]:
        return self._classical_physical_objects.copy()

    @property
    def external_field(self) -> np.complex64:
        return self._external_field

    @external_field.setter
    def external_field(self, value: complex):
        self._external_field = np.complex64(value)
