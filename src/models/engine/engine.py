import numpy as np

from config import INITIAL_SUBSTEPS_PER_FRAME, INITIAL_SUBSTEP_DT
from models.physical_objects import PhysicalObject
from models.portal import Portal

from .calculator import Calculator
from .portal_gravity_solver import PortalGravitySolver


class Engine:
    __slots__ = (
        "calculator", "portal_gravity_solver",
        "_physical_objects", "_classical_physical_objects", "_portals",
        "_external_field",
        "_substeps_per_frame", "_substep_dt"
    )

    def __init__(self):
        self.calculator = Calculator(self)
        self.portal_gravity_solver = PortalGravitySolver(self)

        self._physical_objects: list[PhysicalObject] = []
        self._classical_physical_objects: list[PhysicalObject] = []
        self._portals: list[Portal] = []

        self._external_field = np.complex64(0 + 0j)

        self._substeps_per_frame = INITIAL_SUBSTEPS_PER_FRAME
        self._substep_dt = INITIAL_SUBSTEP_DT

    def add_classical_physical_object(self, classical_physical_objects: PhysicalObject):
        self._physical_objects.append(classical_physical_objects)
        self._classical_physical_objects.append(classical_physical_objects)

    def add_portal(self, portal: Portal):
        self._physical_objects.append(portal.first_portal_curve)
        self._physical_objects.append(portal.second_portal_curve)
        self._portals.append(portal)

    def update(self):
        for _ in range(self._substeps_per_frame):
            for physical_object in self._physical_objects:
                physical_object.update_position(self._substep_dt)
            self.portal_gravity_solver.solve()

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
