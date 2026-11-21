import cupy as cp

from config import INITIAL_SUBSTEPS_PER_FRAME, INITIAL_SUBSTEP_DT

from src.models.physical_objects import PhysicalObject
from src.models.portals import Portal
from .solver import Solver
from .calculator import Calculator


class Engine:
    __slots__ = ["solver", "calculator", "updater",
                 "_physical_objects", "_portals", "_external_field", "_substeps_per_frame", "_substep_dt"]

    def __init__(self):
        self.solver = Solver(self)
        self.calculator = Calculator(self)

        self._physical_objects: list[PhysicalObject] = []
        self._portals: list[Portal] = []

        self._external_field = cp.complex64(0)

        self._substeps_per_frame = INITIAL_SUBSTEPS_PER_FRAME
        self._substep_dt = cp.float32(INITIAL_SUBSTEP_DT)

    def add_physical_object(self, physical_object: PhysicalObject):
        self._physical_objects.append(physical_object)

    def add_portal(self, portal: Portal):
        self._portals.append(portal)

    def update(self):
        for _ in range(self._substeps_per_frame):

            updated_physical_objects = [
                physical_object.get_updated_version(self.calculator.field_strengths, self.portals, self._substep_dt)
                for physical_object in self._physical_objects
            ]

            self._physical_objects = updated_physical_objects
            self.solver.solve()

    @property
    def external_field(self) -> cp.complex64:
        return self._external_field

    @external_field.setter
    def external_field(self, value: complex):
        self._external_field = cp.complex64(value)

    @property
    def physical_objects(self) -> list[PhysicalObject]:
        return self._physical_objects.copy()

    @property
    def portals(self) -> list[Portal]:
        return self._portals.copy()
