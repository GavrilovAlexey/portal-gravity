from typing import TYPE_CHECKING
import cupy as cp

if TYPE_CHECKING:
    from src.models import Engine


class Calculator:
    __slots__ = ["engine"]

    def __init__(self, engine: Engine):
        self.engine = engine

    def non_portal_complex_potentials(self, points: cp.ndarray) -> cp.ndarray:
        non_portal_complex_potentials = -cp.conj(self.engine.external_field) * points
        for physical_object in self.engine.physical_objects:
            non_portal_complex_potentials += physical_object.complex_potentials(points)
        return non_portal_complex_potentials

    def portal_complex_potentials(self, points: cp.ndarray) -> cp.ndarray:
        portal_complex_potentials = cp.zeros_like(points, dtype=cp.complex64)
        for portal in self.engine.portals:
            portal_complex_potentials += portal.complex_potentials(points)
        return portal_complex_potentials

    def complex_potentials(self, points: cp.ndarray) -> cp.ndarray:
        return self.non_portal_complex_potentials(points) + self.portal_complex_potentials(points)

    def non_portal_field_strengths(self, points: cp.ndarray) -> cp.ndarray:
        non_portal_field_strengths = cp.full(points.shape, self.engine.external_field, cp.complex64)
        for physical_object in self.engine.physical_objects:
            non_portal_field_strengths += physical_object.field_strengths(points)
        return non_portal_field_strengths

    def portal_field_strengths(self, points: cp.ndarray) -> cp.ndarray:
        portal_field_strengths = cp.zeros_like(points, dtype=cp.complex64)
        for portal in self.engine.portals:
            portal_field_strengths += portal.field_strengths(points)
        return portal_field_strengths

    def field_strengths(self, points: cp.ndarray) -> cp.ndarray:
        return self.non_portal_field_strengths(points) + self.portal_field_strengths(points)