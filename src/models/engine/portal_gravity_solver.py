from typing import TYPE_CHECKING
import numpy as np
import cupy as cp

if TYPE_CHECKING:
    from .engine import Engine


class PortalGravitySolver:
    __slots__ = ("_engine",)

    def __init__(self, engine: "Engine"):
        self._engine = engine

    def solve(self):
        calculator = self._engine.calculator
        if not self._engine.portals:
            return
        portals = self._engine.portals

        first_points = np.concatenate([portal.first_points for portal in portals])
        second_points = np.concatenate([portal.second_points for portal in portals])
        first_normals = np.concatenate([portal.first_normals for portal in portals])
        second_normals = np.concatenate([portal.second_normals for portal in portals])
        number_of_parameters = first_points.size * 4

        coefficient_matrix = cp.zeros((number_of_parameters, number_of_parameters), cp.float32)

        index = 0
        for portal in portals:
            portal.potential_difference_coefficients(
                first_points, second_points,
                coefficient_matrix[:number_of_parameters // 2, index:index + portal.number_of_parameters]
            )
            index += portal.number_of_parameters

        index = 0
        for portal in portals:
            portal.flux_difference_coefficients(
                first_points, second_points, first_normals, second_normals,
                coefficient_matrix[number_of_parameters // 2:, index:index + portal.number_of_parameters]
            )
            index += portal.number_of_parameters

        rhs_vector = np.zeros(number_of_parameters, np.float32)

        calculator.potential_differences(
            first_points, second_points, rhs_vector[:first_points.size])
        rhs_vector[first_points.size:first_points.size * 2] = rhs_vector[:first_points.size]

        calculator.flux_differences(
            first_points, second_points, first_normals, second_normals, rhs_vector[first_points.size * 3:])
        rhs_vector[first_points.size * 2:first_points.size * 3] = rhs_vector[first_points.size * 3:]

        parameters = cp.linalg.solve(coefficient_matrix, -cp.asarray(rhs_vector))
        index = 0
        for portal in portals:
            portal.parameters = parameters[index:index + portal.number_of_parameters]
            index += portal.number_of_parameters
