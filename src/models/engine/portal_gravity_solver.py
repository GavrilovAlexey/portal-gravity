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

        number_of_equations = first_points.size * 4
        number_of_parameters = sum(portal.number_of_parameters for portal in portals)

        coefficient_matrix = cp.zeros((number_of_equations, number_of_parameters), cp.float32)

        index = 0
        for portal in portals:
            portal.potential_difference_coefficients(
                first_points, second_points,
                coefficient_matrix[:number_of_equations // 2, index:index + portal.number_of_parameters]
            )
            index += portal.number_of_parameters

        index = 0
        for portal in portals:
            portal.flux_difference_coefficients(
                first_points, second_points, first_normals, second_normals,
                coefficient_matrix[number_of_equations // 2:, index:index + portal.number_of_parameters]
            )
            index += portal.number_of_parameters

        rhs_vector = np.zeros(number_of_equations, np.float32)

        calculator.potential_differences(
            first_points, second_points, rhs_vector[:number_of_equations // 4])
        rhs_vector[number_of_equations // 4:number_of_equations // 4 * 2] = rhs_vector[:number_of_equations // 4]

        calculator.flux_differences(
            first_points, second_points, first_normals, second_normals, rhs_vector[number_of_equations // 4 * 3:])
        rhs_vector[number_of_equations // 2:number_of_equations // 4 * 3] = rhs_vector[number_of_equations // 4 * 3:]

        rhs_vector = -cp.asarray(rhs_vector)

        norms = cp.linalg.norm(coefficient_matrix, axis=1)
        coefficient_matrix /= norms[:, cp.newaxis]
        rhs_vector /= norms

        if coefficient_matrix.shape[0] != coefficient_matrix.shape[1]:
            rhs_vector = coefficient_matrix.T @ rhs_vector
            coefficient_matrix = coefficient_matrix.T @ coefficient_matrix
        parameters = cp.linalg.solve(coefficient_matrix, rhs_vector)

        index = 0
        for portal in portals:
            portal.parameters = parameters[index:index + portal.number_of_parameters]
            index += portal.number_of_parameters
