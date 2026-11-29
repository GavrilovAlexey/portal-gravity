from abc import ABC
import numpy as np
import numpy.typing as npt
import cupy as cp

from config import TOLERANCE
from models.geometric_objects import PolygonalChain
from models.physical_objects.portal_curves import PortalCurve

from ._kernels import *


class PolygonalChainPortalCurve(PolygonalChain, PortalCurve, ABC):
    def __init__(self, vertices: npt.NDArray[np.complex64], is_inverted: bool):
        PolygonalChain.__init__(self, vertices)
        PortalCurve.__init__(self, 2 * (len(self._vertices) - 1), is_inverted)

        self._collocation_ts = np.cumsum(np.abs(self._ends - self._starts), dtype=np.float32)
        self._length = self._collocation_ts[-1]
        self._collocation_ts = np.insert(self._collocation_ts, 0, 0) / self._length

    def points(self, ts: npt.NDArray[np.float32]) -> npt.NDArray[np.complex64]:
        real = np.interp(ts, self._collocation_ts, self._vertices.real).astype(np.float32)
        imag = np.interp(ts, self._collocation_ts, self._vertices.imag).astype(np.float32)
        return real + np.complex64(1j) * imag

    def normals(self, ts: npt.NDArray[np.float32]) -> npt.NDArray[np.complex64]:
        indexes = np.searchsorted(self._collocation_ts, ts, side='right') - 1
        starts = self._starts[indexes]
        ends = self._ends[indexes]
        directions = ends - starts
        return directions / np.abs(directions) * self._length * 1j * (-1 if self._is_inverted else 1)

    def complex_potentials(self, points: cp.ndarray, out: cp.ndarray):
        complex_potentials_kernel(
            points, cp.asarray(self._starts), cp.asarray(self._ends), self._parameters, TOLERANCE, out)

    def field_strengths(self, points: cp.ndarray, out: cp.ndarray):
        field_strengths_kernel(
            points, cp.asarray(self._starts), cp.asarray(self._ends), self._parameters, TOLERANCE, out)

    def potential_difference_coefficients(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            is_upper: bool,
            out: cp.ndarray
    ):
        arguments = (
            cp.asarray(first_points)[:, cp.newaxis], cp.asarray(second_points)[:, cp.newaxis],
            is_upper, cp.asarray(self._starts)[cp.newaxis, :], cp.asarray(self._ends)[cp.newaxis, :], TOLERANCE
        )
        monopole_potential_difference_coefficients_kernel(*arguments, out[:, :self._number_of_parameters // 2])
        dipole_potential_difference_coefficients_kernel(*arguments, out[:, self._number_of_parameters // 2:])

    def flux_difference_coefficients(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            first_normals: npt.NDArray[np.complex64],
            second_normals: npt.NDArray[np.complex64],
            is_upper: bool,
            out: cp.ndarray
    ):
        arguments = (
            cp.asarray(first_points)[:, cp.newaxis], cp.asarray(second_points)[:, cp.newaxis],
            cp.asarray(first_normals)[:, cp.newaxis], cp.asarray(second_normals)[:, cp.newaxis],
            is_upper, cp.asarray(self._starts)[cp.newaxis, :], cp.asarray(self._ends)[cp.newaxis, :], TOLERANCE
        )
        monopole_flux_difference_coefficients_kernel(*arguments, out[:, :self._number_of_parameters // 2])
        dipole_flux_difference_coefficients_kernel(*arguments, out[:, self._number_of_parameters // 2:])

    @property
    def segments(self) -> npt.NDArray[np.float32]:
        return self._collocation_ts.copy()

    @property
    def _starts(self) -> npt.NDArray[np.complex64]:
        return self._vertices[:-1]

    @property
    def _ends(self) -> npt.NDArray[np.complex64]:
        return self._vertices[1:]
