import numpy as np
import numpy.typing as npt
import cupy as cp

from config import TOLERANCE
from models.physical_objects import PortalCurve


class Portal:
    def __init__(self, first_portal_curve: PortalCurve, second_portal_curve: PortalCurve):
        self._first_portal_curve = first_portal_curve
        self._second_portal_curve = second_portal_curve

        self._ts: npt.NDArray[np.float32]
        self._generate_ts()

    def potential_difference_coefficients(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            out: cp.ndarray
    ):
        are_identical = (self._first_portal_curve.is_inverted == self._second_portal_curve.is_inverted)

        self._first_portal_curve.potential_difference_coefficients(
            first_points, second_points, True,
            out[:first_points.size, :self._first_portal_curve.number_of_parameters]
        )
        self._second_portal_curve.potential_difference_coefficients(
            first_points, second_points, not are_identical,
            out[:first_points.size, self._first_portal_curve.number_of_parameters:]
        )

        self._first_portal_curve.potential_difference_coefficients(
            first_points, second_points, False,
            out[first_points.size:, :self._first_portal_curve.number_of_parameters]
        )
        self._second_portal_curve.potential_difference_coefficients(
            first_points, second_points, are_identical,
            out[first_points.size:, self._first_portal_curve.number_of_parameters:]
        )

    def flux_difference_coefficients(
            self,
            first_points: npt.NDArray[np.complex64],
            second_points: npt.NDArray[np.complex64],
            first_normals: npt.NDArray[np.complex64],
            second_normals: npt.NDArray[np.complex64],
            out: cp.ndarray
    ):
        are_identical = (self._first_portal_curve.is_inverted == self._second_portal_curve.is_inverted)

        self._first_portal_curve.flux_difference_coefficients(
            first_points, second_points, first_normals, second_normals, True,
            out[:first_points.size, :self._first_portal_curve.number_of_parameters]
        )
        self._second_portal_curve.flux_difference_coefficients(
            first_points, second_points, first_normals, second_normals, not are_identical,
            out[:first_points.size, self._first_portal_curve.number_of_parameters:]
        )

        self._first_portal_curve.flux_difference_coefficients(
            first_points, second_points, first_normals, second_normals, False,
            out[first_points.size:, :self._first_portal_curve.number_of_parameters]
        )
        self._second_portal_curve.flux_difference_coefficients(
            first_points, second_points, first_normals, second_normals, are_identical,
            out[first_points.size:, self._first_portal_curve.number_of_parameters:]
        )

    def _generate_ts(self):
        segments = sorted(list(set(self._first_portal_curve.segments) | set(self._second_portal_curve.segments)))

        filtered_segments = [segments[0]]
        for i in range(1, len(segments)):
            if segments[i] - filtered_segments[-1] > 2 * TOLERANCE:
                filtered_segments.append(segments[i])

        ts = [(filtered_segments[i] + filtered_segments[i - 1]) / 2 for i in range(1, len(filtered_segments))]
        self._ts = np.array(ts)

    @property
    def first_portal_curve(self):
        return self._first_portal_curve

    @property
    def second_portal_curve(self):
        return self._second_portal_curve

    @property
    def first_points(self) -> npt.NDArray[np.complex64]:
        return self._first_portal_curve.points(self._ts)

    @property
    def second_points(self) -> npt.NDArray[np.complex64]:
        return self._second_portal_curve.points(self._ts)

    @property
    def first_normals(self) -> npt.NDArray[np.complex64]:
        return self._first_portal_curve.normals(self._ts)

    @property
    def second_normals(self) -> npt.NDArray[np.complex64]:
        return self._second_portal_curve.normals(self._ts)

    @property
    def number_of_parameters(self) -> int:
        return self._first_portal_curve.number_of_parameters + self._second_portal_curve.number_of_parameters

    @property
    def parameters(self) -> npt.NDArray[np.float32]:
        return np.concatenate((self._first_portal_curve.parameters, self._second_portal_curve.parameters))

    @parameters.setter
    def parameters(self, value: npt.NDArray[np.float32]):
        self._first_portal_curve.parameters = value[:self._first_portal_curve.number_of_parameters]
        self._second_portal_curve.parameters = value[self._first_portal_curve.number_of_parameters:]
