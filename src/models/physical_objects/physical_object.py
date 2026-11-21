from abc import ABC, abstractmethod
from typing import Callable
import cupy as cp


class PhysicalObject(ABC):
    @abstractmethod
    def complex_potentials(self, points: cp.ndarray) -> cp.ndarray:
        pass

    @abstractmethod
    def field_strengths(self, points: cp.ndarray) -> cp.ndarray:
        pass

    @abstractmethod
    def get_updated_version(
            self,
            field_strengths: Callable[[cp.ndarray], cp.ndarray],
            dt: cp.float32
    ) -> PhysicalObject:
        pass
