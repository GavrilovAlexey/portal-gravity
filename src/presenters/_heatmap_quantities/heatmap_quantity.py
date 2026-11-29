from abc import ABC, abstractmethod
import cupy as cp

from src.models import Engine


class HeatmapQuantity(ABC):
    __slots__ = ["_engine"]

    def __init__(self, engine: Engine):
        self._engine = engine

    @abstractmethod
    def calculate(self, grid: cp.ndarray, out: cp.ndarray):
        pass
