from abc import ABC, abstractmethod


class GeometricObject(ABC):
    @abstractmethod
    def update_position(self, dt: float):
        pass
