from typing import TYPE_CHECKING
import cupy as cp
import pygame

from config import HEATMAP_RESOLUTION_SCALE

if TYPE_CHECKING:
    from .main_window import MainWindow


class Displayer:
    __slots__ = ("_main_window",)

    def __init__(self, main_window: "MainWindow"):
        self._main_window = main_window

    def display_heatmap_values(self, values: cp.ndarray):
        colors = self._main_window.colormap(values)
        heatmap = cp.reshape(colors, (*(self._main_window.size * HEATMAP_RESOLUTION_SCALE).astype(cp.int32), 3))
        heatmap = cp.asnumpy(heatmap)

        surface = pygame.surfarray.make_surface(heatmap)
        surface = pygame.transform.scale(surface, self._main_window.size)
        self._main_window.hardware_screen.blit(surface, (0, 0))
