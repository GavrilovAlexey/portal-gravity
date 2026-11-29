from typing import TYPE_CHECKING
import pygame

from src.models import DynamicPointParticle
from src.views import Displayer

if TYPE_CHECKING:
    from src.presenters import AppPresenter


class Renderer:
    __slots__ = ["_app_presenter"]

    def __init__(self, app_presenter: "AppPresenter"):
        self._app_presenter = app_presenter

    def render(self):
        self._render_heatmap()
        self._render_physical_objects()

        pygame.display.flip()

    def _render_heatmap(self):
        self._displayer.display_heatmap_values(self._app_presenter.heatmap.values)

    def _render_physical_objects(self):
        for physical_object in self._app_presenter.engine.physical_objects:
            if isinstance(physical_object, DynamicPointParticle):
                point = physical_object._position
                normalized_point = self._app_presenter.virtual_screen.to_normalized_coordinates(point)[0]
                self._displayer.display_point(
                    normalized_point, self._app_presenter.virtual_screen.to_normalized_dimension(0.05), (128, 128, 128)
                )

    @property
    def _displayer(self) -> Displayer:
        return self._app_presenter.main_window.displayer
