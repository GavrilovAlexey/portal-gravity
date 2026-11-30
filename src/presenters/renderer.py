from typing import TYPE_CHECKING
import pygame

from src.models import DynamicPointParticle
from src.views import Displayer

if TYPE_CHECKING:
    from src.presenters import AppPresenter


class Renderer:
    __slots__ = ("_app_presenter",)

    def __init__(self, app_presenter: "AppPresenter"):
        self._app_presenter = app_presenter

    def render(self):
        self._render_heatmap()
        pygame.display.flip()

    def _render_heatmap(self):
        self._displayer.display_heatmap_values(self._app_presenter.heatmap.values)

    @property
    def _displayer(self) -> Displayer:
        return self._app_presenter.main_window.displayer
