from typing import TYPE_CHECKING
import numpy as np
import cupy as cp

from config import INITIAL_SUBSTEPS_PER_FRAME, INITIAL_SUBSTEP_DT, TOLERANCE
from models.collision import Collision

if TYPE_CHECKING:
    from .engine import Engine


class Updater:
    __slots__ = ("_engine", "_substeps_per_frame", "_substeps_dt")

    def __init__(self, engine: "Engine"):
        self._engine = engine

        self._substeps_per_frame = INITIAL_SUBSTEPS_PER_FRAME
        self._substeps_dt = INITIAL_SUBSTEP_DT

    def update(self):
        if not self._engine.physical_objects:
            return

        for _ in range(self._substeps_per_frame):
            self._substep_update()

    def _substep_update(self):
        physical_objects = self._engine.physical_objects

        acceleration_points = cp.asarray(np.concatenate(
            [physical_object.acceleration_points for physical_object in physical_objects]))
        accelerations = cp.zeros_like(acceleration_points)
        self._engine.calculator.field_strengths(acceleration_points, accelerations)

        time = self._substeps_dt
        while time > TOLERANCE:
            collisions: list[Collision] = []
            for i in range(len(physical_objects)):
                for j in range(i + 1, len(physical_objects)):
                    first_object = physical_objects[i]
                    second_object = physical_objects[j]

                    collision = Collision(first_object, second_object)
                    if collision and collision.time_of_collision <= time:
                        collisions.append(collision)

            dt = time
            if collisions:
                collisions.sort(key=lambda x: x.time_of_collision)
                dt = collisions[0].time_of_collision

            for physical_object in physical_objects:
                physical_object.update_position(dt)
            time -= dt

            for collision in collisions:
                if collision.time_of_collision - dt > TOLERANCE:
                    break
                collision.resolve()

        accelerations = cp.asnumpy(accelerations)

        index = 0
        for physical_object in physical_objects:
            physical_object.update_velocity(
                self._substeps_dt, accelerations[index:index + physical_object.number_of_acceleration_points])
            index += physical_object.number_of_acceleration_points

        self._engine.portal_gravity_solver.solve()
