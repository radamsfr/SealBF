import numpy as np

from simulation.seal import Seal
from simulation.controllers import CursorController
from simulation.iceberg import Iceberg
from simulation.obstacles import CircularObstacle


class Simulation:
    def __init__(self):
        self.seal = Seal(
            position=[5.0, 5.0],
            velocity=[0.0, 0.0]
        )

        self.controller = CursorController()
        
        self.iceberg = Iceberg([
            [2.0, 0.5],
            [7.5, 0.5],
            [9.5, 2.5],
            [9.5, 7.0],
            [8.0, 9.0],
            [5.5, 9.5],
            [2.0, 9.0],
            [0.5, 7.0],
            [0.5, 3.0]
        ])

        self.obstacles = [
            CircularObstacle(center=[2.5, 3.0], radius=0.65),
            CircularObstacle(center=[7.5, 4.5], radius=0.80),
            CircularObstacle(center=[4.0, 7.5], radius=0.70)
        ]

        self.nominal_force = np.zeros(2)
        self.filtered_force = np.zeros(2)

        self.time = 0.0
        
    @property
    def in_collision(self):
        position = self.seal.position
        radius = self.seal.radius

        return (
            not self.iceberg.contains(position, radius)
            or any(
                obstacle.collides(position, radius)
                for obstacle in self.obstacles
            )
        )

    def step(self, dt, cursor_position=None, thrust_active=False):
        self._update_nominal_force(cursor_position, thrust_active)
        self._update_filtered_force()
        self._update_seal(dt)

        self.time += dt

    def _update_nominal_force(self, cursor_position, thrust_active):
        self.nominal_force = self.controller.compute_force(
            position=self.seal.position,
            cursor_position=cursor_position,
            max_thrust=self.seal.max_thrust,
            thrust_active=thrust_active
        )     

    def _update_filtered_force(self):
        # For now, pass nominal force directly
        self.filtered_force = self.nominal_force.copy()

    def _update_seal(self, dt):
        self.seal.apply_force(dt, self.filtered_force)