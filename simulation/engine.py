import numpy as np

from simulation.seal import Seal
from simulation.controllers import CursorController


class Simulation:
    def __init__(self):
        self.seal = Seal(
            position=[5.0, 5.0],
            velocity=[0.0, 0.0]
        )

        self.controller = CursorController()

        self.nominal_force = np.zeros(2)
        self.filtered_force = np.zeros(2)

        self.time = 0.0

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