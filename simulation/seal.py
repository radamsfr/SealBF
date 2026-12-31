import numpy as np

from simulation.dynamics import DoubleIntegrator


class Seal(DoubleIntegrator):
    def __init__(
        self,
        position,
        velocity,
        mass=100.0,
        radius=0.5,
        max_thrust=200.0
    ):
        super().__init__(position, velocity)

        self.mass = mass
        self.radius = radius
        self.max_thrust = max_thrust

    @property
    def max_acceleration(self):
        return self.max_thrust / self.mass

    def apply_force(self, dt, force):
        force = np.asarray(force, dtype=float)

        acceleration = force / self.mass

        self.update(dt, acceleration)

    def eat_fish(self, fish_mass=20.0):
        self.mass += fish_mass