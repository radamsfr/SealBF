import numpy as np


class PDController:
    def __init__(self, kp=9.0, kd=6.0):
        self.kp = kp
        self.kd = kd

    def compute_acceleration(self, position, velocity, target_position):
        e = target_position - position

        a = self.kp * e - self.kd * velocity

        return a


class CursorController:
    def __init__(self, saturation_distance=2.0):
        if saturation_distance <= 0:
            raise ValueError("Saturation distance must be positive.")

        self.saturation_distance = saturation_distance

    def compute_force(
        self,
        position,
        cursor_position,
        max_thrust,
        thrust_active
    ):
        if not thrust_active or cursor_position is None:
            return np.zeros(2, dtype=float)

        error = np.asarray(cursor_position, dtype=float) - position

        distance = np.linalg.norm(error)

        kp = max_thrust / self.saturation_distance

        if distance <= self.saturation_distance:
            return kp * error

        return max_thrust * error / distance