import numpy as np


class CircularObstacle:
    def __init__(self, center, radius):
        self.center = np.asarray(center, dtype=float)
        self.radius = radius

    def signed_distance(self, position):
        displacement = position - self.center
        distance = np.linalg.norm(displacement) - self.radius
        return distance

    def clearance(self, position, radius=0.0):
        clearance_distance = self.signed_distance(position) - radius
        return clearance_distance

    def collides(self, position, radius=0.0):
        return self.clearance(position, radius) < 0.0