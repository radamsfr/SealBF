import numpy as np


class Iceberg:
    def __init__(self, vertices):
        self.vertices = np.asarray(vertices, dtype=float)

        self.normals = self._compute_inward_normals()

    def _compute_inward_normals(self):
        normals = []
        
        for q_i, q_next in zip(self.vertices, np.roll(self.vertices, -1, axis=0)):
            edge = q_next - q_i
            normal = np.array([-edge[1], edge[0]])
            normal /= np.linalg.norm(normal)
            normals.append(normal)
            
        return np.array(normals)

    def signed_distances(self, position):
        displacements = position - self.vertices
        distances = np.sum(displacements * self.normals, axis=1)

        return distances

    def contains(self, position, radius=0.0):
        return np.all(self.signed_distances(position) - radius >= 0.0)