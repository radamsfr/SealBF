import numpy as np

class BarrierConstraints:
    def __init__(self, lambda1=2.0, lambda2=2.0, margin=0.1):
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.margin = margin

    def iceberg_constraints(self, seal, iceberg):
        p = seal.position
        v = seal.velocity
        m = seal.mass
        radius = seal.radius
        N = iceberg.normals.copy()
        signed_distances = iceberg.signed_distances(p)
        
        H = signed_distances - (radius + self.margin)
        
        A = N
        b = -m * ((self.lambda1 + self.lambda2) * (N @ v) + self.lambda1 * self.lambda2 * H)
        
        return A, b