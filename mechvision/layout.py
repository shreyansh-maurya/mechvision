"""Radial exploded layout: original stays intact; returns separate copy positions."""
import math
import numpy as np

def explode(components, spread=1.0, min_angle=0.5, iters=60):
    P = np.array([c.pos for c in components], float)
    n = len(P)
    if n == 0:
        return {}
    ctr = P.mean(0)
    ext = max(float(np.linalg.norm(c.size)) for c in components)
    D = P - ctr
    for i in range(n):                         # coincident parts: golden-angle spread
        if np.linalg.norm(D[i]) < 1e-3:
            z = 1 - 2 * (i + .5) / n; r = math.sqrt(1 - z * z); a = i * 2.39996
            D[i] = [r * math.cos(a), r * math.sin(a), z]
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    cosm = math.cos(min_angle)
    for _ in range(iters):                     # angular repulsion avoids overlap
        for i in range(n):
            for j in range(i + 1, n):
                if D[i] @ D[j] > cosm:
                    v = D[i] - D[j]
                    v = v / (np.linalg.norm(v) or 1) * .05 if np.linalg.norm(v) > 1e-6 else np.random.RandomState(i * n + j).randn(3) * .05
                    D[i] += v; D[j] -= v
        D /= np.linalg.norm(D, axis=1, keepdims=True)
    R = (np.linalg.norm(P - ctr, axis=1).max() + ext * 1.2) * spread
    return {c.id: (ctr + D[i] * R).round(4).tolist() for i, c in enumerate(components)}
