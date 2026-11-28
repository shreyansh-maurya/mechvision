"""Joint validation and forward kinematics helpers."""
import math
import numpy as np

def validate_model(model):
    """Normalises axes/origins/limits in place; returns list of problems (empty = valid)."""
    ids = {c.id: c for c in model["components"]}
    errs, seen_child = [], set()
    for j in model["joints"]:
        if j.parent not in ids or j.child not in ids: errs.append(f"{j.name}: unknown parent/child")
        if j.child in seen_child: errs.append(f"{j.name}: child {j.child} has two parents")
        seen_child.add(j.child)
        a = np.array(j.axis, float); nrm = np.linalg.norm(a)
        if nrm < 1e-6:
            errs.append(f"{j.name}: zero axis"); a = np.array([0., 0, 1]); nrm = 1
        j.axis = (a / nrm).round(6).tolist()
        if j.origin is None and j.child in ids: j.origin = list(ids[j.child].pos)
        if j.type == "revolute" and not j.limits: j.limits = [-math.pi, math.pi]
        if j.type == "prismatic" and not j.limits: j.limits = [0, .1]
        if j.type in ("fixed", "continuous"): j.limits = None
        if j.limits and j.limits[0] > j.limits[1]: j.limits = [j.limits[1], j.limits[0]]
        if j.limits: j.initial = min(max(j.initial, j.limits[0]), j.limits[1])
    par = {j.child: j.parent for j in model["joints"]}      # cycle check
    for c in par:
        s, x = set(), c
        while x in par:
            if x in s: errs.append(f"cycle at {x}"); break
            s.add(x); x = par[x]
    return errs

def rot(axis, ang):
    a = np.array(axis, float); x, y, z = a; c, s = math.cos(ang), math.sin(ang); C = 1 - c
    return np.array([[c + x*x*C, x*y*C - z*s, x*z*C + y*s], [y*x*C + z*s, c + y*y*C, y*z*C - x*s], [z*x*C - y*s, z*y*C + x*s, c + z*z*C]])

def pose_point(joint, point, value):
    """Position of a point carried by the joint's child after moving by `value`."""
    p = np.array(point, float)
    if joint.type in ("revolute", "continuous"):
        o = np.array(joint.origin, float); return (o + rot(joint.axis, value) @ (p - o)).tolist()
    if joint.type == "prismatic": return (p + np.array(joint.axis) * value).tolist()
    return p.tolist()
