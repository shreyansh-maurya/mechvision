"""URDF / MJCF generation (box geometry from approximate sizes)."""
import xml.etree.ElementTree as ET

def _s(v): return " ".join(f"{x:.5f}" for x in v)

def _tree(model):
    comps = {c.id: c for c in model["components"]}
    jc = {j.child: j for j in model["joints"]}
    roots = [c for c in model["components"] if c.id not in jc]
    if not roots: raise ValueError("no root component")
    frame = {}
    for c in model["components"]:
        frame[c.id] = list(jc[c.id].origin) if c.id in jc else list(c.pos)
    # extra roots attached fixed to first root so the tree is connected
    return comps, jc, roots, frame

def _sub(a, b): return [x - y for x, y in zip(a, b)]

def to_urdf(model):
    comps, jc, roots, frame = _tree(model)
    r = ET.Element("robot", name=model["object"].replace(" ", "_"))
    r.append(ET.Comment(" APPROXIMATE geometry/parameters estimated by MechVision; not measured "))
    for c in model["components"]:
        l = ET.SubElement(r, "link", name=c.id)
        for t in ("visual", "collision"):
            e = ET.SubElement(l, t)
            ET.SubElement(e, "origin", xyz=_s(_sub(c.pos, frame[c.id])), rpy="0 0 0")
            ET.SubElement(ET.SubElement(e, "geometry"), "box", size=_s(c.size))
        i = ET.SubElement(l, "inertial"); ET.SubElement(i, "mass", value="0.5")
        ET.SubElement(i, "origin", xyz=_s(_sub(c.pos, frame[c.id])))
        ET.SubElement(i, "inertia", ixx="0.001", iyy="0.001", izz="0.001", ixy="0", ixz="0", iyz="0")
    extra = [] if not roots else roots[1:]
    for c in extra:
        j = ET.SubElement(r, "joint", name=f"fix_{c.id}", type="fixed")
        ET.SubElement(j, "parent", link=roots[0].id); ET.SubElement(j, "child", link=c.id)
        ET.SubElement(j, "origin", xyz=_s(_sub(frame[c.id], frame[roots[0].id])))
    for jt in model["joints"]:
        j = ET.SubElement(r, "joint", name=jt.name, type=jt.type)
        ET.SubElement(j, "parent", link=jt.parent); ET.SubElement(j, "child", link=jt.child)
        ET.SubElement(j, "origin", xyz=_s(_sub(jt.origin, frame[jt.parent])), rpy="0 0 0")
        if jt.type != "fixed":
            ET.SubElement(j, "axis", xyz=_s(jt.axis))
        if jt.type in ("revolute", "prismatic"):
            ET.SubElement(j, "limit", lower=str(jt.limits[0]), upper=str(jt.limits[1]), effort="10", velocity="1")
    ET.indent(r)
    return '<?xml version="1.0"?>\n' + ET.tostring(r, encoding="unicode")

def to_mjcf(model):
    comps, jc, roots, frame = _tree(model)
    kids = {}
    for j in model["joints"]: kids.setdefault(j.parent, []).append(j)
    m = ET.Element("mujoco", model=model["object"].replace(" ", "_"))
    ET.SubElement(m, "compiler", angle="radian")
    ET.SubElement(m, "option", gravity="0 0 0")   # approximate model: gravity off for kinematic demo
    wb = ET.SubElement(m, "worldbody")
    def add(parent_el, cid, parent_frame):
        c = comps[cid]
        b = ET.SubElement(parent_el, "body", name=cid, pos=_s(_sub(frame[cid], parent_frame)))
        j = jc.get(cid)
        if j and j.type != "fixed":
            at = dict(name=j.name, type="slide" if j.type == "prismatic" else "hinge", axis=_s(j.axis))
            if j.limits: at.update(range=_s(j.limits), limited="true")
            ET.SubElement(b, "joint", **at)
        ET.SubElement(b, "geom", name=cid + "_geom", type="box", size=_s([s / 2 for s in c.size]),
                      pos=_s(_sub(c.pos, frame[cid])), mass="0.5")
        for k in kids.get(cid, []): add(b, k.child, frame[cid])
    for r in roots: add(wb, r.id, [0, 0, 0])
    ET.indent(m)
    return ET.tostring(m, encoding="unicode")
