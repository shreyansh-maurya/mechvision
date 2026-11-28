"""
URDF Exporter - Generate URDF and MJCF files from joint data
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Any, Optional


class URDFExporter:
    """
    Exports joint data to URDF and MJCF formats with realistic physical properties,
    proper kinematics hierarchy, and visual materials.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.precision = self.config.get("precision", 4)

    def export(self, joints: List[Dict[str, Any]], output_dir: Path,
               dimensions: Optional[Dict[str, Dict[str, float]]] = None) -> Path:
        """
        Export joints to URDF and MJCF formats.

        Args:
            joints: List of fitted joint parameters
            output_dir: Output directory
            dimensions: Optional measured link dimensions (from the video),
                e.g. {"base": {x,y,z,mass}, "child": {x,y,z,mass}}

        Returns:
            Path to exported URDF file
        """
        output_dir = Path(output_dir)
        model_dir = output_dir / "model"
        model_dir.mkdir(parents=True, exist_ok=True)

        # Generate URDF
        urdf_path = model_dir / "model.urdf"
        self._write_urdf(joints, urdf_path, dimensions)

        # Generate MJCF
        mjcf_path = model_dir / "model.xml"
        self._write_mjcf(joints, mjcf_path, dimensions)

        return urdf_path

    def _determine_dimensions(self, joints: List[Dict[str, Any]],
                              override: Optional[Dict[str, Dict[str, float]]] = None
                              ) -> Dict[str, Dict[str, float]]:
        """Measured dimensions when available, otherwise context-based defaults."""
        if override and override.get("base") and override.get("child"):
            dims = {}
            for key, default_mass in (("base", 1.0), ("child", 0.5)):
                part = override[key]
                dims[key] = {
                    "x": round(float(part.get("x", 0.1)), 4),
                    "y": round(float(part.get("y", 0.1)), 4),
                    "z": round(float(part.get("z", 0.02)), 4),
                    "mass": round(float(part.get("mass", default_mass)), 3),
                }
            return dims

        context = " ".join([
            str(j.get("name", "")) + " " + str(j.get("child", "")) + " " + str(j.get("parent", ""))
            for j in joints
        ]).lower()

        if any(w in context for w in ["lid", "laptop", "macbook", "display", "screen"]):
            return {
                "base": {"x": 0.31, "y": 0.215, "z": 0.012, "mass": 1.2},
                "child": {"x": 0.31, "y": 0.215, "z": 0.007, "mass": 0.6},
            }
        elif any(w in context for w in ["drawer", "slide", "cabinet"]):
            return {
                "base": {"x": 0.35, "y": 0.40, "z": 0.45, "mass": 8.0},
                "child": {"x": 0.32, "y": 0.38, "z": 0.15, "mass": 1.5},
            }
        elif any(w in context for w in ["door", "microwave", "fridge"]):
            return {
                "base": {"x": 0.45, "y": 0.35, "z": 0.32, "mass": 6.5},
                "child": {"x": 0.42, "y": 0.02, "z": 0.30, "mass": 1.0},
            }
        elif any(w in context for w in ["rotor", "rotat", "spin", "wheel", "fan", "knob", "turntable"]):
            # Rotation model: pedestal base + thin spinning rotor disc
            return {
                "base": {"x": 0.10, "y": 0.10, "z": 0.18, "mass": 1.8},
                "child": {"x": 0.34, "y": 0.34, "z": 0.03, "mass": 0.6},
            }
        else:
            return {
                "base": {"x": 0.22, "y": 0.22, "z": 0.05, "mass": 1.0},
                "child": {"x": 0.16, "y": 0.16, "z": 0.04, "mass": 0.5},
            }

    def _calc_box_inertia(self, mass: float, x: float, y: float, z: float) -> Dict[str, float]:
        """Calculate moments of inertia for a uniform box."""
        ixx = (1.0 / 12.0) * mass * (y * y + z * z)
        iyy = (1.0 / 12.0) * mass * (x * x + z * z)
        izz = (1.0 / 12.0) * mass * (x * x + y * y)
        return {
            "ixx": round(ixx, 6),
            "ixy": 0.0,
            "ixz": 0.0,
            "iyy": round(iyy, 6),
            "iyz": 0.0,
            "izz": round(izz, 6),
        }

    def _write_urdf(self, joints: List[Dict[str, Any]], output_path: Path,
                    dimensions: Optional[Dict[str, Dict[str, float]]] = None):
        """Write valid URDF format file with materials and physical properties."""
        dims = self._determine_dimensions(joints, dimensions)
        base_dim = dims["base"]
        child_dim = dims["child"]

        robot = ET.Element("robot")
        robot.set("name", "mechvision_model")

        # Determine root link name (ensure it matches joint's parent link)
        all_parents = set(j.get("parent", "base_link") for j in joints)
        all_children = set(j.get("child", "link_1") for j in joints)
        root_candidates = all_parents - all_children
        root_name = list(root_candidates)[0] if root_candidates else (
            joints[0].get("parent", "base_link") if joints else "base_link"
        )

        # 1. Base / Root Link
        base_link = ET.SubElement(robot, "link")
        base_link.set("name", root_name)

        # Visual
        visual = ET.SubElement(base_link, "visual")
        geom = ET.SubElement(visual, "geometry")
        box = ET.SubElement(geom, "box")
        box.set("size", f"{base_dim['x']} {base_dim['y']} {base_dim['z']}")
        mat = ET.SubElement(visual, "material")
        mat.set("name", "chassis_slate")
        color = ET.SubElement(mat, "color")
        color.set("rgba", "0.20 0.25 0.33 1.0")

        # Collision
        collision = ET.SubElement(base_link, "collision")
        geom_c = ET.SubElement(collision, "geometry")
        box_c = ET.SubElement(geom_c, "box")
        box_c.set("size", f"{base_dim['x']} {base_dim['y']} {base_dim['z']}")

        # Inertial
        inertial = ET.SubElement(base_link, "inertial")
        mass = ET.SubElement(inertial, "mass")
        mass.set("value", str(base_dim["mass"]))
        inertia_vals = self._calc_box_inertia(base_dim["mass"], base_dim["x"], base_dim["y"], base_dim["z"])
        inertia = ET.SubElement(inertial, "inertia")
        for k, v in inertia_vals.items():
            inertia.set(k, str(v))

        # 2. Child Links and Joints
        for joint in joints:
            child_name = joint.get("child", "link_1")
            parent_name = joint.get("parent", root_name)

            # Child link
            link = ET.SubElement(robot, "link")
            link.set("name", child_name)

            # Visual
            vis = ET.SubElement(link, "visual")
            g = ET.SubElement(vis, "geometry")
            b = ET.SubElement(g, "box")
            b.set("size", f"{child_dim['x']} {child_dim['y']} {child_dim['z']}")
            m = ET.SubElement(vis, "material")
            m.set("name", "accent_indigo")
            c = ET.SubElement(m, "color")
            c.set("rgba", "0.38 0.45 0.95 1.0")

            # Collision
            col = ET.SubElement(link, "collision")
            g_c = ET.SubElement(col, "geometry")
            b_c = ET.SubElement(g_c, "box")
            b_c.set("size", f"{child_dim['x']} {child_dim['y']} {child_dim['z']}")

            # Inertial
            inert = ET.SubElement(link, "inertial")
            m_elem = ET.SubElement(inert, "mass")
            m_elem.set("value", str(child_dim["mass"]))
            child_inertia = self._calc_box_inertia(child_dim["mass"], child_dim["x"], child_dim["y"], child_dim["z"])
            in_elem = ET.SubElement(inert, "inertia")
            for k, v in child_inertia.items():
                in_elem.set(k, str(v))

            # Joint definition
            joint_type = joint.get("type", "revolute")
            joint_elem = ET.SubElement(robot, "joint")
            joint_elem.set("name", joint.get("name", "joint_0"))
            joint_elem.set("type", joint_type)

            parent = ET.SubElement(joint_elem, "parent")
            parent.set("link", parent_name)

            child = ET.SubElement(joint_elem, "child")
            child.set("link", child_name)

            origin = ET.SubElement(joint_elem, "origin")
            orig_data = joint.get("origin", {"x": 0.0, "y": 0.0, "z": 0.0})
            origin.set("xyz", f"{orig_data['x']} {orig_data['y']} {orig_data['z']}")
            origin.set("rpy", "0 0 0")

            axis = ET.SubElement(joint_elem, "axis")
            axis_data = joint.get("axis", [0.0, 0.0, 1.0])
            axis.set("xyz", f"{axis_data[0]} {axis_data[1]} {axis_data[2]}")

            # Fixed joints take no limit element in URDF
            if joint_type != "fixed":
                limit = ET.SubElement(joint_elem, "limit")
                limits = joint.get("limits", {"lower": -1.57, "upper": 1.57, "velocity": 2.0, "effort": 10.0})
                # A continuous joint spins freely: URDF forbids lower/upper bounds on it
                if joint_type != "continuous":
                    limit.set("lower", str(round(float(limits.get("lower", 0.0)), self.precision)))
                    limit.set("upper", str(round(float(limits.get("upper", 1.57)), self.precision)))
                limit.set("velocity", str(limits.get("velocity", 2.0)))
                limit.set("effort", str(limits.get("effort", 10.0)))

        # Write formatted XML
        tree = ET.ElementTree(robot)
        ET.indent(tree, space="  ")
        tree.write(output_path, encoding="utf-8", xml_declaration=True)

    def _write_mjcf(self, joints: List[Dict[str, Any]], output_path: Path,
                    dimensions: Optional[Dict[str, Dict[str, float]]] = None):
        """Write MJCF (MuJoCo) format file."""
        dims = self._determine_dimensions(joints, dimensions)
        base_dim = dims["base"]
        child_dim = dims["child"]

        mjcf = ET.Element("mujoco")
        mjcf.set("model", "mechvision_model")

        compiler = ET.SubElement(mjcf, "compiler")
        compiler.set("angle", "radian")
        compiler.set("inertiafromgeom", "true")

        option = ET.SubElement(mjcf, "option")
        option.set("integrator", "Euler")
        option.set("timestep", "0.002")

        worldbody = ET.SubElement(mjcf, "worldbody")

        # Ground plane for simulation
        floor = ET.SubElement(worldbody, "geom")
        floor.set("name", "floor")
        floor.set("type", "plane")
        floor.set("size", "2 2 0.1")
        floor.set("rgba", "0.1 0.15 0.25 1")

        # Base body
        base = ET.SubElement(worldbody, "body")
        base.set("name", "base_link")
        base.set("pos", f"0 0 {base_dim['z'] / 2}")

        geom = ET.SubElement(base, "geom")
        geom.set("type", "box")
        geom.set("size", f"{base_dim['x']/2} {base_dim['y']/2} {base_dim['z']/2}")
        geom.set("rgba", "0.20 0.25 0.33 1")
        geom.set("mass", str(base_dim["mass"]))

        # Child bodies
        for joint in joints:
            body = ET.SubElement(base, "body")
            body.set("name", joint.get("child", "link_1"))
            orig_data = joint.get("origin", {"x": 0.0, "y": 0.0, "z": 0.0})
            body.set("pos", f"{orig_data['x']} {orig_data['y']} {orig_data['z']}")

            joint_elem = ET.SubElement(body, "joint")
            joint_elem.set("name", joint.get("name", "joint_0"))
            j_type = joint.get("type", "revolute")
            mjcf_type = "hinge" if j_type in ["revolute", "hinge", "continuous"] else "slide"
            joint_elem.set("type", mjcf_type)
            axis_data = joint.get("axis", [0.0, 0.0, 1.0])
            joint_elem.set("axis", f"{axis_data[0]} {axis_data[1]} {axis_data[2]}")
            limits = joint.get("limits", {"lower": -1.57, "upper": 1.57})
            if j_type != "continuous":
                joint_elem.set("range", f"{limits.get('lower', 0.0)} {limits.get('upper', 1.57)}")

            geom_c = ET.SubElement(body, "geom")
            geom_c.set("type", "box")
            geom_c.set("size", f"{child_dim['x']/2} {child_dim['y']/2} {child_dim['z']/2}")
            geom_c.set("rgba", "0.38 0.45 0.95 1")
            geom_c.set("mass", str(child_dim["mass"]))

        tree = ET.ElementTree(mjcf)
        ET.indent(tree, space="  ")
        tree.write(output_path, encoding="utf-8", xml_declaration=True)


__all__ = ["URDFExporter"]
