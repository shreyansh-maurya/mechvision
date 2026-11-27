"""
URDF Exporter - Generate URDF and MJCF files from joint data
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Any, Optional


class URDFExporter:
    """
    Exports joint data to URDF and MJCF formats.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.precision = self.config.get("precision", 4)

    def export(self, joints: List[Dict[str, Any]], output_dir: Path) -> Path:
        """
        Export joints to URDF and MJCF formats.

        Args:
            joints: List of fitted joint parameters
            output_dir: Output directory

        Returns:
            Path to exported URDF file
        """
        output_dir = Path(output_dir)
        model_dir = output_dir / "model"
        model_dir.mkdir(parents=True, exist_ok=True)

        # Generate URDF
        urdf_path = model_dir / "model.urdf"
        self._write_urdf(joints, urdf_path)

        # Generate MJCF
        mjcf_path = model_dir / "model.xml"
        self._write_mjcf(joints, mjcf_path)

        return urdf_path

    def _write_urdf(self, joints: List[Dict[str, Any]], output_path: Path):
        """Write URDF format file."""
        # Create robot element
        robot = ET.Element("robot")
        robot.set("name", "mechvision_model")

        # Add base link
        base_link = ET.SubElement(robot, "link")
        base_link.set("name", "base_link")

        # Visual
        visual = ET.SubElement(base_link, "visual")
        geometry = ET.SubElement(visual, "geometry")
        box = ET.SubElement(geometry, "box")
        box.set("size", "0.1 0.1 0.1")

        # Collision
        collision = ET.SubElement(base_link, "collision")
        geometry_c = ET.SubElement(collision, "geometry")
        box_c = ET.SubElement(geometry_c, "box")
        box_c.set("size", "0.1 0.1 0.1")

        # Inertial
        inertial = ET.SubElement(base_link, "inertial")
        mass = ET.SubElement(inertial, "mass")
        mass.set("value", "1.0")
        inertia = ET.SubElement(inertial, "inertia")
        inertia.set("ixx", "0.001")
        inertia.set("ixy", "0")
        inertia.set("ixz", "0")
        inertia.set("iyy", "0.001")
        inertia.set("iyz", "0")
        inertia.set("izz", "0.001")

        # Add joints and links
        for joint in joints:
            link = ET.SubElement(robot, "link")
            link.set("name", joint["child"])

            # Visual
            visual = ET.SubElement(link, "visual")
            geometry = ET.SubElement(visual, "geometry")
            box = ET.SubElement(geometry, "box")
            box.set("size", "0.05 0.05 0.05")

            # Collision
            collision = ET.SubElement(link, "collision")
            geometry_c = ET.SubElement(collision, "geometry")
            box_c = ET.SubElement(geometry_c, "box")
            box_c.set("size", "0.05 0.05 0.05")

            # Inertial
            inertial = ET.SubElement(link, "inertial")
            mass = ET.SubElement(inertial, "mass")
            mass.set("value", "0.5")

            # Joint
            joint_elem = ET.SubElement(robot, "joint")
            joint_elem.set("name", joint["name"])
            joint_elem.set("type", joint["type"])

            parent = ET.SubElement(joint_elem, "parent")
            parent.set("link", joint["parent"])

            child = ET.SubElement(joint_elem, "child")
            child.set("link", joint["child"])

            origin = ET.SubElement(joint_elem, "origin")
            origin.set("xyz", f"{joint['origin']['x']} {joint['origin']['y']} {joint['origin']['z']}")

            axis = ET.SubElement(joint_elem, "axis")
            axis.set("xyz", f"{joint['axis'][0]} {joint['axis'][1]} {joint['axis'][2]}")

            limit = ET.SubElement(joint_elem, "limit")
            limit.set("lower", str(joint["limits"]["lower"]))
            limit.set("upper", str(joint["limits"]["upper"]))
            limit.set("velocity", str(joint["limits"]["velocity"]))
            limit.set("effort", str(joint["limits"]["effort"]))

        # Write to file
        tree = ET.ElementTree(robot)
        ET.indent(tree, space="  ")
        tree.write(output_path, encoding="utf-8", xml_declaration=True)

    def _write_mjcf(self, joints: List[Dict[str, Any]], output_path: Path):
        """Write MJCF (MuJoCo) format file."""
        mjcf = ET.Element("mujoco")
        mjcf.set("model", "mechvision_model")

        # Compiler
        compiler = ET.SubElement(mjcf, "compiler")
        compiler.set("angle", "radian")
        compiler.set("inertiafromgeom", "true")

        # Option
        option = ET.SubElement(mjcf, "option")
        option.set("integrator", "Euler")

        # Worldbody
        worldbody = ET.SubElement(mjcf, "worldbody")

        # Base body
        base = ET.SubElement(worldbody, "body")
        base.set("name", "base_link")
        base.set("pos", "0 0 0")

        geom = ET.SubElement(base, "geom")
        geom.set("type", "box")
        geom.set("size", "0.05 0.05 0.05")
        geom.set("rgba", "0.5 0.5 0.5 1")

        # Add joint bodies
        for joint in joints:
            body = ET.SubElement(worldbody, "body")
            body.set("name", joint["child"])
            body.set("pos", f"{joint['origin']['x']} {joint['origin']['y']} {joint['origin']['z']}")

            joint_elem = ET.SubElement(body, "joint")
            joint_elem.set("name", joint["name"])
            joint_elem.set("type", joint["type"])
            joint_elem.set("axis", f"{joint['axis'][0]} {joint['axis'][1]} {joint['axis'][2]}")
            joint_elem.set("range", f"{joint['limits']['lower']} {joint['limits']['upper']}")

            geom = ET.SubElement(body, "geom")
            geom.set("type", "box")
            geom.set("size", "0.03 0.03 0.03")
            geom.set("rgba", "0.7 0.3 0.3 1")

        # Write to file
        tree = ET.ElementTree(mjcf)
        ET.indent(tree, space="  ")
        tree.write(output_path, encoding="utf-8", xml_declaration=True)


__all__ = ["URDFExporter"]