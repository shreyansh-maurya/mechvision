import xml.etree.ElementTree as ET, pytest
from simulation import identify_components, explode, validate_model, to_urdf, to_mjcf, build_viewer_html

@pytest.mark.parametrize("h", ["laptop", "drawer", "bicycle", "door"])
def test_pipeline(h):
    m = identify_components([], None, h)
    assert m["source"] == "offline" and not validate_model(m)
    ex = explode(m["components"]); assert set(ex) == {c.id for c in m["components"]}
    u = ET.fromstring(to_urdf(m))
    assert len(u.findall("link")) == len(m["components"])
    names = {l.get("name") for l in u.findall("link")}
    for j in u.findall("joint"):
        assert j.find("parent").get("link") in names and j.find("child").get("link") in names
    ET.fromstring(to_mjcf(m)); assert "THREE" in build_viewer_html(m, ex)
    try:
        import mujoco; mujoco.MjModel.from_xml_string(to_mjcf(m))
    except ImportError: pass
