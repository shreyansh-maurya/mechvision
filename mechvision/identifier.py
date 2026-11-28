"""Component identification: Gemini (strict JSON) with offline fallback."""
import json, re, os
from .schema import Component, Joint, EVIDENCE, JOINTS

PROMPT = """You are a mechanical engineer. From these video frames identify the main object and its
VISIBLE components. Never invent parts; mark unsure parts evidence="uncertain", hidden internals
evidence="inferred". Return ONLY JSON:
{"object":str,"components":[{"id":str,"name":str,"category":str,"pos":[x,y,z],"size":[x,y,z],
"purpose":str,"principle":str,"mechanism":str,"connections":[ids],"material":str,"movement":str,
"significance":str,"confidence":0-1,"evidence":"observed|inferred|uncertain"}],
"joints":[{"name":str,"type":"revolute|prismatic|fixed|continuous","parent":id,"child":id,
"axis":[x,y,z],"origin":[x,y,z],"limits":[lo,hi],"initial":0}]}
pos/size in approximate metres, object centred at origin, z up. Hint: %s"""

def _c(i, n, cat, pos, size, purpose, conn=(), mv="static", mat="unknown", ev="inferred", conf=.4):
    return Component(i, n, cat, pos, size, purpose, "Approximate template description; not verified from video.",
                     "See joints." if mv != "static" else "Rigid attachment.", list(conn), mat, mv,
                     "Part of the typical " + cat + " assembly.", conf, ev)

def _fallback(hint):
    h = (hint or "").lower()
    if any(w in h for w in ("laptop", "macbook", "notebook")):
        cs = [_c("base", "Chassis", "structure", [0, 0, .01], [.34, .23, .02], "Houses keyboard and electronics", ["hinge"]),
              _c("hinge", "Hinge", "joint", [0, -.115, .03], [.3, .02, .02], "Allows display rotation", ["base", "display"], "rotates about X"),
              _c("display", "Display Lid", "panel", [0, -.115, .13], [.34, .01, .21], "Shows output", ["hinge"], "rotates")]
        js = [Joint("hinge_joint", "revolute", "base", "display", [1, 0, 0], [0, -.115, .03], [0, 2.0], 0)]
        return "Laptop", cs, js
    if "drawer" in h or "cabinet" in h:
        cs = [_c("cabinet", "Cabinet", "structure", [0, 0, 0], [.5, .4, .4], "Holds drawer", ["rail"]),
              _c("rail", "Drawer Rails", "guide", [0, 0, -.05], [.02, .38, .02], "Guides sliding", ["cabinet", "drawer"], "static"),
              _c("drawer", "Drawer", "slider", [0, .02, 0], [.44, .34, .15], "Stores items", ["rail"], "slides along Y")]
        js = [Joint("drawer_slide", "prismatic", "cabinet", "drawer", [0, 1, 0], [0, .02, 0], [0, .3], 0)]
        return "Drawer", cs, js
    if "bicycle" in h or "bike" in h:
        cs = [_c("frame", "Frame", "structure", [0, 0, .5], [1, .05, .5], "Main structure", ["rwheel", "fwheel", "crank"]),
              _c("rwheel", "Rear Wheel", "wheel", [-.5, 0, .35], [.7, .04, .7], "Drives bike", ["frame"], "spins about Y"),
              _c("fwheel", "Front Wheel", "wheel", [.5, 0, .35], [.7, .04, .7], "Steering/rolling", ["frame"], "spins about Y"),
              _c("crank", "Crank", "linkage", [0, 0, .3], [.17, .05, .03], "Transfers pedal force", ["frame", "pedal"], "spins about Y"),
              _c("pedal", "Pedal", "linkage", [0, .06, .3], [.1, .08, .02], "Rider input", ["crank"], "orbits with crank")]
        js = [Joint("rw", "continuous", "frame", "rwheel", [0, 1, 0], [-.5, 0, .35]),
              Joint("fw", "continuous", "frame", "fwheel", [0, 1, 0], [.5, 0, .35]),
              Joint("cr", "continuous", "frame", "crank", [0, 1, 0], [0, 0, .3]),
              Joint("pd", "fixed", "crank", "pedal")]
        return "Bicycle", cs, js
    cs = [_c("body", "Enclosure Body", "structure", [0, 0, 0], [.4, .3, .3], "Main housing", ["door"]),
          _c("door", "Door / Lid", "panel", [.2, 0, 0], [.02, .28, .28], "Opens for access", ["body", "hinge"], "rotates about Z"),
          _c("hinge", "Hinge", "joint", [.2, -.15, 0], [.03, .02, .28], "Provides rotation", ["body", "door"])]
    js = [Joint("door_hinge", "revolute", "body", "door", [0, 0, 1], [.2, -.15, 0], [0, 1.57], 0)]
    return "Mechanical Enclosure Door", cs, js

def _parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    d = json.loads(m.group(0))
    cs, seen = [], set()
    for c in d.get("components", []):
        cid = str(c.get("id") or c.get("name", "")).strip().lower().replace(" ", "_")
        if not cid or cid in seen:
            continue                          # dedupe
        seen.add(cid)
        ev = c.get("evidence") if c.get("evidence") in EVIDENCE else "uncertain"
        cs.append(Component(cid, c.get("name", cid), c.get("category", "part"),
            [float(v) for v in (c.get("pos") or [0, 0, 0])[:3]], [max(.01, float(v)) for v in (c.get("size") or [.1] * 3)[:3]],
            c.get("purpose", ""), c.get("principle", ""), c.get("mechanism", ""), c.get("connections", []),
            c.get("material", "unknown"), c.get("movement", "static"), c.get("significance", ""),
            min(1, max(0, float(c.get("confidence", .5)))), ev))
    js = [Joint(j["name"], j["type"], j["parent"], j["child"], j.get("axis", [0, 0, 1]),
                j.get("origin"), j.get("limits"), float(j.get("initial", 0)))
          for j in d.get("joints", []) if j.get("type") in JOINTS]
    return d.get("object", "Unknown object"), cs, js

def identify_components(frames, api_key=None, hint="", model_name="gemini-2.0-flash"):
    """frames: list of RGB/BGR numpy arrays or JPEG bytes. Never raises; falls back offline."""
    err = ""
    if api_key and frames:
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            parts = [PROMPT % (hint or "none")]
            for f in frames[:8]:
                if isinstance(f, (str, os.PathLike)):
                    f = open(f, "rb").read()          # frame file paths from app.py
                elif not isinstance(f, (bytes, bytearray)):
                    import cv2
                    f = cv2.imencode(".jpg", f)[1].tobytes()
                parts.append({"mime_type": "image/jpeg", "data": bytes(f)})
            r = genai.GenerativeModel(model_name).generate_content(parts)
            obj, cs, js = _parse(r.text)
            if cs:
                return {"object": obj, "components": cs, "joints": js, "approximate": True, "source": "gemini"}
            err = "Gemini returned no components"
        except Exception as e:
            err = f"Gemini unavailable ({type(e).__name__}); using offline template"
    else:
        err = "No API key or frames; using offline template"
    obj, cs, js = _fallback(hint)
    return {"object": obj, "components": cs, "joints": js, "approximate": True, "source": "offline", "warning": err}
