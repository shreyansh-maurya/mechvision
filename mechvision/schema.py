from dataclasses import dataclass, field, asdict
EVIDENCE = ("observed", "inferred", "uncertain")
JOINTS = ("revolute", "prismatic", "fixed", "continuous")

@dataclass
class Component:
    id: str
    name: str
    category: str = "part"
    pos: list = field(default_factory=lambda: [0, 0, 0])   # centre, metres (approx)
    size: list = field(default_factory=lambda: [.1, .1, .1])
    purpose: str = ""
    principle: str = ""
    mechanism: str = ""
    connections: list = field(default_factory=list)
    material: str = "unknown"
    movement: str = "static"
    significance: str = ""
    confidence: float = 0.5
    evidence: str = "uncertain"   # observed | inferred | uncertain

@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    axis: list = field(default_factory=lambda: [0, 0, 1])
    origin: list = None            # world pivot; defaults to child pos
    limits: list = None            # [lo, hi] rad (revolute) or m (prismatic)
    initial: float = 0.0

def to_dict(model):
    return {"object": model["object"], "approximate": model.get("approximate", True),
            "source": model.get("source", ""),
            "components": [asdict(c) for c in model["components"]],
            "joints": [asdict(j) for j in model["joints"]]}
