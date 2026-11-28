"""
MechVision 3D Model Visualizer
Interactive WebGL / Three.js 3D Kinematic Viewer for Streamlit
"""

import json
from typing import List, Dict, Any, Optional


def create_3d_viewer_html(
    joints: List[Dict[str, Any]],
    object_name: str = "Articulated Model",
    urdf_xml: str = "",
    geometry: Optional[Dict[str, Any]] = None
) -> str:
    """
    Generate a self-contained interactive 3D WebGL / Three.js viewer HTML string.

    Args:
        joints: List of extracted joint parameters
        object_name: Name of the detected object
        urdf_xml: Raw URDF XML string (optional)
        geometry: Per-video reconstruction from mechvision.reconstruct.analyze_frames().
            When present, the model is built from this video's own silhouette and
            colours instead of a category template.

    Returns:
        HTML string ready to render via streamlit.components.v1.html
    """
    # Prepare serializable joint data
    sanitized_joints = []
    for j in joints:
        axis = j.get("axis", [0.0, 0.0, 1.0])
        if isinstance(axis, (list, tuple)):
            axis_list = [float(x) for x in axis]
        else:
            axis_list = [0.0, 0.0, 1.0]

        origin = j.get("origin", {"x": 0.0, "y": 0.0, "z": 0.0})
        origin_dict = {
            "x": float(origin.get("x", 0.0)),
            "y": float(origin.get("y", 0.0)),
            "z": float(origin.get("z", 0.0)),
        }

        limits = j.get("limits", {"lower": -1.57, "upper": 1.57})
        limits_dict = {
            "lower": float(limits.get("lower", 0.0)),
            "upper": float(limits.get("upper", 1.57)),
            "velocity": float(limits.get("velocity", 2.0)),
            "effort": float(limits.get("effort", 10.0)),
        }

        sanitized_joints.append({
            "name": str(j.get("name", "joint_0")),
            "type": str(j.get("type", "revolute")),
            "parent": str(j.get("parent", "base_link")),
            "child": str(j.get("child", "link_1")),
            "axis": axis_list,
            "origin": origin_dict,
            "limits": limits_dict,
        })

    joints_json = json.dumps(sanitized_joints)
    safe_object_name = json.dumps(object_name)
    geometry_json = json.dumps(geometry or {})

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>MechVision 3D Kinematic Viewer</title>
  <style>
    * {{
      margin: 0;
      padding: 0;
      box-sizing: border-box;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }}
    body {{
      background: #090d16;
      color: #f8fafc;
      overflow: hidden;
      width: 100vw;
      height: 100vh;
      user-select: none;
    }}
    #canvas-container {{
      width: 100%;
      height: 100%;
      position: absolute;
      top: 0;
      left: 0;
    }}

    /* Glassmorphic Overlays */
    .overlay-panel {{
      position: absolute;
      background: rgba(15, 23, 42, 0.78);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 12px;
      padding: 12px 18px;
      z-index: 10;
      box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45);
    }}

    /* Top Left Header */
    #top-left {{
      top: 16px;
      left: 16px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    .model-title {{
      font-size: 1.05rem;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 8px;
      background: linear-gradient(90deg, #93c5fd, #c084fc);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }}
    .status-badge {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 0.75rem;
      color: #94a3b8;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .status-dot {{
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #10b981;
      box-shadow: 0 0 8px #10b981;
      animation: pulse 2s infinite;
    }}
    @keyframes pulse {{
      0%, 100% {{ opacity: 1; }}
      50% {{ opacity: 0.4; }}
    }}

    /* Top Right Toolbar */
    #top-right {{
      top: 16px;
      right: 16px;
      display: flex;
      gap: 8px;
      padding: 8px;
    }}
    .btn {{
      background: rgba(30, 41, 59, 0.85);
      border: 1px solid rgba(255, 255, 255, 0.15);
      color: #e2e8f0;
      padding: 7px 13px;
      border-radius: 8px;
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 6px;
      transition: all 0.2s ease;
    }}
    .btn:hover {{
      background: rgba(99, 102, 241, 0.35);
      border-color: rgba(99, 102, 241, 0.6);
      color: #fff;
      transform: translateY(-1px);
    }}
    .btn.active {{
      background: linear-gradient(135deg, #6366f1, #8b5cf6);
      border-color: #a78bfa;
      color: white;
      box-shadow: 0 0 14px rgba(99, 102, 241, 0.5);
    }}

    /* Bottom Control HUD */
    #bottom-hud {{
      bottom: 20px;
      left: 50%;
      transform: translateX(-50%);
      width: min(640px, 92%);
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    .hud-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.85rem;
    }}
    .joint-name {{
      font-weight: 700;
      color: #e2e8f0;
      display: flex;
      align-items: center;
      gap: 6px;
    }}
    .joint-readout {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      color: #38bdf8;
      font-weight: 700;
      font-size: 0.95rem;
      background: rgba(56, 189, 248, 0.12);
      padding: 3px 8px;
      border-radius: 6px;
      border: 1px solid rgba(56, 189, 248, 0.25);
    }}
    .slider-row {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    .slider-bound {{
      font-size: 0.75rem;
      color: #64748b;
      font-family: monospace;
      min-width: 45px;
    }}
    .slider-bound.right {{
      text-align: right;
    }}
    input[type=range] {{
      flex: 1;
      height: 6px;
      border-radius: 4px;
      background: #334155;
      outline: none;
      -webkit-appearance: none;
      cursor: pointer;
    }}
    input[type=range]::-webkit-slider-thumb {{
      -webkit-appearance: none;
      width: 18px;
      height: 18px;
      border-radius: 50%;
      background: #818cf8;
      box-shadow: 0 0 10px #818cf8;
      border: 2px solid white;
      cursor: pointer;
      transition: transform 0.1s ease;
    }}
    input[type=range]::-webkit-slider-thumb:hover {{
      transform: scale(1.2);
    }}
    .telemetry-row {{
      display: flex;
      justify-content: space-between;
      font-size: 0.75rem;
      color: #94a3b8;
      padding-top: 6px;
      border-top: 1px solid rgba(255, 255, 255, 0.08);
    }}
    .telemetry-item {{
      display: flex;
      gap: 4px;
    }}
    .telemetry-label {{
      color: #64748b;
    }}

    /* Interaction Hint */
    #hint {{
      position: absolute;
      bottom: 16px;
      left: 16px;
      font-size: 0.72rem;
      color: #64748b;
      pointer-events: none;
    }}
  </style>
  <!-- Three.js + OrbitControls -->
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
  <div id="canvas-container"></div>

  <!-- Top Left: Title & Status -->
  <div id="top-left" class="overlay-panel">
    <div class="model-title">
      <span>🎯</span> <span id="title-text">MechVision 3D Model</span>
    </div>
    <div class="status-badge">
      <span class="status-dot"></span>
      <span>URDF Kinematic Twin</span>
    </div>
  </div>

  <!-- Top Right: Action Toolbar -->
  <div id="top-right" class="overlay-panel">
    <button id="btn-animate" class="btn" title="Toggle continuous articulation motion">
      <span id="anim-icon">▶</span> <span id="anim-text">Play Motion</span>
    </button>
    <button id="btn-reset" class="btn" title="Reset camera view">
      <span>🔄</span> <span>Reset View</span>
    </button>
    <button id="btn-grid" class="btn active" title="Toggle floor grid and coordinate axes">
      <span>📐</span> <span>Grid</span>
    </button>
    <button id="btn-wireframe" class="btn" title="Toggle wireframe mode">
      <span>✨</span> <span>Wireframe</span>
    </button>
  </div>

  <!-- Bottom: Joint Control HUD -->
  <div id="bottom-hud" class="overlay-panel">
    <div class="hud-header">
      <div class="joint-name">
        <span>🔧</span> <span id="joint-name-label">lid_hinge_joint</span>
      </div>
      <div id="joint-readout" class="joint-readout">0.0°</div>
    </div>
    <div class="slider-row">
      <span id="slider-min" class="slider-bound">0°</span>
      <input type="range" id="joint-slider" min="0" max="120" step="0.5" value="0">
      <span id="slider-max" class="slider-bound right">120°</span>
    </div>
    <div class="telemetry-row">
      <div class="telemetry-item"><span class="telemetry-label">Type:</span> <span id="tel-type">Revolute</span></div>
      <div class="telemetry-item"><span class="telemetry-label">Axis:</span> <span id="tel-axis">[1, 0, 0]</span></div>
      <div class="telemetry-item"><span class="telemetry-label">Parent:</span> <span id="tel-parent">base_link</span></div>
      <div class="telemetry-item"><span class="telemetry-label">Child:</span> <span id="tel-child">link_1</span></div>
    </div>
  </div>

  <div id="hint">🖱️ Left-drag: Orbit | Scroll: Zoom | Right-drag: Pan</div>

  <script>
    const joints = {joints_json};
    const objectName = {safe_object_name};
    const videoGeo = {geometry_json};

    // DOM Elements
    document.getElementById("title-text").textContent = objectName || "Articulated Model";
    const slider = document.getElementById("joint-slider");
    const readout = document.getElementById("joint-readout");
    const sliderMin = document.getElementById("slider-min");
    const sliderMax = document.getElementById("slider-max");
    const btnAnimate = document.getElementById("btn-animate");
    const animIcon = document.getElementById("anim-icon");
    const animText = document.getElementById("anim-text");
    const btnReset = document.getElementById("btn-reset");
    const btnGrid = document.getElementById("btn-grid");
    const btnWireframe = document.getElementById("btn-wireframe");
    const jointNameLabel = document.getElementById("joint-name-label");

    // Primary joint
    const primaryJoint = joints.length > 0 ? joints[0] : {{
      name: "hinge_joint",
      type: "revolute",
      axis: [1, 0, 0],
      origin: {{x: 0, y: 0.1, z: 0.015}},
      limits: {{lower: 0, upper: 2.094}},
      parent: "base_link",
      child: "display_lid"
    }};

    jointNameLabel.textContent = primaryJoint.name;
    document.getElementById("tel-type").textContent = primaryJoint.type;
    document.getElementById("tel-axis").textContent = `[${{primaryJoint.axis.join(', ')}}]`;
    document.getElementById("tel-parent").textContent = primaryJoint.parent;
    document.getElementById("tel-child").textContent = primaryJoint.child;

    const isPrismatic = primaryJoint.type.toLowerCase().includes("prismatic") || primaryJoint.type.toLowerCase().includes("slider");
    const isContinuous = primaryJoint.type.toLowerCase().includes("continuous");
    const lowerLimit = primaryJoint.limits.lower;
    const upperLimit = primaryJoint.limits.upper;

    if (isPrismatic) {{
      slider.min = (lowerLimit * 1000).toFixed(0);
      slider.max = (upperLimit * 1000).toFixed(0);
      slider.step = "1";
      slider.value = slider.min;
      sliderMin.textContent = `${{slider.min}} mm`;
      sliderMax.textContent = `${{slider.max}} mm`;
    }} else {{
      const minDeg = (lowerLimit * 180 / Math.PI).toFixed(0);
      const maxDeg = (upperLimit * 180 / Math.PI).toFixed(0);
      slider.min = minDeg;
      slider.max = maxDeg;
      slider.step = "0.5";
      slider.value = minDeg;
      sliderMin.textContent = `${{minDeg}}°`;
      sliderMax.textContent = `${{maxDeg}}°`;
    }}

    // Setup Three.js Scene
    const container = document.getElementById("canvas-container");
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0a0f1d);
    scene.fog = new THREE.FogExp2(0x0a0f1d, 0.4);

    const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.01, 100);
    camera.position.set(0.42, 0.35, 0.48);

    const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;
    container.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.target.set(0, 0.05, 0);
    controls.maxPolarAngle = Math.PI / 2 + 0.05; // Don't go far below ground
    controls.minDistance = 0.1;
    controls.maxDistance = 3.0;

    // Lights
    const ambientLight = new THREE.AmbientLight(0xdbeafe, 0.7);
    scene.add(ambientLight);

    const mainLight = new THREE.DirectionalLight(0xffffff, 1.4);
    mainLight.position.set(1.5, 2.5, 1.8);
    mainLight.castShadow = true;
    mainLight.shadow.mapSize.width = 2048;
    mainLight.shadow.mapSize.height = 2048;
    mainLight.shadow.bias = -0.0005;
    scene.add(mainLight);

    const fillLight = new THREE.DirectionalLight(0x818cf8, 0.8);
    fillLight.position.set(-1.8, 1.2, -1.0);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.5);
    rimLight.position.set(0, -1.0, -2.0);
    scene.add(rimLight);

    // Floor Grid & Shadow receiver
    const gridHelper = new THREE.GridHelper(2.0, 30, 0x6366f1, 0x1e293b);
    gridHelper.position.y = -0.001;
    scene.add(gridHelper);

    const axesHelper = new THREE.AxesHelper(0.12);
    axesHelper.position.set(-0.25, 0.001, -0.25);
    scene.add(axesHelper);

    const floorPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(10, 10),
      new THREE.ShadowMaterial({{ opacity: 0.35 }})
    );
    floorPlane.rotation.x = -Math.PI / 2;
    floorPlane.receiveShadow = true;
    scene.add(floorPlane);

    // Detect model category
    const nameLower = (objectName + " " + primaryJoint.name + " " + primaryJoint.child).toLowerCase();
    const isLaptop = nameLower.includes("lid") || nameLower.includes("laptop") || nameLower.includes("macbook") || nameLower.includes("display");
    const isDrawer = nameLower.includes("drawer") || nameLower.includes("cabinet") || nameLower.includes("slide");
    const isDoor = nameLower.includes("door") || nameLower.includes("microwave") || nameLower.includes("fridge");
    const isRotary = nameLower.includes("rotor") || nameLower.includes("rotat") || nameLower.includes("spin") || nameLower.includes("wheel") || nameLower.includes("fan") || nameLower.includes("knob") || nameLower.includes("turntable");

    // Kinematic Hierarchy
    const rootGroup = new THREE.Group();
    scene.add(rootGroup);

    let baseMesh, childMesh, hingePinMesh;
    const jointPivotGroup = new THREE.Group();
    const childGroup = new THREE.Group();

    // Materials
    const chassisMat = new THREE.MeshStandardMaterial({{
      color: 0x334155,
      metalness: 0.8,
      roughness: 0.25,
      name: "chassis"
    }});

    const accentMat = new THREE.MeshStandardMaterial({{
      color: 0x475569,
      metalness: 0.85,
      roughness: 0.2,
      name: "accent"
    }});

    const displayMat = new THREE.MeshStandardMaterial({{
      color: 0x0f172a,
      metalness: 0.9,
      roughness: 0.1,
      emissive: 0x0f244a,
      emissiveIntensity: 0.35,
      name: "screen"
    }});

    const hingeMat = new THREE.MeshStandardMaterial({{
      color: 0xf59e0b,
      metalness: 0.95,
      roughness: 0.15,
      name: "hinge"
    }});

    const keyboardMat = new THREE.MeshStandardMaterial({{
      color: 0x1e293b,
      roughness: 0.8,
      name: "keyboard"
    }});

    // Build Model Geometries
    // --- Per-video reconstruction: this object's own silhouette ---
    const geoReady = !!(videoGeo && videoGeo.ok && videoGeo.static_polygon && videoGeo.static_polygon.length >= 3);
    const GEO_UNIT = (videoGeo && videoGeo.unit_scale) ? videoGeo.unit_scale : 0.3;
    let MV_DEFAULT_VIEW = null;

    function extrudePolygon(points, depth, colorHex) {{
      const shape = new THREE.Shape();
      points.forEach((p, i) => {{
        const x = p[0] * GEO_UNIT, y = p[1] * GEO_UNIT;
        if (i === 0) shape.moveTo(x, y); else shape.lineTo(x, y);
      }});
      shape.closePath();
      const geom = new THREE.ExtrudeGeometry(shape, {{
        depth: depth,
        bevelEnabled: true,
        bevelSize: depth * 0.06,
        bevelThickness: depth * 0.06,
        bevelSegments: 1,
        curveSegments: 1,
        steps: 1
      }});
      geom.translate(0, 0, -depth / 2);
      geom.computeVertexNormals();
      const mat = new THREE.MeshStandardMaterial({{
        color: new THREE.Color(colorHex || "#94a3b8"),
        metalness: 0.25,
        roughness: 0.65,
        side: THREE.DoubleSide
      }});
      const mesh = new THREE.Mesh(geom, mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      return mesh;
    }}

    if (geoReady) {{
      // --- Reconstruction: silhouette measured from the uploaded video ---
      const depth = videoGeo.thickness || 0.02;
      baseMesh = extrudePolygon(videoGeo.static_polygon, depth, videoGeo.static_color);
      rootGroup.add(baseMesh);

      const pivot = videoGeo.pivot || [0.5, 0.5];
      const px = pivot[0] * GEO_UNIT, py = pivot[1] * GEO_UNIT;
      jointPivotGroup.position.set(px, py, 0);
      rootGroup.add(jointPivotGroup);

      hingePinMesh = new THREE.Mesh(new THREE.SphereGeometry(Math.max(0.004, depth * 0.3), 16, 16), hingeMat);
      jointPivotGroup.add(hingePinMesh);

      if (videoGeo.moving_polygon && videoGeo.moving_polygon.length >= 3) {{
        childMesh = extrudePolygon(videoGeo.moving_polygon, depth * 0.92, videoGeo.moving_color);
        childMesh.position.set(-px, -py, depth * 0.03);
      }} else {{
        childMesh = new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.012, 0.012), accentMat);
      }}
      childGroup.add(childMesh);
      jointPivotGroup.add(childGroup);

      // Centre the reconstruction on the origin and rest it on the floor grid
      const modelBounds = new THREE.Box3().setFromObject(rootGroup);
      if (isFinite(modelBounds.min.y)) {{
        rootGroup.position.x -= (modelBounds.min.x + modelBounds.max.x) / 2;
        rootGroup.position.z -= (modelBounds.min.z + modelBounds.max.z) / 2;
        rootGroup.position.y -= modelBounds.min.y;
      }}

      // Frame the camera on the object that was actually reconstructed
      const modelHeight = Math.max(0.05, modelBounds.max.y - modelBounds.min.y);
      const modelWidth = Math.max(0.06, modelBounds.max.x - modelBounds.min.x);
      const modelSpan = Math.max(modelWidth, modelHeight, 0.06);
      const viewDistance = modelSpan * 1.8;
      const viewTarget = new THREE.Vector3(0, modelHeight * 0.45, 0);
      camera.position.set(viewDistance * 0.45, modelHeight * 0.75 + modelSpan * 0.2, viewDistance);
      controls.target.copy(viewTarget);
      controls.minDistance = modelSpan * 0.4;
      controls.maxDistance = modelSpan * 6.0;
      controls.update();
      MV_DEFAULT_VIEW = {{ pos: camera.position.clone(), target: viewTarget.clone() }};

    }} else if (isLaptop) {{
      // --- Laptop Base ---
      const baseW = 0.31, baseD = 0.215, baseH = 0.012;
      const baseGeom = new THREE.BoxGeometry(baseW, baseH, baseD);
      baseMesh = new THREE.Mesh(baseGeom, chassisMat);
      baseMesh.position.set(0, baseH / 2, 0);
      baseMesh.castShadow = true;
      baseMesh.receiveShadow = true;
      rootGroup.add(baseMesh);

      // Keyboard & Trackpad indent
      const kbGeom = new THREE.PlaneGeometry(baseW * 0.85, baseD * 0.45);
      const kbMesh = new THREE.Mesh(kbGeom, keyboardMat);
      kbMesh.rotation.x = -Math.PI / 2;
      kbMesh.position.set(0, baseH + 0.0002, -baseD * 0.12);
      baseMesh.add(kbMesh);

      const tpGeom = new THREE.PlaneGeometry(baseW * 0.35, baseD * 0.3);
      const tpMesh = new THREE.Mesh(tpGeom, accentMat);
      tpMesh.rotation.x = -Math.PI / 2;
      tpMesh.position.set(0, baseH + 0.0002, baseD * 0.28);
      baseMesh.add(tpMesh);

      // Joint Pivot at back edge
      const hingeY = baseH;
      const hingeZ = -baseD / 2;
      jointPivotGroup.position.set(0, hingeY, hingeZ);
      rootGroup.add(jointPivotGroup);

      // Hinge Cylinder along X
      const hingeGeom = new THREE.CylinderGeometry(0.0045, 0.0045, baseW * 0.7, 24);
      hingeGeom.rotateZ(Math.PI / 2);
      hingePinMesh = new THREE.Mesh(hingeGeom, hingeMat);
      jointPivotGroup.add(hingePinMesh);

      // Display Lid attached to Joint
      const lidW = baseW, lidD = baseD, lidH = 0.007;
      const lidGeom = new THREE.BoxGeometry(lidW, lidH, lidD);
      childMesh = new THREE.Mesh(lidGeom, chassisMat);
      childMesh.castShadow = true;
      // Position lid so its hinge edge sits at origin of pivot
      childMesh.position.set(0, lidH / 2, lidD / 2);

      // Screen glass
      const screenGeom = new THREE.PlaneGeometry(lidW * 0.92, lidD * 0.88);
      const screenMesh = new THREE.Mesh(screenGeom, displayMat);
      screenMesh.rotation.x = Math.PI / 2;
      screenMesh.position.set(0, -lidH / 2 - 0.0002, 0);
      childMesh.add(screenMesh);

      childGroup.add(childMesh);
      jointPivotGroup.add(childGroup);

    }} else if (isDrawer) {{
      // --- Cabinet Shell ---
      const cabW = 0.32, cabH = 0.35, cabD = 0.36;
      const cabGeom = new THREE.BoxGeometry(cabW, cabH, cabD);
      baseMesh = new THREE.Mesh(cabGeom, chassisMat);
      baseMesh.position.set(0, cabH / 2, 0);
      baseMesh.castShadow = true;
      baseMesh.receiveShadow = true;
      rootGroup.add(baseMesh);

      // Drawer Joint Pivot
      jointPivotGroup.position.set(0, cabH * 0.6, 0);
      rootGroup.add(jointPivotGroup);

      // Sliding Drawer
      const drwW = cabW * 0.9, drwH = cabH * 0.35, drwD = cabD * 0.92;
      const drwGeom = new THREE.BoxGeometry(drwW, drwH, drwD);
      childMesh = new THREE.Mesh(drwGeom, accentMat);
      childMesh.castShadow = true;
      childGroup.add(childMesh);

      // Drawer Handle
      const hdlGeom = new THREE.BoxGeometry(drwW * 0.35, 0.015, 0.02);
      const hdlMesh = new THREE.Mesh(hdlGeom, hingeMat);
      hdlMesh.position.set(0, 0, drwD / 2 + 0.01);
      childMesh.add(hdlMesh);

      jointPivotGroup.add(childGroup);

    }} else if (isDoor) {{
      // --- Door Frame ---
      const frW = 0.35, frH = 0.40, frD = 0.28;
      const frGeom = new THREE.BoxGeometry(frW, frH, frD);
      baseMesh = new THREE.Mesh(frGeom, chassisMat);
      baseMesh.position.set(0, frH / 2, 0);
      baseMesh.castShadow = true;
      rootGroup.add(baseMesh);

      // Door Hinge on side
      jointPivotGroup.position.set(frW / 2, frH / 2, frD / 2);
      rootGroup.add(jointPivotGroup);

      // Hinge Pin along Y
      const hingeGeom = new THREE.CylinderGeometry(0.005, 0.005, frH * 0.8, 16);
      hingePinMesh = new THREE.Mesh(hingeGeom, hingeMat);
      jointPivotGroup.add(hingePinMesh);

      // Door leaf
      const doorW = frW, doorH = frH * 0.95, doorD = 0.015;
      const doorGeom = new THREE.BoxGeometry(doorW, doorH, doorD);
      childMesh = new THREE.Mesh(doorGeom, accentMat);
      childMesh.position.set(-doorW / 2, 0, 0);
      childMesh.castShadow = true;
      childGroup.add(childMesh);
      jointPivotGroup.add(childGroup);

    }} else if (isRotary) {{
      // --- Rotation Model: pedestal + spinning rotor (continuous joint) ---
      const pedW = 0.11, pedH = 0.05, pedD = 0.11;
      baseMesh = new THREE.Mesh(new THREE.BoxGeometry(pedW, pedH, pedD), chassisMat);
      baseMesh.position.set(0, pedH / 2, 0);
      baseMesh.castShadow = true;
      baseMesh.receiveShadow = true;
      rootGroup.add(baseMesh);

      // Support column carrying the rotor axle
      const colH = 0.14;
      const colMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.016, colH, 20), accentMat);
      colMesh.position.set(0, pedH + colH / 2, 0);
      colMesh.castShadow = true;
      rootGroup.add(colMesh);

      // Pivot sits on top of the column; axle points along the joint axis
      jointPivotGroup.position.set(0, pedH + colH, 0);
      rootGroup.add(jointPivotGroup);

      // Axle hub (cylinder aligned with Z so the rotor disc faces the camera)
      const axleGeom = new THREE.CylinderGeometry(0.012, 0.012, 0.045, 24);
      axleGeom.rotateX(Math.PI / 2);
      hingePinMesh = new THREE.Mesh(axleGeom, hingeMat);
      jointPivotGroup.add(hingePinMesh);

      // Rotor disc + blades spin as one rigid body about the axle
      const hubGeom = new THREE.CylinderGeometry(0.032, 0.032, 0.018, 28);
      hubGeom.rotateX(Math.PI / 2);
      const hubMesh = new THREE.Mesh(hubGeom, accentMat);
      hubMesh.castShadow = true;
      childGroup.add(hubMesh);

      for (let blade = 0; blade < 4; blade++) {{
        const ang = blade * Math.PI / 2;
        const bladeGeom = new THREE.BoxGeometry(0.055, 0.105, 0.006);
        const bladeMesh = new THREE.Mesh(bladeGeom, chassisMat);
        bladeMesh.position.set(Math.sin(ang) * 0.085, Math.cos(ang) * 0.085, 0.004);
        bladeMesh.rotation.z = -ang;
        bladeMesh.castShadow = true;
        childGroup.add(bladeMesh);
      }}

      // Tip marker so the rotation is easy to read
      const tipMesh = new THREE.Mesh(new THREE.SphereGeometry(0.014, 16, 16), hingeMat);
      tipMesh.position.set(0, 0.135, 0.008);
      childGroup.add(tipMesh);

      jointPivotGroup.add(childGroup);

    }} else {{
      // --- Generic Robot Articulation ---
      const bW = 0.22, bH = 0.06, bD = 0.22;
      baseMesh = new THREE.Mesh(new THREE.BoxGeometry(bW, bH, bD), chassisMat);
      baseMesh.position.set(0, bH / 2, 0);
      baseMesh.castShadow = true;
      rootGroup.add(baseMesh);

      jointPivotGroup.position.set(0, bH, 0);
      rootGroup.add(jointPivotGroup);

      // Visible Hinge/Pivot
      hingePinMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.05, 32), hingeMat);
      jointPivotGroup.add(hingePinMesh);

      // Child Arm/Link
      const aW = 0.16, aH = 0.04, aD = 0.16;
      childMesh = new THREE.Mesh(new THREE.BoxGeometry(aW, aH, aD), accentMat);
      childMesh.position.set(0, aH / 2 + 0.025, 0);
      childMesh.castShadow = true;
      childGroup.add(childMesh);
      jointPivotGroup.add(childGroup);
    }}

    // Axis vector normalization
    const rawAxis = primaryJoint.axis;
    const jointAxisVec = new THREE.Vector3(rawAxis[0], rawAxis[1], rawAxis[2]).normalize();

    // Kinematic update function
    function setJointValue(val) {{
      if (isPrismatic) {{
        // val in mm
        const meters = val / 1000.0;
        childGroup.position.copy(jointAxisVec).multiplyScalar(meters);
        readout.textContent = `${{val.toFixed(1)}} mm`;
      }} else {{
        // val in degrees
        const rad = val * Math.PI / 180.0;
        childGroup.rotation.set(0, 0, 0);

        if (isLaptop) {{
          // Laptop hinge: standard open motion
          childGroup.rotateX(-rad);
        }} else if (isDoor) {{
          childGroup.rotateY(rad);
        }} else {{
          childGroup.rotateOnAxis(jointAxisVec, rad);
        }}
        readout.textContent = `${{val.toFixed(1)}}° (${{rad.toFixed(2)}} rad)`;
      }}
    }}

    // Slider listener
    slider.addEventListener("input", (e) => {{
      isAnimating = false;
      btnAnimate.classList.remove("active");
      animIcon.textContent = "▶";
      animText.textContent = "Play Motion";
      setJointValue(parseFloat(e.target.value));
    }});

    // Animation state
    let isAnimating = false;
    let animClock = new THREE.Clock();

    btnAnimate.addEventListener("click", () => {{
      isAnimating = !isAnimating;
      if (isAnimating) {{
        btnAnimate.classList.add("active");
        animIcon.textContent = "⏸";
        animText.textContent = "Pause";
        animClock.start();
      }} else {{
        btnAnimate.classList.remove("active");
        animIcon.textContent = "▶";
        animText.textContent = "Play Motion";
      }}
    }});

    // Reset View
    btnReset.addEventListener("click", () => {{
      controls.reset();
      if (MV_DEFAULT_VIEW) {{
        camera.position.copy(MV_DEFAULT_VIEW.pos);
        controls.target.copy(MV_DEFAULT_VIEW.target);
      }} else {{
        camera.position.set(0.42, 0.35, 0.48);
        controls.target.set(0, 0.05, 0);
      }}
      controls.update();
    }});

    // Toggle Grid
    let gridVisible = true;
    btnGrid.addEventListener("click", () => {{
      gridVisible = !gridVisible;
      gridHelper.visible = gridVisible;
      axesHelper.visible = gridVisible;
      btnGrid.classList.toggle("active", gridVisible);
    }});

    // Toggle Wireframe
    let wireframeMode = false;
    btnWireframe.addEventListener("click", () => {{
      wireframeMode = !wireframeMode;
      scene.traverse((obj) => {{
        if (obj.isMesh && obj.material && obj.material !== floorPlane.material) {{
          obj.material.wireframe = wireframeMode;
        }}
      }});
      btnWireframe.classList.toggle("active", wireframeMode);
    }});

    // Initial joint position: open slightly (30 deg or 20mm) to show articulation right away
    const initialVal = isPrismatic ? Math.min(25, parseFloat(slider.max)) : Math.min(45, parseFloat(slider.max));
    slider.value = initialVal;
    setJointValue(initialVal);

    // A continuous (rotating) mechanism plays itself: the blades start spinning
    // as soon as the model opens, and Play/Pause still works on top of it.
    if (isContinuous) {{
      isAnimating = true;
      btnAnimate.classList.add("active");
      animIcon.textContent = "⏸";
      animText.textContent = "Pause";
      animClock.start();
    }}

    // Render & Animation Loop
    function animate() {{
      requestAnimationFrame(animate);

      if (isAnimating) {{
        const time = animClock.getElapsedTime();
        if (isContinuous) {{
          // Unbounded spin: run the angle past 360° and wrap for the readout
          const minVal = parseFloat(slider.min);
          const maxVal = parseFloat(slider.max);
          const span = maxVal - minVal;
          const curVal = minVal + ((time * 220) % span);
          slider.value = curVal;
          setJointValue(curVal);
        }} else {{
          const progress = (Math.sin(time * 1.8) + 1.0) / 2.0; // 0.0 to 1.0
          const minVal = parseFloat(slider.min);
          const maxVal = parseFloat(slider.max);
          const curVal = minVal + (maxVal - minVal) * progress;
          slider.value = curVal;
          setJointValue(curVal);
        }}
      }}

      controls.update();
      renderer.render(scene, camera);
    }}

    // Window resize handler
    window.addEventListener("resize", () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});

    animate();
  </script>
</body>
</html>
"""
    return html


__all__ = ["create_3d_viewer_html"]
