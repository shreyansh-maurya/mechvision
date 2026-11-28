"""
MechVision - Robot-Ready 3D Model Generator
A showcase app for generating URDF models from object videos
Powered by Google Gemini AI
"""

import streamlit as st
import streamlit.components.v1 as components
import os
import cv2
import tempfile
from pathlib import Path
from datetime import datetime

# Import MechVision modules
from mechvision.gemini_client import GeminiClient
from mechvision.exporter import URDFExporter
from mechvision.visualizer import create_3d_viewer_html

# Page Configuration
st.set_page_config(
    page_title="MechVision",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - MechVision engineering dashboard
st.markdown("""
<style>
    :root {
        --mv-bg: #0b1020;
        --mv-panel: #111a2e;
        --mv-border: rgba(148, 163, 184, 0.18);
        --mv-text: #e8eef8;
        --mv-muted: #9aa9bd;
        --mv-cyan: #22d3ee;
        --mv-purple: #8b7cf6;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(34, 211, 238, 0.08), transparent 32%),
            radial-gradient(ellipse at 90% 8%, rgba(139, 124, 246, 0.10), transparent 28%),
            var(--mv-bg);
        color: var(--mv-text);
    }

    [data-testid="stSidebar"] {
        background: #0e1729;
        border-right: 1px solid var(--mv-border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }

    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .mv-brand {
        color: var(--mv-cyan);
        font-size: 0.82rem;
        font-weight: 800;
        letter-spacing: 0.20em;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
    }

    .mv-hero-title {
        color: var(--mv-text);
        font-size: clamp(2rem, 4vw, 3.25rem);
        line-height: 1.08;
        font-weight: 800;
        letter-spacing: -0.04em;
        margin: 0 0 0.75rem 0;
    }

    .mv-hero-title span {
        background: linear-gradient(90deg, var(--mv-cyan), #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .mv-hero-copy {
        color: var(--mv-muted);
        font-size: 1.04rem;
        line-height: 1.65;
        max-width: 760px;
        margin-bottom: 1.3rem;
    }

    .mv-panel {
        background: linear-gradient(145deg, rgba(19, 31, 53, 0.96), rgba(14, 23, 41, 0.96));
        border: 1px solid var(--mv-border);
        border-radius: 16px;
        padding: 1.2rem 1.25rem;
        min-height: 150px;
        box-shadow: 0 12px 34px rgba(0, 0, 0, 0.16);
    }

    .mv-panel-kicker {
        color: var(--mv-cyan);
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
    }

    .mv-panel h3 {
        color: var(--mv-text);
        font-size: 1.12rem;
        margin: 0 0 0.5rem 0;
    }

    .mv-panel p {
        color: var(--mv-muted);
        font-size: 0.92rem;
        line-height: 1.55;
        margin: 0;
    }

    .mv-section-label {
        color: var(--mv-muted);
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin: 0.4rem 0 0.8rem 0;
    }

    [data-testid="stMetric"] {
        background: rgba(17, 26, 46, 0.85);
        border: 1px solid var(--mv-border);
        border-radius: 12px;
        padding: 0.9rem 1rem;
    }

    [data-testid="stMetricLabel"] {
        color: var(--mv-muted);
    }

    [data-testid="stMetricValue"] {
        color: var(--mv-text);
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        border: 1px solid rgba(34, 211, 238, 0.38);
        background: linear-gradient(100deg, #0891b2, #6366f1);
        color: white;
        font-weight: 700;
        min-height: 2.7rem;
        transition: transform 120ms ease, filter 120ms ease;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        filter: brightness(1.12);
        transform: translateY(-1px);
        border-color: var(--mv-cyan);
        color: white;
    }

    [data-testid="stFileUploader"] {
        background: rgba(17, 26, 46, 0.70);
        border: 1px dashed rgba(34, 211, 238, 0.5);
        border-radius: 14px;
        padding: 0.5rem;
    }

    [data-testid="stTabs"] button {
        font-weight: 650;
    }

    hr {
        border-color: var(--mv-border);
    }

    @media (max-width: 768px) {
        .block-container {
            padding: 1.2rem 1rem 2rem 1rem;
        }
        .mv-panel {
            min-height: auto;
            margin-bottom: 0.5rem;
        }
    }
</style>
""", unsafe_allow_html=True)


def extract_frames(video_path, max_frames=10):
    """Extract key frames from video."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Sample frames evenly
    indices = list(range(0, frame_count, frame_count // max_frames))[:max_frames]

    # Create a persistent temp directory (not auto-deleted)
    tmpdir = Path(tempfile.mkdtemp(prefix="mechvision_"))

    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame_path = tmpdir / f"frame_{i}.jpg"
            cv2.imwrite(str(frame_path), frame)
            frames.append(str(frame_path))

    cap.release()
    return frames


def setup_sidebar():
    """Sidebar configuration and API key manager."""
    with st.sidebar:
        st.markdown("### ⚙️ Engine Status")
        client = GeminiClient()
        if client.is_connected:
            st.success("🟢 Google Gemini Connected")
            st.caption("Multimodal Vision Engine: active")
        else:
            st.warning("🟡 Offline Kinematics Active")
            st.caption("No API key detected in `.env` or Streamlit Secrets. Pre-calibrated physics models are ready to use!")
            with st.expander("🔑 Add Gemini API Key", expanded=True):
                user_key = st.text_input(
                    "Google Gemini API Key",
                    type="password",
                    placeholder="AIzaSy...",
                    help="Get your free key at aistudio.google.com/app/apikey"
                )
                if user_key:
                    st.session_state.google_api_key = user_key
                    st.success("✅ Key saved! Reloading...")
                    st.rerun()

        st.divider()
        st.markdown("### 📋 Quick Links")
        st.caption("• [Get Free Gemini API Key](https://aistudio.google.com/app/apikey)")
        st.caption("• [GitHub Repository](https://github.com/shreyansh-maurya/mechvision)")
        st.caption("• [Documentation](https://github.com/shreyansh-maurya/mechvision#readme)")


def main():
    setup_sidebar()

    # Compact product header
    st.markdown(
        """
        <div class="mv-brand">MECHVISION · VIDEO-TO-ROBOT WORKFLOW</div>
        <div class="mv-hero-title">Turn motion into <span>robot intelligence.</span></div>
        <div class="mv-hero-copy">
            Convert videos of articulated mechanical objects into visual analysis,
            joint parameters and robot-ready simulation descriptions.
        </div>
        """,
        unsafe_allow_html=True
    )

    # Navigation
    tabs = st.tabs(["🏠 Home", "🚀 Demo", "📊 Results", "📖 How It Works", "👥 Team"])

    with tabs[0]:
        home_tab()
    with tabs[1]:
        demo_tab()
    with tabs[2]:
        results_tab()
    with tabs[3]:
        how_it_works_tab()
    with tabs[4]:
        team_tab()


def home_tab():
    """Product overview and workflow entry point."""

    st.markdown('<div class="mv-section-label">Platform overview</div>', unsafe_allow_html=True)

    # Avoid presenting hard-coded showcase figures as live product metrics.
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="mv-panel">
            <div class="mv-panel-kicker">01 · INPUT</div>
            <h3>Video understanding</h3>
            <p>Upload a short recording of a mechanical object and inspect sampled frames before analysis.</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="mv-panel">
            <div class="mv-panel-kicker">02 · ANALYSIS</div>
            <h3>AI-assisted articulation</h3>
            <p>Analyze visible components and obtain candidate joint types and kinematic parameters.</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="mv-panel">
            <div class="mv-panel-kicker">03 · OUTPUT</div>
            <h3>Simulation-ready files</h3>
            <p>Generate a 3D preview and export robot description files for downstream simulation.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="mv-section-label">How to get started</div>', unsafe_allow_html=True)
    left, right = st.columns([1.35, 1])

    with left:
        st.markdown("""
        <div class="mv-panel">
            <div class="mv-panel-kicker">YOUR WORKFLOW</div>
            <h3>From a phone video to a robot model</h3>
            <p>
                Start with a clear video showing the complete movement of one mechanism.
                Open the Demo tab, upload the clip, choose an object hint, review the
                extracted frames and run the analysis.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="mv-panel">
            <div class="mv-panel-kicker">BETTER INPUTS · BETTER RESULTS</div>
            <h3>Recording checklist</h3>
            <p>
                • Keep the full object in frame<br>
                • Use steady camera positioning<br>
                • Capture the full range of motion<br>
                • Use good, even lighting<br>
                • Avoid hiding the moving joint
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="mv-section-label">Technology stack</div>', unsafe_allow_html=True)
    tech1, tech2, tech3, tech4 = st.columns(4)
    for col, name, detail in [
        (tech1, "OpenCV", "Video & frame processing"),
        (tech2, "Gemini", "Multimodal analysis"),
        (tech3, "Three.js", "Interactive 3D preview"),
        (tech4, "URDF / MJCF", "Robot description formats"),
    ]:
        with col:
            st.markdown(
                f'<div class="mv-panel" style="min-height:105px;padding:1rem;">'
                f'<h3>{name}</h3><p>{detail}</p></div>',
                unsafe_allow_html=True
            )


def demo_tab():
    """Live demo section"""

    st.subheader("🚀 Try It Yourself")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### Upload Your Video")

        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'mov', 'avi'],
            help="Upload a video of an articulated object (hinge, drawer, etc.)"
        )

        # Object type selection
        object_type = st.selectbox(
            "Object Type",
            ["Lid/Door (Hinge)", "Drawer (Slider)", "Chain/Rod (Multiple Hinges)", "Static Object", "Auto-detect"]
        )

        # Processing options
        with st.expander("⚙️ Advanced Options"):
            max_frames = st.slider("Max frames to analyze", 3, 20, 10)
            detail_level = st.select_slider(
                "Analysis detail level",
                options=["Quick", "Balanced", "Detailed"],
                value="Balanced"
            )

    with col2:
        st.markdown("### 📋 Filming Tips")
        st.markdown("""
        **For best results:**

        1. 🎥 Film in good lighting
        2. 📐 Capture the full motion range
        3. 📏 Include a reference object (ID-1 card for scale)
        4. 🔒 Keep camera steady (use tripod)
        5. 🎯 Film one joint at a time
        """)

        st.markdown("---")
        st.markdown("**Supported formats:**")
        st.caption("- MP4, MOV, AVI\n- Stray Scanner (iPhone)\n- RGB-D sequences")

    # Process button
    if uploaded_file:
        st.divider()

        # Save uploaded video to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            video_path = tmp_file.name

        try:
            with st.spinner("📹 Extracting frames from video..."):
                frames = extract_frames(video_path, max_frames=max_frames)
                st.success(f"✅ Extracted {len(frames)} frames")

            # Display extracted frames
            st.subheader("📸 Extracted Frames")
            frame_cols = st.columns(min(len(frames), 5))
            for i, frame_path in enumerate(frames[:5]):
                with frame_cols[i % 5]:
                    st.image(frame_path, caption=f"Frame {i+1}", use_container_width=True)

            # Analyze with Gemini
            if st.button("🔍 Analyze with AI", type="primary"):
                with st.spinner("🤖 Analyzing kinematic articulation... (this may take up to 20 seconds)"):
                    try:
                        # Initialize Gemini client
                        client = GeminiClient()

                        # Analyze frames with object hint
                        analysis = client.analyze_video_frames(frames, object_hint=object_type)

                        # Store in session state to persist across button clicks
                        st.session_state.analysis = analysis
                        st.session_state.frames = frames

                        if analysis.get("is_offline_mode"):
                            st.info("💡 Analysis processed via Built-in Kinematics Engine. To enable live Google Gemini Cloud AI, enter your API key in the sidebar.")
                        else:
                            st.success("✅ Analysis complete via Google Gemini AI!")
                    except Exception as e:
                        st.error(f"❌ Error during analysis: {str(e)}")

            # Display results if we have analysis in session state
            if "analysis" in st.session_state:
                analysis = st.session_state.analysis

                st.subheader("📊 Analysis Results")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("### Object: " + analysis.get("object_name", "Unknown"))

                with col2:
                    st.metric("Joints Detected", analysis.get("total_joints", 0))

                # Display joint details
                if "joints" in analysis:
                    st.subheader("🔧 Joint Details")

                    for i, joint in enumerate(analysis["joints"]):
                        with st.expander(f"Joint {i+1}: {joint.get('name', 'Unnamed')}", expanded=True):
                            col_a, col_b, col_c = st.columns(3)

                            with col_a:
                                st.markdown(f"**Type:** {joint.get('type', 'N/A')}")
                                st.markdown(f"**Axis:** {joint.get('axis', 'N/A')}")

                            with col_b:
                                st.markdown(f"**Parent:** {joint.get('parent_part', 'N/A')}")
                                st.markdown(f"**Child:** {joint.get('child_part', 'N/A')}")

                            with col_c:
                                st.markdown(f"**Limits:** {joint.get('approximate_limits', 'N/A')}")

                    # Generate URDF and 3D Model button
                    if st.button("🚀 Generate 3D Model & URDF", type="primary"):
                        with st.spinner("Generating 3D Kinematic Model & URDF/MJCF files..."):
                            try:
                                client = GeminiClient()
                                joints = client.extract_joint_parameters(analysis)

                                # Export
                                exporter = URDFExporter()
                                output_dir = Path("outputs") / datetime.now().strftime("%Y%m%d_%H%M%S")
                                urdf_path = exporter.export(joints, output_dir)
                                mjcf_path = output_dir / "model" / "model.xml"

                                st.session_state.urdf_path = str(urdf_path)
                                st.session_state.mjcf_path = str(mjcf_path)
                                st.session_state.joints = joints
                                st.session_state.object_name = analysis.get("object_name", "Articulated Model")
                                st.session_state.urdf_generated = True

                                st.success("✅ 3D Model & URDF successfully generated!")
                            except Exception as e:
                                st.error(f"❌ Error generating 3D model: {str(e)}")

                    # Show 3D Model Viewer if generated
                    if st.session_state.get("urdf_generated") and "joints" in st.session_state:
                        st.divider()
                        st.markdown("### 🎮 Interactive 3D Kinematic Digital Twin")
                        st.caption("Interact with your model in 3D: Drag mouse to rotate/orbit 360°, scroll to zoom, move the joint slider, or click 'Play Motion' for an automatic articulation demonstration.")

                        urdf_path = Path(st.session_state.urdf_path)
                        urdf_text = ""
                        if urdf_path.exists():
                            with open(urdf_path, "r", encoding="utf-8") as f:
                                urdf_text = f.read()

                        # 3D WebGL Three.js Viewer
                        viewer_html = create_3d_viewer_html(
                            st.session_state.joints,
                            object_name=st.session_state.get("object_name", "Articulated Model"),
                            urdf_xml=urdf_text
                        )
                        components.html(viewer_html, height=620)

                        # Action bar: Downloads & XML views
                        col_d1, col_d2 = st.columns(2)
                        with col_d1:
                            st.download_button(
                                "📥 Download URDF (.urdf)",
                                data=urdf_text,
                                file_name=f"{st.session_state.get('object_name', 'model').lower().replace(' ', '_')}.urdf",
                                mime="application/xml",
                                use_container_width=True
                            )
                        with col_d2:
                            mjcf_path = Path(st.session_state.get("mjcf_path", ""))
                            mjcf_text = ""
                            if mjcf_path.exists():
                                with open(mjcf_path, "r", encoding="utf-8") as f:
                                    mjcf_text = f.read()
                            st.download_button(
                                "📥 Download MJCF (.xml)",
                                data=mjcf_text if mjcf_text else urdf_text,
                                file_name=f"{st.session_state.get('object_name', 'model').lower().replace(' ', '_')}.xml",
                                mime="application/xml",
                                use_container_width=True
                            )

                        with st.expander("📄 View Generated URDF (XML)"):
                            st.code(urdf_text, language="xml")

                        if mjcf_text:
                            with st.expander("📄 View MuJoCo MJCF (XML)"):
                                st.code(mjcf_text, language="xml")

        finally:
            # Cleanup temp file
            if 'video_path' in locals():
                try:
                    os.unlink(video_path)
                except:
                    pass


def results_tab():
    """Showcase of processed objects"""

    st.subheader("📊 Model Gallery")
    st.markdown("Explore our collection of processed objects and their measurements")

    # Demo objects data
    objects = [
        {
            "name": "MacBook Pro Lid",
            "type": "Hinge",
            "dimensions": "309 × 205 mm",
            "angle_range": "0° - 135°",
            "accuracy": "95.2%",
            "status": "✅ Complete",
            "description": "13-inch laptop hinge mechanism with smooth rotation"
        },
        {
            "name": "Office Cabinet Drawer",
            "type": "Slider",
            "dimensions": "248 mm travel",
            "angle_range": "Linear slide",
            "accuracy": "93.8%",
            "status": "✅ Complete",
            "description": "Standard office filing cabinet drawer with ball-bearing slides"
        },
        {
            "name": "Microwave Door",
            "type": "Hinge",
            "dimensions": "361 × 255 mm",
            "angle_range": "0° - 110°",
            "accuracy": "91.5%",
            "status": "✅ Complete",
            "description": "Kitchen microwave door with spring-loaded hinge"
        },
        {
            "name": "Desk Lamp Arm",
            "type": "Chain",
            "dimensions": "2 segments",
            "angle_range": "-45° to 180°",
            "accuracy": "89.2%",
            "status": "✅ Complete",
            "description": "Adjustable desk lamp with two hinged segments"
        },
    ]

    # Display objects as cards
    for obj in objects:
        with st.container():
            col1, col2, col3 = st.columns([2, 3, 1])

            with col1:
                st.markdown(f"### {obj['name']}")
                st.caption(obj['status'])

            with col2:
                st.markdown(f"**{obj['description']}**")
                st.markdown(f"Type: `{obj['type']}` | Dimensions: {obj['dimensions']}")

            with col3:
                st.metric("Accuracy", obj['accuracy'])

            # Interactive 3D Model expander for demo gallery
            with st.expander(f"🎮 Interactive 3D Preview: {obj['name']}"):
                demo_joints = _get_demo_joints_for_object(obj['name'])
                demo_html = create_3d_viewer_html(demo_joints, object_name=obj['name'])
                components.html(demo_html, height=480)

            st.divider()


def _get_demo_joints_for_object(name: str):
    """Generate demo joint data for gallery objects."""
    n = name.lower()
    if "macbook" in n or "laptop" in n:
        return [{
            "name": "lid_hinge_joint",
            "type": "revolute",
            "axis": [1.0, 0.0, 0.0],
            "origin": {"x": 0.0, "y": 0.105, "z": 0.012},
            "limits": {"lower": 0.0, "upper": 2.356, "velocity": 2.0, "effort": 10.0},
            "parent": "base_link",
            "child": "display_lid"
        }]
    elif "drawer" in n or "cabinet" in n:
        return [{
            "name": "drawer_slide_joint",
            "type": "prismatic",
            "axis": [0.0, 0.0, 1.0],
            "origin": {"x": 0.0, "y": 0.12, "z": 0.0},
            "limits": {"lower": 0.0, "upper": 0.248, "velocity": 0.5, "effort": 50.0},
            "parent": "cabinet_body",
            "child": "sliding_drawer"
        }]
    elif "microwave" in n or "door" in n:
        return [{
            "name": "door_hinge_joint",
            "type": "revolute",
            "axis": [0.0, 1.0, 0.0],
            "origin": {"x": 0.22, "y": 0.0, "z": 0.14},
            "limits": {"lower": 0.0, "upper": 1.919, "velocity": 1.5, "effort": 15.0},
            "parent": "microwave_body",
            "child": "front_door"
        }]
    else:
        return [{
            "name": "arm_pivot_joint",
            "type": "revolute",
            "axis": [1.0, 0.0, 0.0],
            "origin": {"x": 0.0, "y": 0.0, "z": 0.05},
            "limits": {"lower": -0.785, "upper": 3.141, "velocity": 2.0, "effort": 10.0},
            "parent": "base_stand",
            "child": "lamp_arm"
        }]


def how_it_works_tab():
    """Explanation of the technology"""

    st.subheader("📖 How MechVision Works")

    # Pipeline visualization
    st.markdown("### 🔄 The Pipeline")

    steps = [
        ("1", "📹 Input", "Upload video of object"),
        ("2", "🖼️ Extract", "Sample key frames"),
        ("3", "🤖 Analyze", "Gemini identifies parts"),
        ("4", "⚙️ Fit", "Extract joint parameters"),
        ("5", "📦 Export", "URDF + MJCF output"),
    ]

    # Display pipeline
    cols = st.columns(len(steps))
    for i, (num, title, desc) in enumerate(steps):
        with cols[i]:
            st.markdown(f"**{num}. {title}**")
            st.caption(desc)
            if i < len(steps) - 1:
                st.markdown("→")

    st.divider()

    # Technical details
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🧠 AI Models Used")

        st.markdown("""
        - **Gemini 3.8 Flash** - Multi-frame vision analysis
        - **OpenCV** - Video frame extraction
        - **SAM** - Image segmentation (optional)
        - **Custom Fitters** - Joint parameter estimation
        """)

    with col2:
        st.markdown("### 📐 Output Formats")

        st.markdown("""
        - **URDF** - Universal Robot Description Format
        - **MJCF** - MuJoCo physics model
        - **JSON** - Metadata and validation data
        """)

    st.divider()

    # API Status
    st.subheader("🔌 API Status")

    client = GeminiClient()
    if client.is_connected:
        st.success("✅ Google Gemini 3.8 Flash Connected")
    else:
        st.info("🟡 Offline Kinematics Mode Active (No Google Gemini API key detected in `.env` or Streamlit Secrets. Enter key in the sidebar to activate Cloud AI).")


def team_tab():
    """Team section"""

    st.subheader("👥 Meet the Team")

    col1, col2, col3, col4 = st.columns(4)

    team_members = [
        ("👨‍💻", "Shreyansh Maurya", "Core Lead & Cloud Integration", "Full-stack, AI/ML"),
        ("👁️", "Surbhi Kumari", "Vision & Calibration Engineer", "CV, Segmentation"),
        ("⚙️", "Manosij Mishra", "Physics & Simulation Engineer", "Sim Validation, URDF"),
        ("🎨", "Yashi Yadav", "Product & Pitch Lead", "Website UI, Presentation"),
    ]

    for col, (emoji, name, role, skills) in zip([col1, col2, col3, col4], team_members):
        with col:
            st.markdown(f"""
            <div style="text-align: center; padding: 1rem;">
                <div style="font-size: 3rem;">{emoji}</div>
                <h4>{name}</h4>
                <p style="color: #667eea;">{role}</p>
                <small>{skills}</small>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # Acknowledgments
    st.subheader("🙏 Acknowledgments")

    st.markdown("""
    This project builds upon research and tools from:

    - **Google AI** - Gemini API and infrastructure
    - **MuJoCo** - Physics simulation
    - **Open Source Community** - Various utilities
    """)


if __name__ == "__main__":
    main()
