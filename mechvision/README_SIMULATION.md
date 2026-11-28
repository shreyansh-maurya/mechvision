# MechVision Simulation Module (branch feature/manosij-physics)
New package `simulation/` (no existing files replaced): schema, identifier (Gemini JSON + offline fallback),
layout (radial exploded positions), kinematics (validation/FK), export (URDF/MJCF), viewer (Three.js),
streamlit_tab (drop-in UI). Tests: `tests/test_simulation.py`.
Dependencies: none new (numpy, streamlit, opencv, google-generativeai already used). Optional: mujoco for MJCF load check.
Integrate in app.py (add a tab):
    from simulation.streamlit_tab import render_simulation_tab
    render_simulation_tab(frames=frames, api_key=<resolved key>, hint=<object hint>)
Run: `streamlit run app.py`; test: `pytest tests`.
