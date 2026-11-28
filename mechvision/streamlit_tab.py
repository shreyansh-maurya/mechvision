"""Drop-in Streamlit tab. Usage in app.py:
    from simulation.streamlit_tab import render_simulation_tab
    render_simulation_tab(frames=<list of frames>, api_key=<key or None>, hint=<object hint>)
"""
import streamlit as st
import streamlit.components.v1 as components
from . import identify_components, explode, validate_model, to_urdf, to_mjcf, build_viewer_html

def render_simulation_tab(frames=None, api_key=None, hint=""):
    st.subheader("Exploded View & Engineering Simulation")
    if st.button("Generate exploded view + URDF/MJCF", key="sim_gen"):
        with st.spinner("Identifying components..."):
            st.session_state["sim_model"] = identify_components(frames or [], api_key, hint)
    m = st.session_state.get("sim_model")
    if not m:
        st.info("Upload a video and click the button above."); return
    if m.get("warning"): st.warning(m["warning"])
    errs = validate_model(m)
    if errs: st.error("Model problems: " + "; ".join(errs))
    st.caption(f"Object: {m['object']} · source: {m['source']} · APPROXIMATE visualization, not an exact reconstruction.")
    components.html(build_viewer_html(m, explode(m["components"])), height=740, scrolling=False)
    if not errs:
        c1, c2 = st.columns(2)
        c1.download_button("Download URDF", to_urdf(m), "mechvision_sim.urdf", "application/xml")
        c2.download_button("Download MJCF", to_mjcf(m), "mechvision_sim.xml", "application/xml")
