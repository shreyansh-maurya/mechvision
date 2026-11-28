"""Drop-in Streamlit tab. Usage in app.py:
    from simulation.streamlit_tab import render_simulation_tab
    render_simulation_tab(frames=<list of frames>, api_key=<key or None>, hint=<object hint>)
"""
import streamlit as st
import streamlit.components.v1 as components
from . import identify_components, explode, validate_model, to_urdf, to_mjcf, build_viewer_html

def _resolve(api_key):
    """Reuse the app's own GeminiClient/secrets so the key and model match the rest of the app."""
    model = None
    try:
        from .gemini_client import GeminiClient
        c = GeminiClient()
        for a in ("api_key", "_api_key"):
            if not api_key and isinstance(getattr(c, a, None), str): api_key = getattr(c, a)
        if not api_key and hasattr(c, "_resolve_api_key"):
            k = c._resolve_api_key(); api_key = k if isinstance(k, str) else None
        for a in ("model_name", "model_id", "model"):
            if isinstance(getattr(c, a, None), str): model = getattr(c, a); break
    except Exception:
        pass
    if not api_key:
        try: api_key = st.secrets["GOOGLE_API_KEY"]
        except Exception:
            import os; api_key = os.getenv("GOOGLE_API_KEY")
    return api_key, model

def render_simulation_tab(frames=None, api_key=None, hint=""):
    st.subheader("Exploded View & Engineering Simulation")
    if st.button("Generate exploded view + URDF/MJCF", key="sim_gen"):
        with st.spinner("Identifying components..."):
            k, mdl = _resolve(api_key)
            kw = {"model_name": mdl} if mdl else {}
            st.session_state["sim_model"] = identify_components(frames or [], k, hint, **kw)
    m = st.session_state.get("sim_model")
    if not m:
        if not frames: st.info("First upload a video in the Demo tab and click 'Analyze with AI', then come back here.")
        return
    if m.get("warning"): st.warning(m["warning"])
    errs = validate_model(m)
    if errs: st.error("Model problems: " + "; ".join(errs))
    st.caption(f"Object: {m['object']} · source: {m['source']} · APPROXIMATE visualization, not an exact reconstruction.")
    components.html(build_viewer_html(m, explode(m["components"])), height=740, scrolling=False)
    if not errs:
        c1, c2 = st.columns(2)
        c1.download_button("Download URDF", to_urdf(m), "mechvision_sim.urdf", "application/xml")
        c2.download_button("Download MJCF", to_mjcf(m), "mechvision_sim.xml", "application/xml")
