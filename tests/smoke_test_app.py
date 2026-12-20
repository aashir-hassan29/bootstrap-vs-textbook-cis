"""Executes every page of app.py against a stand-in `streamlit` module (no browser needed).
Catches Python errors; it does NOT check visual layout.   Run: python tests/smoke_test_app.py"""
import sys, types, runpy, pathlib, traceback
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))


class W:
    """Fake Streamlit object: widgets return sensible defaults, everything else is a no-op."""
    def __init__(self, choice=None): self.choice = choice
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, name): return lambda *a, **k: W()
    def columns(self, spec, **k): return [W() for _ in range(spec if isinstance(spec, int) else len(spec))]
    def slider(self, label, mn=None, mx=None, value=None, step=None, **k): return mn if value is None else value
    number_input = slider
    def select_slider(self, label, options, value=None, **k): return options[0] if value is None else value
    def selectbox(self, label, options, *a, **k): return list(options)[0]
    def multiselect(self, label, options, default=None, **k): return default or []
    def radio(self, label, options, **k): return self.choice if self.choice in list(options) else list(options)[0]
    def text_input(self, label, value="", **k): return value
    text_area = text_input
    def button(self, *a, **k): return True
    def progress(self, *a, **k): return W()
    def cache_data(self, f=None, **k): return f if f else (lambda g: g)


st = W(); st.sidebar = W(); st.session_state = {}
mod = types.ModuleType("streamlit")
for name in dir(W):
    if not name.startswith("_"): setattr(mod, name, getattr(st, name))
mod.__getattr__ = lambda name: (lambda *a, **k: W())
mod.sidebar = st.sidebar; mod.session_state = st.session_state
sys.modules["streamlit"] = mod

pages = ["1 · Theory", "2 · Bootstrap step by step", "3 · Simulation lab", "4 · Saved full-scale results",
         "5 · Outlier lab", "6 · Real data (insurance)", "7 · AI vs You"]
bad = 0
for p in pages:
    st.sidebar.choice = p
    mod.sidebar = st.sidebar
    try:
        runpy.run_path(str(ROOT / "app.py")); print("OK  ", p)
    except Exception:
        bad += 1; print("FAIL", p); traceback.print_exc()
sys.exit(1 if bad else 0)
