"""Stable repository-root entry point for Streamlit and Community Cloud."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "Moon Landing Images and Forum Reviews" / "App.py"), run_name="__main__")
