"""Colours, labels and page style."""
import streamlit as st

INK, TEAL, AMBER, BLUE, GREY = "#14202B", "#0B6E6E", "#D98E04", "#2563EB", "#8A97A3"
LABEL = {"perfect": "Perfect foresight", "model": "Selected forecast", "naive": "Naive benchmark"}
COLOR = {"perfect": GREY, "model": TEAL, "naive": AMBER}

_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;600;700&display=swap');
html, body, [class*="css"] {font-family:'Public Sans',sans-serif;}
h1 {font-weight:700; letter-spacing:-0.02em; margin-bottom:0;}
div[data-testid="stMetric"] {background:#fff; border-left:4px solid #0B6E6E; padding:12px 16px; border-radius:4px;}
</style>"""


def configure_page() -> None:
    st.set_page_config(page_title="GridStore", page_icon="⚡", layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)
