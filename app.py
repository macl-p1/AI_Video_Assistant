from dotenv import load_dotenv

load_dotenv()  # before the imports below: core.transcriber reads WHISPER_MODEL

import streamlit as st  # noqa: E402

from ui import views  # noqa: E402

st.set_page_config(
    page_title="AI Video Assistant",
    page_icon=":material/graphic_eq:",
    layout="wide",
    initial_sidebar_state=270,
)

views.render()
