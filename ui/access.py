import hmac
import os
import time
from urllib.parse import urlsplit

import streamlit as st


def _on_this_computer() -> bool:
    host = urlsplit(st.context.url or "").hostname
    return host in ("localhost", "127.0.0.1") and st.context.ip_address is None


def allowed() -> bool:
    """Return True if this visitor may use the app, else show why not.

    Everyone who gets in can read all meetings and spends the owner's OpenAI
    credit, so without a password only the owner's own computer gets in.
    """
    password = os.getenv("APP_PASSWORD", "")
    if st.session_state.get("signed_in") or (not password and _on_this_computer()):
        return True

    _, middle, _ = st.columns([1, 1.4, 1])
    with middle:
        st.title("AI Video Assistant", anchor=False)
        if not password:
            st.error("This app is locked. Its owner needs to set APP_PASSWORD.")
            return False

        with st.form("sign_in"):
            entered = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", type="primary")
        if submitted:
            if hmac.compare_digest(entered.encode(), password.encode()):
                st.session_state.signed_in = True
                st.rerun()
            time.sleep(1)  # slows down password guessing
            st.error("Wrong password.")
    return False
