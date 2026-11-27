import hashlib
import hmac
import re
import secrets
import sqlite3
import os
from pathlib import Path

import streamlit as st

API_BASE_URL = os.getenv("EDUPRO_API_URL", "http://127.0.0.1:8000").rstrip("/")
DB_PATH = Path(__file__).resolve().parents[1] / "edupro_users.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            username TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            role TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    return conn


def hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    hashed = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, 600000
    ).hex()
    return hashed, salt.hex()



def create_api_session(username, password):
    """Create an API access token after successful database login."""
    import requests

    try:
        response = requests.post(
            f"{API_BASE_URL}/api/login",
            json={"username": username, "password": password},
            timeout=10
        )
        response.raise_for_status()
        data = response.json()
        st.session_state["api_access_token"] = data["access_token"]
        st.session_state.pop("api_session_error", None)
        return True
    except (requests.RequestException, KeyError):
        st.session_state.pop("api_access_token", None)
        st.session_state["api_session_error"] = "API login unavailable. Start the backend and sign in again."
        return False


def verify_login(username, password):
    username = username.strip()
    conn = get_connection()
    account = conn.execute(
        "SELECT username, password_hash, salt, role FROM users WHERE username = ? COLLATE NOCASE",
        (username,)
    ).fetchone()
    conn.close()

    if account:
        actual, _ = hash_password(password, bytes.fromhex(account[2]))
        if hmac.compare_digest(actual, account[1]):
            st.session_state["authenticated"] = True
            st.session_state["username"] = account[0]
            st.session_state["role"] = account[3]
            create_api_session(account[0], password)
            return True

    # Support the original demo accounts stored in Streamlit secrets.
    try:
        users = st.secrets.get("users", {})
    except st.errors.StreamlitSecretNotFoundError:
        users = {}

    legacy = users.get(username)
    if legacy:
        actual, _ = hash_password(password, bytes.fromhex(legacy["salt"]))
        if hmac.compare_digest(actual, legacy["password_hash"]):
            st.session_state["authenticated"] = True
            st.session_state["username"] = username
            st.session_state["role"] = legacy["role"]
            return True

    return False


def register_user(name, email, username, password, confirm, role, invite_code):
    name, email, username = name.strip(), email.strip().lower(), username.strip()

    if not all([name, email, username, password, confirm]):
        return False, "Please fill in all required fields."
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return False, "Please enter a valid email address."
    if len(username) < 3:
        return False, "Username must contain at least 3 characters."
    if len(password) < 8:
        return False, "Password must contain at least 8 characters."
    if password != confirm:
        return False, "Passwords do not match."

    if role == "Admin":
        try:
            expected = st.secrets.get("auth", {}).get("admin_invite_code", "")
        except st.errors.StreamlitSecretNotFoundError:
            expected = ""

        expected = expected or os.getenv("EDUPRO_ADMIN_INVITE_CODE", "")
        if not expected or not hmac.compare_digest(invite_code, expected):
            return False, "Invalid Admin invitation code."

    password_hash, salt = hash_password(password)

    conn = get_connection()
    try:
        conn.execute(
            """INSERT INTO users
            (full_name, email, username, password_hash, salt, role)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (name, email, username, password_hash, salt, role.lower())
        )
        conn.commit()
        return True, "Registration successful! Please sign in."
    except sqlite3.IntegrityError:
        return False, "Email or username is already registered."
    finally:
        conn.close()


def render_login():
    st.markdown("""
    <div class="auth-heading">
        <div class="auth-brand">EduPro<span>.</span></div>
        <div class="auth-tagline">LEARNING ANALYTICS PLATFORM</div>
        <h2>Welcome to your workspace</h2>
        <p>Learn smarter. Plan better. Grow further.</p>
    </div>
    """, unsafe_allow_html=True)

    login_tab, register_tab = st.tabs(["Sign In", "Create Account"])

    with login_tab:
        with st.form("edupro_login"):
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)

        if submitted:
            if verify_login(username, password):
                st.rerun()
            else:
                st.error("Invalid username or password.")

    with register_tab:
        with st.form("edupro_register"):
            full_name = st.text_input("Full Name", placeholder="Your full name")
            email = st.text_input("Email Address", placeholder="you@example.com")
            new_username = st.text_input("Choose Username", placeholder="Create a username")
            new_password = st.text_input("Create Password", type="password", placeholder="Minimum 8 characters")
            confirm_password = st.text_input("Confirm Password", type="password")
            role = st.selectbox("Register As", ["Student", "Admin"])
            invite_code = ""
            if role == "Admin":
                invite_code = st.text_input("Admin Invitation Code", type="password")
            registered = st.form_submit_button("Create Account", type="primary", use_container_width=True)

        if registered:
            success, message = register_user(
                full_name, email, new_username, new_password,
                confirm_password, role, invite_code
            )
            if success:
                st.success(message)
            else:
                st.error(message)

    return st.session_state.get("authenticated", False)


def logout():
    import requests

    token = st.session_state.get("api_access_token")
    if token:
        try:
            requests.post(
                f"{API_BASE_URL}/api/logout",
                headers={"Authorization": f"Bearer {token}"},
                timeout=5
            )
        except requests.RequestException:
            pass

    for key in [
        "authenticated", "username", "role",
        "api_access_token", "api_session_error"
    ]:
        st.session_state.pop(key, None)
    st.rerun()
