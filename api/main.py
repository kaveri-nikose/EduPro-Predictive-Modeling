from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib
import hmac
import secrets
import sqlite3
import sys

import pandas as pd
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "src"))

from course_sync import load_course_catalogue
from predict import predict_course

DATA_PATH = ROOT / "dataset" / "processed" / "monthly_course_dataset.csv"
COURSE_DB = ROOT / "edupro_courses.db"
USER_DB = ROOT / "edupro_users.db"
ENROLLMENT_DB = ROOT / "edupro_enrollments.db"

app = FastAPI(title="EduPro API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

bearer_scheme = HTTPBearer(auto_error=False)


def db_connection(path):
    return sqlite3.connect(path)


def initialize_sessions():
    with db_connection(USER_DB) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS api_sessions (
                token_hash TEXT PRIMARY KEY,
                username TEXT NOT NULL,
                expires_at TEXT NOT NULL
            )
        """)
        conn.commit()


def get_catalogue():
    if not DATA_PATH.exists():
        raise HTTPException(status_code=500, detail="Course dataset not found.")
    df = pd.read_csv(DATA_PATH)
    df["Month"] = pd.to_datetime(df["Month"])
    catalogue = load_course_catalogue(df, COURSE_DB)
    return catalogue


@app.get("/api/health")
def health():
    return {"status": "success", "message": "EduPro API is running."}


@app.get("/api/courses")
def get_courses():
    catalogue = get_catalogue()
    return {
        "status": "success",
        "total": len(catalogue),
        "courses": catalogue.to_dict(orient="records"),
    }


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
):
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Authentication required.")

    token_hash = hashlib.sha256(credentials.credentials.encode()).hexdigest()

    try:
        initialize_sessions()
        with db_connection(USER_DB) as conn:
            session = conn.execute(
                "SELECT username, expires_at FROM api_sessions WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()

            if not session:
                raise HTTPException(status_code=401, detail="Invalid or expired session.")

            username, expires_at = session
            expiry = datetime.fromisoformat(expires_at)
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)

            if expiry <= datetime.now(timezone.utc):
                conn.execute("DELETE FROM api_sessions WHERE token_hash = ?", (token_hash,))
                conn.commit()
                raise HTTPException(status_code=401, detail="Session expired.")

            account = conn.execute(
                "SELECT username, role FROM users WHERE username = ? COLLATE NOCASE",
                (username,),
            ).fetchone()

        if not account:
            raise HTTPException(status_code=401, detail="User account not found.")

        return {"username": account[0], "role": account[1].lower()}

    except sqlite3.Error:
        raise HTTPException(status_code=401, detail="Could not validate session.")


def require_student(user=Depends(get_current_user)):
    if user["role"] != "student":
        raise HTTPException(status_code=403, detail="Student access only.")
    return user


def require_admin(user=Depends(get_current_user)):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access only.")
    return user


class LoginRequest(BaseModel):
    username: str = Field(min_length=3)
    password: str = Field(min_length=8)


class EnrollmentRequest(BaseModel):
    course_id: str = Field(min_length=1)


class PredictionRequest(BaseModel):
    course_id: str = Field(min_length=1)
    prediction_month: str


@app.post("/api/login")
def login(request: LoginRequest):
    with db_connection(USER_DB) as conn:
        account = conn.execute(
            """SELECT username, password_hash, salt, role
               FROM users WHERE username = ? COLLATE NOCASE""",
            (request.username.strip(),),
        ).fetchone()

    if not account:
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    username, stored_hash, salt, role = account
    actual_hash = hashlib.pbkdf2_hmac(
        "sha256",
        request.password.encode("utf-8"),
        bytes.fromhex(salt),
        600000,
    ).hex()

    if not hmac.compare_digest(actual_hash, stored_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    expiry = datetime.now(timezone.utc) + timedelta(hours=24)

    initialize_sessions()
    with db_connection(USER_DB) as conn:
        conn.execute(
            "INSERT INTO api_sessions (token_hash, username, expires_at) VALUES (?, ?, ?)",
            (token_hash, username, expiry.isoformat()),
        )
        conn.commit()

    return {
        "status": "success",
        "access_token": token,
        "token_type": "bearer",
        "username": username,
        "role": role.lower(),
        "expires_at": expiry.isoformat(),
    }


@app.post("/api/logout")
def api_logout(user=Depends(get_current_user),
               credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme)):
    token_hash = hashlib.sha256(credentials.credentials.encode()).hexdigest()
    with db_connection(USER_DB) as conn:
        conn.execute("DELETE FROM api_sessions WHERE token_hash = ?", (token_hash,))
        conn.commit()
    return {"status": "success", "message": "Logged out."}


@app.get("/api/me")
def get_profile(user=Depends(get_current_user)):
    with db_connection(USER_DB) as conn:
        profile = conn.execute(
            """SELECT full_name, email, username, role, created_at
               FROM users WHERE username = ? COLLATE NOCASE""",
            (user["username"],),
        ).fetchone()

    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found.")

    return {
        "status": "success",
        "profile": {
            "full_name": profile[0],
            "email": profile[1],
            "username": profile[2],
            "role": profile[3],
            "created_at": profile[4],
        },
    }


@app.post("/api/enroll")
def enroll(request: EnrollmentRequest, user=Depends(require_student)):
    catalogue = get_catalogue()
    matching = catalogue[
        catalogue["CourseID"].astype(str) == str(request.course_id)
    ]

    if matching.empty:
        raise HTTPException(status_code=404, detail="Course not found.")

    with db_connection(ENROLLMENT_DB) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS enrollments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                course_id TEXT NOT NULL,
                enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                progress INTEGER DEFAULT 0,
                UNIQUE(username, course_id)
            )
        """)
        try:
            conn.execute(
                "INSERT INTO enrollments (username, course_id) VALUES (?, ?)",
                (user["username"], str(request.course_id)),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            raise HTTPException(status_code=409, detail="You are already enrolled in this course.")

    return {
        "status": "success",
        "message": "Enrollment successful.",
        "username": user["username"],
        "course_id": str(request.course_id),
        "course_name": str(matching.iloc[0]["CourseName"]),
    }


@app.get("/api/enrollments/{username}")
def get_enrollments(username: str, user=Depends(get_current_user)):
    if user["role"] != "admin" and username.lower() != user["username"].lower():
        raise HTTPException(status_code=403, detail="You can only view your own enrollments.")

    with db_connection(ENROLLMENT_DB) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS enrollments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                course_id TEXT NOT NULL,
                enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                progress INTEGER DEFAULT 0,
                UNIQUE(username, course_id)
            )
        """)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT id, username, course_id, enrolled_at, progress
               FROM enrollments WHERE username = ? COLLATE NOCASE
               ORDER BY enrolled_at DESC""",
            (username,),
        ).fetchall()

    return {"status": "success", "total": len(rows), "enrollments": [dict(row) for row in rows]}


@app.post("/api/predict")
def predict(request: PredictionRequest, user=Depends(require_admin)):
    try:
        prediction_month = datetime.strptime(
            request.prediction_month, "%Y-%m-%d"
        ).date()
    except ValueError:
        raise HTTPException(status_code=400, detail="Use date format YYYY-MM-DD.")

    if prediction_month.day != 1:
        raise HTTPException(status_code=400, detail="Prediction month must start on day 1.")

    try:
        result = predict_course(request.course_id, prediction_month)
        return {"status": "success", "prediction": result}
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error))
