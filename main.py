import hashlib
import hmac
import math
import smtplib
from email.message import EmailMessage
from dotenv import load_dotenv
import json
import logging
import os
import re
import secrets
import shutil
import sqlite3
import threading
import uuid
import zipfile
from contextlib import asynccontextmanager, closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import bcrypt
import jwt
from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from ultralytics import YOLO

logger = logging.getLogger("ai_dataset_platform")

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
MODEL_PATH = BASE_DIR / "models" / "map89.pt"
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
JOBS_DIR = BASE_DIR / "jobs"
for folder in (UPLOAD_DIR, RESULTS_DIR, JOBS_DIR):
    folder.mkdir(exist_ok=True)

MODEL_ID = "local-map89"
MODEL_NAME = "Project Model"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024        # 100 MB
MAX_ZIP_FILES = 5000
MAX_EXTRACTED_BYTES = 1024 * 1024 * 1024    # 1 GB
ALLOWED_IMAGE_SIZES = {320, 640, 1280}
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IMAGE_SIZE = 640

model = None
model_lock = threading.Lock()   # only one prediction at a time
jobs_lock = threading.Lock()    # protects job JSON files

# ---------- auth helpers ----------

DB_PATH = BASE_DIR / "users.db"
SECRET_FILE = BASE_DIR / "jwt_secret.key"
TOKEN_HOURS = 24
OTP_MINUTES = int(os.getenv("OTP_MINUTES", "5"))
OTP_MAX_ATTEMPTS = int(os.getenv("OTP_MAX_ATTEMPTS", "5"))
OTP_RESEND_SECONDS = int(os.getenv("OTP_RESEND_SECONDS", "60"))
OTP_MAX_RESENDS = int(os.getenv("OTP_MAX_RESENDS", "5"))

SMTP_HOST = os.getenv("SMTP_HOST", "").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM = os.getenv(
    "SMTP_FROM",
    "DataMind <noreply@datamind.test>"
)
bearer = HTTPBearer(auto_error=False)
DUMMY_HASH = bcrypt.hashpw(b"dummy-password", bcrypt.gensalt())


def load_secret() -> str:
    env_secret = os.getenv("JWT_SECRET")
    if env_secret:
        return env_secret
    if SECRET_FILE.exists():
        return SECRET_FILE.read_text(encoding="utf-8").strip()
    value = secrets.token_hex(32)
    SECRET_FILE.write_text(value, encoding="utf-8")
    return value


JWT_SECRET = load_secret()


def db_connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn



def init_db() -> None:
    with closing(db_connect()) as conn:

        # Existing user accounts
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        conn.execute("DROP TABLE IF EXISTS login_otps")
        conn.execute("DROP TABLE IF EXISTS registration_otps")
        conn.execute("DROP TABLE IF EXISTS pending_registrations")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pending_signups (
                email TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                otp_hash TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                resend_count INTEGER NOT NULL DEFAULT 0,
                last_sent_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS password_resets (
                email TEXT PRIMARY KEY,
                otp_hash TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                resend_count INTEGER NOT NULL DEFAULT 0,
                last_sent_at TEXT NOT NULL
            )
            """
        )

        conn.commit()



def db_query_one(sql, params=()):
    with closing(db_connect()) as conn:
        return conn.execute(sql, params).fetchone()


def db_execute(sql, params=()):
    with closing(db_connect()) as conn:
        conn.execute(sql, params)
        conn.commit()


def generate_otp() -> str:
    """Generate a random 6-digit OTP."""
    return f"{secrets.randbelow(1_000_000):06d}"


def hash_otp(email: str, otp: str) -> str:
    """Securely hash OTP using the server's secret key."""
    value = f"{email.strip().lower()}:{otp}"

    return hmac.new(
        JWT_SECRET.encode("utf-8"),
        value.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()



def send_otp_email(email: str, otp: str, purpose: str = "registration") -> None:
    """Send a verification code through the configured SMTP service."""

    if not SMTP_HOST or not SMTP_USER or not SMTP_PASSWORD:
        raise HTTPException(
            status_code=503,
            detail="Could not send the verification email. Please try again.",
        )

    if purpose == "registration":
        subject = "Verify your DataMind email"
        heading = "Welcome to DataMind!"
        instruction = (
            "Use this code to verify your email address "
            "and complete your account registration."
        )
        additional_message = "Please do not share this code with anyone."
    elif purpose == "password_reset":
        subject = "Reset your DataMind password"
        heading = "Reset your DataMind password"
        instruction = "Use this code to reset your DataMind account password."
        additional_message = (
            "If you did not ask for this password reset, you can ignore this email."
        )
    else:
        subject = "Your DataMind verification code"
        heading = "Verify your DataMind email"
        instruction = "Use this code to complete your account registration."
        additional_message = "Please do not share this code with anyone."

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = SMTP_FROM
    message["To"] = email

    message.set_content(
        f"""
{heading}

{instruction}

Your verification code is:

{otp}

This code expires in {OTP_MINUTES} minutes.

{additional_message}

DataMind Team
"""
    )

    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.send_message(message)

    except (smtplib.SMTPException, OSError):
        raise HTTPException(
            status_code=503,
            detail="Could not send the verification email. Please try again.",
        ) from None


def make_session(user: dict) -> dict:
    payload = {
        "sub": user["id"],
        "exp": datetime.now(timezone.utc) + timedelta(hours=TOKEN_HOURS),
    }
    token = jwt.encode(payload, JWT_SECRET, algorithm="HS256")
    return {
        "token": token,
        "user": {"id": user["id"], "email": user["email"], "name": user["name"]},
    }


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
) -> dict:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(credentials.credentials, JWT_SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    row = db_query_one(
        "SELECT id, email, name FROM users WHERE id = ?", (payload.get("sub"),)
    )
    if row is None:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return dict(row)


def get_owned_job(job_id: str, user: dict) -> dict:
    job = read_job(job_id)
    if job.get("owner_id") != user["id"]:
        raise HTTPException(status_code=404, detail="Job not found")
    return job

# ---------- helpers ----------

def now_iso():
    return datetime.now(timezone.utc).isoformat()


def parse_job_id(job_id: str) -> str:
    try:
        return str(uuid.UUID(job_id))
    except ValueError:
        raise HTTPException(status_code=404, detail="Job not found")


def job_path(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.json"


def read_job(job_id: str) -> dict:
    job_id = parse_job_id(job_id)
    path = job_path(job_id)
    with jobs_lock:
        if not path.exists():
            raise HTTPException(status_code=404, detail="Job not found")
        return json.loads(path.read_text(encoding="utf-8"))


def write_job(job: dict) -> None:
    path = job_path(job["id"])
    tmp_path = path.with_suffix(".tmp")
    with jobs_lock:
        tmp_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
        tmp_path.replace(path)


def update_job(job_id: str, **changes) -> dict:
    job = read_job(job_id)
    job.update(changes)
    write_job(job)
    return job


def list_images(folder: Path):
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and "__MACOSX" not in path.parts
    )


def remove_job_files(job_id: str) -> None:
    shutil.rmtree(UPLOAD_DIR / job_id, ignore_errors=True)
    shutil.rmtree(RESULTS_DIR / job_id, ignore_errors=True)
    (UPLOAD_DIR / f"{job_id}.zip").unlink(missing_ok=True)


def parse_options(raw: str) -> dict:
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError:
        data = {}
    if not isinstance(data, dict):
        data = {}

    try:
        confidence = float(data.get("confidence_threshold", DEFAULT_CONFIDENCE))
    except (TypeError, ValueError):
        confidence = DEFAULT_CONFIDENCE
    confidence = min(1.0, max(0.0, confidence))

    try:
        image_size = int(data.get("image_size", DEFAULT_IMAGE_SIZE))
    except (TypeError, ValueError):
        image_size = DEFAULT_IMAGE_SIZE
    if image_size not in ALLOWED_IMAGE_SIZES:
        image_size = DEFAULT_IMAGE_SIZE

    return {"confidence_threshold": confidence, "image_size": image_size}


def safe_extract(zip_path: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    with zipfile.ZipFile(zip_path, "r") as archive:
        members = archive.infolist()
        if len(members) > MAX_ZIP_FILES:
            raise HTTPException(status_code=400, detail="ZIP contains too many files")
        if sum(member.file_size for member in members) > MAX_EXTRACTED_BYTES:
            raise HTTPException(status_code=400, detail="ZIP content is too large")
        for member in members:
            destination = (root / member.filename).resolve()
            if not destination.is_relative_to(root):
                raise HTTPException(status_code=400, detail="Invalid ZIP file structure")
        archive.extractall(root)


def mark_stale_jobs() -> None:
    """Jobs interrupted by a server restart can never finish."""
    for path in JOBS_DIR.glob("*.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if job.get("status") in {"QUEUED", "PROCESSING", "PACKAGING"}:
            job["status"] = "FAILED"
            job["error_message"] = "The server restarted before this job finished."
            write_job(job)


# ---------- inference worker ----------

def run_inference_job(job_id: str) -> None:
    try:
        job = read_job(job_id)
        options = job["options"]
        update_job(job_id, status="PROCESSING", progress=5, error_message=None)

        image_dir = UPLOAD_DIR / job_id
        images = list_images(image_dir)
        if not images:
            raise ValueError("No images found")

        out_dir = RESULTS_DIR / job_id
        shutil.rmtree(out_dir, ignore_errors=True)
        annotated_dir = out_dir / "annotated_images"
        annotated_dir.mkdir(parents=True)

        results = []
        class_counts = {}
        failed_images = 0
        total = len(images)
        step = max(1, total // 50)

        for index, image_path in enumerate(images, start=1):
            relative_name = image_path.relative_to(image_dir).as_posix()
            try:
                with model_lock:
                    prediction = model.predict(
                        source=str(image_path),
                        conf=options["confidence_threshold"],
                        imgsz=options["image_size"],
                        verbose=False,
                    )[0]
                    prediction.save(
                        filename=str(annotated_dir / f"{index:05d}_{image_path.name}")
                    )

                detections = []
                if prediction.boxes is not None:
                    for box in prediction.boxes:
                        class_id = int(box.cls[0])
                        class_name = model.names[class_id]
                        class_counts[class_name] = class_counts.get(class_name, 0) + 1
                        detections.append({
                            "class_id": class_id,
                            "class_name": class_name,
                            "confidence": round(float(box.conf[0]), 4),
                            "box": [round(float(v), 2) for v in box.xyxy[0].tolist()],
                        })
                results.append({"image": relative_name, "detections": detections})
            except Exception:
                logger.exception("Could not process %s", relative_name)
                failed_images += 1
                results.append({
                    "image": relative_name,
                    "detections": [],
                    "error": "Could not process image",
                })

            if index % step == 0 or index == total:
                update_job(job_id, progress=5 + int(85 * index / total))

        update_job(job_id, status="PACKAGING", progress=92)

        summary = {
            "job_id": job_id,
            "model": MODEL_NAME,
            "options": options,
            "total_images": total,
            "processed_images": total - failed_images,
            "failed_images": failed_images,
            "images_with_detections": sum(1 for r in results if r["detections"]),
            "total_detections": sum(len(r["detections"]) for r in results),
            "class_counts": dict(sorted(class_counts.items(), key=lambda x: -x[1])),
        }

        predictions_path = out_dir / "predictions.json"
        summary_path = out_dir / "summary.json"
        manifest_path = out_dir / "manifest.json"
        predictions_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        annotated_files = sorted(annotated_dir.iterdir())
        manifest = {
            "job_id": job_id,
            "model_id": MODEL_ID,
            "created_at": job["created_at"],
            "generated_at": now_iso(),
            "files": [
                "results/predictions.json",
                "report/summary.json",
                *[f"results/annotated_images/{f.name}" for f in annotated_files],
            ],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        with zipfile.ZipFile(out_dir / "result.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(predictions_path, "results/predictions.json")
            archive.write(summary_path, "report/summary.json")
            archive.write(manifest_path, "manifest.json")
            for file in annotated_files:
                archive.write(file, f"results/annotated_images/{file.name}")

        update_job(
            job_id,
            status="COMPLETED",
            progress=100,
            completed_at=now_iso(),
            summary=summary,
        )
    except Exception:
        logger.exception("Job %s failed", job_id)
        try:
            update_job(job_id, status="FAILED", error_message="Inference failed.")
        except Exception:
            logger.exception("Could not mark job %s as failed", job_id)


# ---------- app ----------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    init_db()
    if MODEL_PATH.exists():
        model = YOLO(str(MODEL_PATH))
    else:
        logger.error("Model file not found: %s", MODEL_PATH)
    mark_stale_jobs()
    yield

app = FastAPI(title="AI Dataset Platform API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"message": "AI Dataset Platform Backend Running"}


@app.get("/api/health")
def health():
    return {"status": "online", "model_loaded": model is not None}


@app.get("/api/models")
def get_models():
    return {
        "models": [
            {
                "id": MODEL_ID,
                "name": MODEL_NAME,
                "type": "LOCAL",
                "task": model.task if model else None,
                "classes": model.names if model else {},
                "available": model is not None,
            }
        ]
    }


# ---------- auth endpoints ----------

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str


class RegistrationOTPVerifyRequest(BaseModel):
    email: str
    otp: str


class RegistrationOTPResendRequest(BaseModel):
    email: str


class LoginRequest(BaseModel):
    email: str
    password: str


class ForgotPasswordRequest(BaseModel):
    email: str


class PasswordResetRequest(BaseModel):
    email: str
    otp: str
    new_password: str


def normalize_signup_email(value: str) -> str:
    email = value.strip().lower()
    if len(email) > 254 or not EMAIL_PATTERN.fullmatch(email):
        raise HTTPException(status_code=400, detail="Enter a valid email address.")
    return email


def delete_expired_pending_signups(except_email: Optional[str] = None) -> None:
    now = now_iso()
    if except_email is None:
        db_execute("DELETE FROM pending_signups WHERE expires_at <= ?", (now,))
    else:
        db_execute(
            "DELETE FROM pending_signups WHERE expires_at <= ? AND email <> ?",
            (now, except_email),
        )


def resend_wait_seconds(last_sent_at: str) -> int:
    try:
        previous_time = datetime.fromisoformat(last_sent_at)
        if previous_time.tzinfo is None:
            previous_time = previous_time.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return 0

    elapsed = (datetime.now(timezone.utc) - previous_time).total_seconds()
    return max(0, math.ceil(OTP_RESEND_SECONDS - elapsed))


def send_registration_code(email: str, otp: str) -> None:
    try:
        send_otp_email(email, otp, purpose="registration")
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Could not send the verification email. Please try again.",
        ) from None


def signup_otp_response(email: str) -> dict:
    return {
        "status": "verification_required",
        "email": email,
        "expires_in": OTP_MINUTES * 60,
        "resend_after": OTP_RESEND_SECONDS,
    }


@app.post("/api/auth/register/request-otp")
def request_registration_otp(payload: RegisterRequest):
    name = payload.name.strip()
    email = normalize_signup_email(payload.email)
    password_bytes = payload.password.encode("utf-8")

    if not name or len(name) > 80:
        raise HTTPException(status_code=400, detail="Enter a valid name.")
    if len(payload.password) < 8:
        raise HTTPException(
            status_code=400, detail="Password must be at least 8 characters."
        )
    if len(password_bytes) > 72:
        raise HTTPException(status_code=400, detail="Password is too long.")

    delete_expired_pending_signups()
    if db_query_one("SELECT id FROM users WHERE email = ?", (email,)):
        raise HTTPException(
            status_code=409,
            detail="This account is already registered. Please sign in.",
        )

    pending = db_query_one(
        "SELECT last_sent_at FROM pending_signups WHERE email = ?", (email,)
    )
    if pending:
        wait_seconds = resend_wait_seconds(pending["last_sent_at"])
        if wait_seconds:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Please wait {wait_seconds} seconds before requesting "
                    "another code."
                ),
            )

    otp = generate_otp()
    send_registration_code(email, otp)

    now = datetime.now(timezone.utc)
    password_hash = bcrypt.hashpw(password_bytes, bcrypt.gensalt()).decode("utf-8")
    otp_hash = hash_otp(email, otp)
    expires_at = (now + timedelta(minutes=OTP_MINUTES)).isoformat()
    last_sent_at = now.isoformat()

    db_execute(
        """
        INSERT INTO pending_signups
            (email, name, password_hash, otp_hash, expires_at, attempts,
             resend_count, last_sent_at)
        VALUES (?, ?, ?, ?, ?, 0, 0, ?)
        ON CONFLICT(email) DO UPDATE SET
            name = excluded.name,
            password_hash = excluded.password_hash,
            otp_hash = excluded.otp_hash,
            expires_at = excluded.expires_at,
            attempts = 0,
            resend_count = 0,
            last_sent_at = excluded.last_sent_at
        """,
        (email, name, password_hash, otp_hash, expires_at, last_sent_at),
    )
    return signup_otp_response(email)


@app.post("/api/auth/register/verify-otp")
def verify_registration_otp(payload: RegistrationOTPVerifyRequest):
    email = normalize_signup_email(payload.email)
    otp = payload.otp
    if not re.fullmatch(r"\d{6}", otp):
        raise HTTPException(status_code=400, detail="Enter the 6-digit code")

    delete_expired_pending_signups(except_email=email)
    with closing(db_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        pending = conn.execute(
            "SELECT name, password_hash, otp_hash, expires_at, attempts "
            "FROM pending_signups WHERE email = ?",
            (email,),
        ).fetchone()

        if pending is None:
            conn.rollback()
            raise HTTPException(
                status_code=400,
                detail="No sign up is waiting for this email. Please sign up again.",
            )

        try:
            expires_at = datetime.fromisoformat(pending["expires_at"])
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            expires_at = datetime.min.replace(tzinfo=timezone.utc)

        if datetime.now(timezone.utc) >= expires_at:
            conn.execute("DELETE FROM pending_signups WHERE email = ?", (email,))
            conn.commit()
            raise HTTPException(
                status_code=400,
                detail="The code has expired. Please request a new one.",
            )

        submitted_hash = hash_otp(email, otp)
        if not hmac.compare_digest(submitted_hash, pending["otp_hash"]):
            attempts = pending["attempts"] + 1
            if attempts >= OTP_MAX_ATTEMPTS:
                conn.execute("DELETE FROM pending_signups WHERE email = ?", (email,))
                conn.commit()
                raise HTTPException(
                    status_code=429,
                    detail="Too many incorrect attempts. Please sign up again.",
                )

            conn.execute(
                "UPDATE pending_signups SET attempts = ? WHERE email = ?",
                (attempts, email),
            )
            conn.commit()
            attempts_left = OTP_MAX_ATTEMPTS - attempts
            raise HTTPException(
                status_code=400,
                detail=f"Incorrect code. {attempts_left} attempts left.",
            )

        user = {
            "id": str(uuid.uuid4()),
            "email": email,
            "name": pending["name"],
        }
        try:
            conn.execute(
                "INSERT INTO users (id, email, name, password_hash, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    user["id"],
                    user["email"],
                    user["name"],
                    pending["password_hash"],
                    now_iso(),
                ),
            )
        except sqlite3.IntegrityError:
            conn.execute("DELETE FROM pending_signups WHERE email = ?", (email,))
            conn.commit()
            raise HTTPException(
                status_code=409,
                detail="This account is already registered. Please sign in.",
            ) from None

        conn.execute("DELETE FROM pending_signups WHERE email = ?", (email,))
        conn.commit()

    return make_session(user)


@app.post("/api/auth/register/resend-otp")
def resend_registration_otp(payload: RegistrationOTPResendRequest):
    email = normalize_signup_email(payload.email)
    delete_expired_pending_signups(except_email=email)
    pending = db_query_one(
        "SELECT resend_count, last_sent_at FROM pending_signups WHERE email = ?",
        (email,),
    )
    if pending is None:
        raise HTTPException(
            status_code=400,
            detail="No sign up is waiting for this email. Please sign up again.",
        )

    if pending["resend_count"] >= OTP_MAX_RESENDS:
        db_execute("DELETE FROM pending_signups WHERE email = ?", (email,))
        raise HTTPException(
            status_code=429,
            detail="Too many codes requested. Please sign up again.",
        )

    wait_seconds = resend_wait_seconds(pending["last_sent_at"])
    if wait_seconds:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Please wait {wait_seconds} seconds before requesting "
                "another code."
            ),
        )

    otp = generate_otp()
    send_registration_code(email, otp)

    now = datetime.now(timezone.utc)
    db_execute(
        """
        UPDATE pending_signups
        SET otp_hash = ?, expires_at = ?, attempts = 0,
            resend_count = resend_count + 1, last_sent_at = ?
        WHERE email = ?
        """,
        (
            hash_otp(email, otp),
            (now + timedelta(minutes=OTP_MINUTES)).isoformat(),
            now.isoformat(),
            email,
        ),
    )
    return signup_otp_response(email)


@app.post("/api/auth/login")
def login(payload: LoginRequest):
    email = payload.email.strip().lower()
    password_bytes = payload.password.encode("utf-8")
    row = db_query_one(
        "SELECT id, email, name, password_hash FROM users WHERE email = ?", (email,)
    )
    stored_hash = row["password_hash"].encode("utf-8") if row else DUMMY_HASH

    password_ok = len(password_bytes) <= 72 and bcrypt.checkpw(
        password_bytes, stored_hash
    )
    if row is None or not password_ok:
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    return make_session(dict(row))


def send_password_reset_code(email: str, otp: str) -> None:
    try:
        send_otp_email(email, otp, purpose="password_reset")
    except Exception:
        logger.exception("Password reset email could not be sent")


def password_reset_response(email: str) -> dict:
    return {
        "status": "code_sent_if_account_exists",
        "email": email,
        "expires_in": OTP_MINUTES * 60,
        "resend_after": OTP_RESEND_SECONDS,
    }


PASSWORD_RESET_ERROR = "The code is incorrect or has expired."


@app.post("/api/auth/forgot-password/request-otp")
def request_password_reset_otp(
    payload: ForgotPasswordRequest,
    background_tasks: BackgroundTasks,
):
    email = normalize_signup_email(payload.email)
    now = datetime.now(timezone.utc)
    now_text = now.isoformat()
    otp_to_send = None

    with closing(db_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM password_resets WHERE expires_at <= ?", (now_text,))

        user_exists = conn.execute(
            "SELECT id FROM users WHERE email = ?", (email,)
        ).fetchone()
        if user_exists:
            pending = conn.execute(
                """
                SELECT resend_count, last_sent_at
                FROM password_resets
                WHERE email = ?
                """,
                (email,),
            ).fetchone()

            if pending is None:
                otp_to_send = generate_otp()
                conn.execute(
                    """
                    INSERT INTO password_resets
                        (email, otp_hash, expires_at, attempts, resend_count, last_sent_at)
                    VALUES (?, ?, ?, 0, 0, ?)
                    """,
                    (
                        email,
                        hash_otp(f"password-reset:{email}", otp_to_send),
                        (now + timedelta(minutes=OTP_MINUTES)).isoformat(),
                        now_text,
                    ),
                )
            elif (
                resend_wait_seconds(pending["last_sent_at"]) == 0
                and pending["resend_count"] < OTP_MAX_RESENDS
            ):
                otp_to_send = generate_otp()
                conn.execute(
                    """
                    UPDATE password_resets
                    SET otp_hash = ?, expires_at = ?, attempts = 0,
                        resend_count = resend_count + 1, last_sent_at = ?
                    WHERE email = ?
                    """,
                    (
                        hash_otp(f"password-reset:{email}", otp_to_send),
                        (now + timedelta(minutes=OTP_MINUTES)).isoformat(),
                        now_text,
                        email,
                    ),
                )
        conn.commit()

    if otp_to_send is not None:
        background_tasks.add_task(send_password_reset_code, email, otp_to_send)

    return password_reset_response(email)


@app.post("/api/auth/forgot-password/reset")
def reset_password(payload: PasswordResetRequest):
    email = normalize_signup_email(payload.email)
    if not re.fullmatch(r"\d{6}", payload.otp):
        raise HTTPException(status_code=400, detail="Enter the 6-digit code")

    password_bytes = payload.new_password.encode("utf-8")
    if len(payload.new_password) < 8:
        raise HTTPException(
            status_code=400, detail="Password must be at least 8 characters."
        )
    if len(password_bytes) > 72:
        raise HTTPException(status_code=400, detail="Password is too long.")

    with closing(db_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        pending = conn.execute(
            """
            SELECT otp_hash, expires_at, attempts
            FROM password_resets
            WHERE email = ?
            """,
            (email,),
        ).fetchone()

        if pending is None:
            conn.rollback()
            raise HTTPException(status_code=400, detail=PASSWORD_RESET_ERROR)

        try:
            expires_at = datetime.fromisoformat(pending["expires_at"])
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            expires_at = datetime.min.replace(tzinfo=timezone.utc)

        if datetime.now(timezone.utc) >= expires_at:
            conn.execute("DELETE FROM password_resets WHERE email = ?", (email,))
            conn.commit()
            raise HTTPException(status_code=400, detail=PASSWORD_RESET_ERROR)

        submitted_hash = hash_otp(f"password-reset:{email}", payload.otp)
        if not hmac.compare_digest(submitted_hash, pending["otp_hash"]):
            attempts = pending["attempts"] + 1
            if attempts >= OTP_MAX_ATTEMPTS:
                conn.execute("DELETE FROM password_resets WHERE email = ?", (email,))
            else:
                conn.execute(
                    "UPDATE password_resets SET attempts = ? WHERE email = ?",
                    (attempts, email),
                )
            conn.commit()
            raise HTTPException(status_code=400, detail=PASSWORD_RESET_ERROR)

        password_hash = bcrypt.hashpw(password_bytes, bcrypt.gensalt()).decode("utf-8")
        updated = conn.execute(
            "UPDATE users SET password_hash = ? WHERE email = ?",
            (password_hash, email),
        )
        conn.execute("DELETE FROM password_resets WHERE email = ?", (email,))
        conn.commit()

        if updated.rowcount == 0:
            raise HTTPException(status_code=400, detail=PASSWORD_RESET_ERROR)

    return {"status": "password_updated"}


@app.get("/api/auth/me")
def get_authenticated_user(user: dict = Depends(get_current_user)):
    return {"id": user["id"], "name": user["name"], "email": user["email"]}


# ---------- datasets and jobs (login required) ----------

@app.post("/api/upload")
def upload_dataset(
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
):
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only ZIP files are allowed")

    job_id = str(uuid.uuid4())
    zip_path = UPLOAD_DIR / f"{job_id}.zip"
    extract_path = UPLOAD_DIR / job_id

    try:
        size = 0
        with zip_path.open("wb") as buffer:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="File too large")
                buffer.write(chunk)

        safe_extract(zip_path, extract_path)
        images = list_images(extract_path)
        if not images:
            raise HTTPException(status_code=400, detail="No images found in the ZIP")
    except zipfile.BadZipFile:
        remove_job_files(job_id)
        raise HTTPException(status_code=400, detail="Invalid ZIP file")
    except Exception:
        remove_job_files(job_id)
        raise
    finally:
        file.file.close()

    zip_path.unlink(missing_ok=True)

    job = {
        "id": job_id,
        "owner_id": user["id"],
        "model_id": None,
        "model_name": None,
        "status": "UPLOADED",
        "progress": 0,
        "created_at": now_iso(),
        "completed_at": None,
        "error_message": None,
        "file_name": file.filename,
        "options": {},
        "total_images": len(images),
        "summary": None,
    }
    write_job(job)

    return {
        "job_id": job_id,
        "status": "UPLOADED",
        "message": "ZIP uploaded successfully",
        "total_images": len(images),
    }


class StartJobRequest(BaseModel):
    model_id: str = MODEL_ID
    options: dict = Field(default_factory=dict)


start_lock = threading.Lock()


@app.post("/api/jobs/{job_id}/start")
def start_job(
    job_id: str,
    payload: StartJobRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(get_current_user),
):
    if payload.model_id != MODEL_ID:
        raise HTTPException(status_code=400, detail="Unknown model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    with start_lock:
        job = get_owned_job(job_id, user)
        if job["status"] != "UPLOADED":
            raise HTTPException(status_code=409, detail="Job was already started")
        job = update_job(
            job["id"],
            model_id=MODEL_ID,
            model_name=MODEL_NAME,
            status="QUEUED",
            progress=5,
            options=parse_options(json.dumps(payload.options)),
        )

    background_tasks.add_task(run_inference_job, job["id"])
    return job


@app.get("/api/jobs")
def list_jobs(user: dict = Depends(get_current_user)):
    jobs = []
    for path in JOBS_DIR.glob("*.json"):
        try:
            with jobs_lock:
                job = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if job.get("owner_id") == user["id"]:
            jobs.append(job)
    jobs.sort(key=lambda job: job.get("created_at", ""), reverse=True)
    return jobs


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, user: dict = Depends(get_current_user)):
    return get_owned_job(job_id, user)


@app.delete("/api/jobs/{job_id}", status_code=204)
def delete_job(job_id: str, user: dict = Depends(get_current_user)):
    job = get_owned_job(job_id, user)
    if job["status"] in {"QUEUED", "PROCESSING", "PACKAGING"}:
        raise HTTPException(status_code=409, detail="Job is still running")
    remove_job_files(job["id"])
    job_path(job["id"]).unlink(missing_ok=True)


@app.get("/api/jobs/{job_id}/predictions")
def get_predictions(job_id: str, user: dict = Depends(get_current_user)):
    job = get_owned_job(job_id, user)
    path = RESULTS_DIR / job["id"] / "predictions.json"
    if job["status"] != "COMPLETED" or not path.exists():
        raise HTTPException(status_code=409, detail="Results are not ready")
    return FileResponse(path, media_type="application/json")


@app.get("/api/jobs/{job_id}/result")
def download_result(job_id: str, user: dict = Depends(get_current_user)):
    job = get_owned_job(job_id, user)
    path = RESULTS_DIR / job["id"] / "result.zip"
    if job["status"] != "COMPLETED" or not path.exists():
        raise HTTPException(status_code=409, detail="Results are not ready")
    return FileResponse(
        path, media_type="application/zip", filename=f"job-{job['id']}-result.zip"
    )