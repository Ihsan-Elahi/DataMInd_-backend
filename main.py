import hashlib
import hmac
import math
import mimetypes
import smtplib
from email.message import EmailMessage
from dotenv import load_dotenv
import json
import logging
import os
import re
import secrets
import shutil
import threading
import uuid
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from pathlib import PurePosixPath
from typing import Literal, Optional

import bcrypt
import jwt
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from ultralytics import YOLO

from database import (
    Job,
    PasswordReset,
    PendingSignup,
    User,
    create_tables,
    session_scope,
)

logger = logging.getLogger("ai_dataset_platform")

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
MODEL_PATH = BASE_DIR / "models" / "map89.pt"
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
for folder in (UPLOAD_DIR, RESULTS_DIR):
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

# ---------- auth helpers ----------

SECRET_FILE = BASE_DIR / "jwt_secret.key"
TOKEN_HOURS = 24
OTP_MINUTES = int(os.getenv("OTP_MINUTES", "5"))
OTP_MAX_ATTEMPTS = int(os.getenv("OTP_MAX_ATTEMPTS", "5"))
OTP_RESEND_SECONDS = int(os.getenv("OTP_RESEND_SECONDS", "60"))
OTP_MAX_RESENDS = int(os.getenv("OTP_MAX_RESENDS", "5"))

SMTP_HOST = os.getenv("SMTP_HOST", "").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "2525"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM = os.getenv("SMTP_FROM", "").strip()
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


def init_db() -> None:
    create_tables()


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

    if not SMTP_HOST or not SMTP_USER or not SMTP_PASSWORD or not SMTP_FROM:
        logger.warning("SMTP configuration is incomplete; email delivery unavailable")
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

    except (smtplib.SMTPException, OSError) as error:
        logger.error("SMTP email delivery failed (%s)", type(error).__name__)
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
    with session_scope() as session:
        user = session.get(User, payload.get("sub"))
        if user is None:
            raise HTTPException(status_code=401, detail="Invalid or expired token")
        return {"id": user.id, "email": user.email, "name": user.name}


def get_owned_job(job_id: str, user: dict) -> dict:
    job = read_job(job_id)
    if job.get("owner_id") != user["id"]:
        raise HTTPException(status_code=404, detail="Job not found")
    return job

# ---------- helpers ----------

def now_iso():
    return datetime.now(timezone.utc).isoformat()


def parse_datetime(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def datetime_to_iso(value):
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def job_to_dict(job: Job) -> dict:
    return {
        "id": job.id,
        "owner_id": job.owner_id,
        "model_id": job.model_id,
        "model_name": job.model_name,
        "status": job.status,
        "progress": job.progress,
        "created_at": datetime_to_iso(job.created_at),
        "completed_at": datetime_to_iso(job.completed_at),
        "error_message": job.error_message,
        "file_name": job.file_name,
        "options": job.options or {},
        "total_images": job.total_images,
        "summary": job.summary,
    }


def parse_job_id(job_id: str) -> str:
    try:
        return str(uuid.UUID(job_id))
    except ValueError:
        raise HTTPException(status_code=404, detail="Job not found")


def read_job(job_id: str) -> dict:
    job_id = parse_job_id(job_id)
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job_to_dict(job)


def write_job(job: dict) -> None:
    job_id = parse_job_id(job["id"])
    with session_scope() as session:
        record = session.get(Job, job_id)
        if record is None:
            record = Job(id=job_id)
            session.add(record)
        for field in (
            "owner_id",
            "model_id",
            "model_name",
            "status",
            "progress",
            "error_message",
            "file_name",
            "options",
            "total_images",
            "summary",
        ):
            if field in job:
                setattr(record, field, job[field])
        if "created_at" in job:
            record.created_at = parse_datetime(job["created_at"])
        if "completed_at" in job:
            record.completed_at = parse_datetime(job["completed_at"])


def update_job(job_id: str, **changes) -> dict:
    job_id = parse_job_id(job_id)
    with session_scope() as session:
        record = session.scalar(
            select(Job).where(Job.id == job_id).with_for_update()
        )
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found")
        for field, value in changes.items():
            if field in {"created_at", "completed_at"}:
                value = parse_datetime(value)
            setattr(record, field, value)
        return job_to_dict(record)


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
    with session_scope() as session:
        stale_jobs = session.scalars(
            select(Job).where(
                Job.status.in_({"QUEUED", "PROCESSING", "PACKAGING"})
            )
        )
        for job in stale_jobs:
            job.status = "FAILED"
            job.error_message = "The server restarted before this job finished."


def create_result_readme(job: dict, summary: dict) -> str:
    options = job.get("options") or summary.get("options") or {}
    confidence = options.get("confidence_threshold", "Not recorded")
    image_size = options.get("image_size", "Not recorded")
    return f"""# AI Dataset Platform inference results

This archive contains the predictions and annotated images generated for one dataset job.

## Archive contents

- `results/predictions.json` contains one prediction record for each source image.
- `report/summary.json` contains aggregate counts and the inference settings.
- `manifest.json` contains `job_id`, `model_id`, `created_at`, `generated_at`, and `files`. The `files` array lists the prediction, summary, and annotated-image paths.
- `results/annotated_images/` contains annotated copies of processed images. Filenames have a sequence number followed by the source image filename.
- `README.md` explains the files and prediction format in this archive.

## Prediction format

`results/predictions.json` is a JSON array. Each item contains:

- `image`: the source image path relative to the uploaded dataset.
- `detections`: an array of detected objects; it is empty when no objects were detected.
- `error`: present only when processing that image failed; its value is `Could not process image`.

Each detection contains:

- `class_id`: the model's numeric class index.
- `class_name`: the model's class label.
- `confidence`: the model confidence score, rounded to four decimal places.
- `box`: `[x1, y1, x2, y2]` bounding-box coordinates in image pixels, rounded to two decimal places.

## Summary format

`report/summary.json` is an object containing:

- `job_id` and `model`: the job and model identifiers.
- `options`: `confidence_threshold` and `image_size`, the inference settings used.
- `total_images`: the number of source images.
- `processed_images`: the number processed without an image error.
- `failed_images`: the number that could not be processed.
- `images_with_detections`: the number of images with at least one detection.
- `total_detections`: the number of detections across all images.
- `class_counts`: detection counts grouped by class name.

## Settings used for this job

- Confidence threshold (`confidence_threshold`): `{confidence}`
- Image size (`image_size`): `{image_size}`

To review a result, match an item in `predictions.json` by its `image` path, then inspect its detections. A confidence score is the model's confidence for that detection; the `box` gives its location. If an item has an `error`, that image could not be processed.
"""


def package_result_zip(
    out_dir: Path, job: dict, annotated_files: list[Path], summary: dict
) -> None:
    with zipfile.ZipFile(out_dir / "result.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(out_dir / "predictions.json", "results/predictions.json")
        archive.write(out_dir / "summary.json", "report/summary.json")
        archive.write(out_dir / "manifest.json", "manifest.json")
        for file in annotated_files:
            archive.write(file, f"results/annotated_images/{file.name}")
        archive.writestr("README.md", create_result_readme(job, summary))


@lru_cache(maxsize=32)
def load_gallery_predictions(path: str, modified_ns: int, file_size: int) -> list:
    try:
        predictions = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise HTTPException(status_code=500, detail="Gallery results are unavailable.")
    if not isinstance(predictions, list) or any(
        not isinstance(record, dict) for record in predictions
    ):
        raise HTTPException(status_code=500, detail="Gallery results are unavailable.")
    return predictions


@lru_cache(maxsize=64)
def create_gallery_thumbnail(
    path: str, modified_ns: int, file_size: int
) -> bytes:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        image.thumbnail((480, 480), Image.Resampling.LANCZOS)
        if "A" in image.getbands():
            rgba = image.convert("RGBA")
            output_image = Image.new("RGB", rgba.size, "white")
            output_image.paste(rgba, mask=rgba.getchannel("A"))
        else:
            output_image = image.convert("RGB")
        output = BytesIO()
        output_image.save(output, format="JPEG", quality=82, optimize=True)
        return output.getvalue()


def gallery_predictions_file(job_id: str) -> Path:
    results_root = RESULTS_DIR.resolve()
    job_dir = RESULTS_DIR / job_id
    predictions_path = job_dir / "predictions.json"
    try:
        if job_dir.is_symlink() or predictions_path.is_symlink():
            raise HTTPException(status_code=404, detail="Results not found")
        resolved_job_dir = job_dir.resolve(strict=True)
        resolved_predictions_path = predictions_path.resolve(strict=True)
        if (
            resolved_job_dir.parent != results_root
            or resolved_predictions_path.parent != resolved_job_dir
            or not resolved_predictions_path.is_file()
        ):
            raise HTTPException(status_code=404, detail="Results not found")
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(status_code=404, detail="Results not found")
    return resolved_predictions_path


def gallery_image_path(job_id: str, image_index: int, source_name: str) -> Path:
    filename = PurePosixPath(source_name.replace("\\", "/")).name
    if not filename or filename in {".", ".."}:
        raise HTTPException(status_code=404, detail="Image not found")
    if Path(filename).suffix.lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Image not found")

    results_root = RESULTS_DIR.resolve()
    job_dir = RESULTS_DIR / job_id
    annotated_dir = job_dir / "annotated_images"
    try:
        if job_dir.is_symlink() or annotated_dir.is_symlink():
            raise HTTPException(status_code=404, detail="Image not found")
        resolved_job_dir = job_dir.resolve(strict=True)
        resolved_annotated_dir = annotated_dir.resolve(strict=True)
        if (
            resolved_job_dir.parent != results_root
            or resolved_annotated_dir.parent != resolved_job_dir
        ):
            raise HTTPException(status_code=404, detail="Image not found")

        image_path = annotated_dir / f"{image_index:05d}_{filename}"
        if image_path.is_symlink() or not image_path.is_file():
            raise HTTPException(status_code=404, detail="Image not found")
        resolved_image_path = image_path.resolve(strict=True)
        if resolved_image_path.parent != resolved_annotated_dir:
            raise HTTPException(status_code=404, detail="Image not found")
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(status_code=404, detail="Image not found")
    return resolved_image_path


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

        package_result_zip(out_dir, job, annotated_files, summary)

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
    now = datetime.now(timezone.utc)
    statement = delete(PendingSignup).where(PendingSignup.expires_at <= now)
    if except_email is not None:
        statement = statement.where(PendingSignup.email != except_email)
    with session_scope() as session:
        session.execute(statement)


def resend_wait_seconds(last_sent_at) -> int:
    previous_time = parse_datetime(last_sent_at)
    elapsed = (datetime.now(timezone.utc) - previous_time).total_seconds()
    return max(0, math.ceil(OTP_RESEND_SECONDS - elapsed))


def send_registration_code(email: str, otp: str) -> None:
    try:
        send_otp_email(email, otp, purpose="registration")
    except HTTPException:
        raise
    except Exception as error:
        logger.error("Registration email delivery failed (%s)", type(error).__name__)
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
    with session_scope() as session:
        user = session.scalar(select(User.id).where(User.email == email))
        pending = session.get(PendingSignup, email)
    if user:
        raise HTTPException(
            status_code=409,
            detail="This account is already registered. Please sign in.",
        )

    if pending:
        wait_seconds = resend_wait_seconds(pending.last_sent_at)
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
    with session_scope() as session:
        pending = session.get(PendingSignup, email)
        if pending is None:
            pending = PendingSignup(email=email)
            session.add(pending)
        pending.name = name
        pending.password_hash = password_hash
        pending.otp_hash = otp_hash
        pending.expires_at = now + timedelta(minutes=OTP_MINUTES)
        pending.attempts = 0
        pending.resend_count = 0
        pending.last_sent_at = now
    return signup_otp_response(email)


@app.post("/api/auth/register/verify-otp")
def verify_registration_otp(payload: RegistrationOTPVerifyRequest):
    email = normalize_signup_email(payload.email)
    otp = payload.otp
    if not re.fullmatch(r"\d{6}", otp):
        raise HTTPException(status_code=400, detail="Enter the 6-digit code")

    failure = None
    verified_user = None
    with session_scope() as session:
        pending = session.scalar(
            select(PendingSignup)
            .where(PendingSignup.email == email)
            .with_for_update()
        )

        if pending is None:
            failure = (
                400,
                "No sign up is waiting for this email. Please sign up again.",
            )
        elif datetime.now(timezone.utc) >= parse_datetime(pending.expires_at):
            session.delete(pending)
            failure = (
                400,
                "The code has expired. Please request a new one.",
            )
        elif not hmac.compare_digest(hash_otp(email, otp), pending.otp_hash):
            attempts = pending.attempts + 1
            if attempts >= OTP_MAX_ATTEMPTS:
                session.delete(pending)
                failure = (
                    429,
                    "Too many incorrect attempts. Please sign up again.",
                )
            else:
                pending.attempts = attempts
                failure = (
                    400,
                    f"Incorrect code. {OTP_MAX_ATTEMPTS - attempts} attempts left.",
                )
        else:
            verified_user = User(
                id=str(uuid.uuid4()),
                email=email,
                name=pending.name,
                password_hash=pending.password_hash,
                created_at=datetime.now(timezone.utc),
            )
            try:
                with session.begin_nested():
                    session.add(verified_user)
                    session.flush()
            except IntegrityError:
                session.delete(pending)
                failure = (
                    409,
                    "This account is already registered. Please sign in.",
                )
            else:
                session.delete(pending)

    if failure:
        raise HTTPException(status_code=failure[0], detail=failure[1])
    return make_session(
        {
            "id": verified_user.id,
            "email": verified_user.email,
            "name": verified_user.name,
        }
    )


@app.post("/api/auth/register/resend-otp")
def resend_registration_otp(payload: RegistrationOTPResendRequest):
    email = normalize_signup_email(payload.email)
    delete_expired_pending_signups(except_email=email)
    with session_scope() as session:
        pending = session.get(PendingSignup, email)
    if pending is None:
        raise HTTPException(
            status_code=400,
            detail="No sign up is waiting for this email. Please sign up again.",
        )

    if pending.resend_count >= OTP_MAX_RESENDS:
        with session_scope() as session:
            pending = session.get(PendingSignup, email)
            if pending is not None:
                session.delete(pending)
        raise HTTPException(
            status_code=429,
            detail="Too many codes requested. Please sign up again.",
        )

    wait_seconds = resend_wait_seconds(pending.last_sent_at)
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
    with session_scope() as session:
        pending = session.get(PendingSignup, email)
        if pending is not None:
            pending.otp_hash = hash_otp(email, otp)
            pending.expires_at = now + timedelta(minutes=OTP_MINUTES)
            pending.attempts = 0
            pending.resend_count += 1
            pending.last_sent_at = now
    return signup_otp_response(email)


@app.post("/api/auth/login")
def login(payload: LoginRequest):
    email = payload.email.strip().lower()
    password_bytes = payload.password.encode("utf-8")
    with session_scope() as session:
        user = session.scalar(select(User).where(User.email == email))
        user_data = (
            {
                "id": user.id,
                "email": user.email,
                "name": user.name,
                "password_hash": user.password_hash,
            }
            if user is not None
            else None
        )
    stored_hash = user_data["password_hash"].encode("utf-8") if user_data else DUMMY_HASH

    password_ok = len(password_bytes) <= 72 and bcrypt.checkpw(
        password_bytes, stored_hash
    )
    if user_data is None or not password_ok:
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    return make_session(user_data)


def send_password_reset_code(email: str, otp: str) -> None:
    try:
        send_otp_email(email, otp, purpose="password_reset")
    except HTTPException:
        return
    except Exception as error:
        logger.error("Password reset email delivery failed (%s)", type(error).__name__)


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
    otp_to_send = None

    with session_scope() as session:
        session.execute(
            delete(PasswordReset).where(PasswordReset.expires_at <= now)
        )

        user_exists = session.scalar(select(User.id).where(User.email == email))
        if user_exists:
            pending = session.scalar(
                select(PasswordReset)
                .where(PasswordReset.email == email)
                .with_for_update()
            )
            if pending is None:
                otp_to_send = generate_otp()
                session.add(
                    PasswordReset(
                        email=email,
                        otp_hash=hash_otp(
                            f"password-reset:{email}", otp_to_send
                        ),
                        expires_at=now + timedelta(minutes=OTP_MINUTES),
                        attempts=0,
                        resend_count=0,
                        last_sent_at=now,
                    )
                )
            elif (
                resend_wait_seconds(pending.last_sent_at) == 0
                and pending.resend_count < OTP_MAX_RESENDS
            ):
                otp_to_send = generate_otp()
                pending.otp_hash = hash_otp(
                    f"password-reset:{email}", otp_to_send
                )
                pending.expires_at = now + timedelta(minutes=OTP_MINUTES)
                pending.attempts = 0
                pending.resend_count += 1
                pending.last_sent_at = now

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

    failure = None
    with session_scope() as session:
        pending = session.scalar(
            select(PasswordReset)
            .where(PasswordReset.email == email)
            .with_for_update()
        )

        if pending is None:
            failure = PASSWORD_RESET_ERROR
        elif datetime.now(timezone.utc) >= parse_datetime(pending.expires_at):
            session.delete(pending)
            failure = PASSWORD_RESET_ERROR
        elif not hmac.compare_digest(
            hash_otp(f"password-reset:{email}", payload.otp),
            pending.otp_hash,
        ):
            pending.attempts += 1
            if pending.attempts >= OTP_MAX_ATTEMPTS:
                session.delete(pending)
            failure = PASSWORD_RESET_ERROR
        else:
            user = session.scalar(
                select(User).where(User.email == email).with_for_update()
            )
            if user is None:
                session.delete(pending)
                failure = PASSWORD_RESET_ERROR
            else:
                user.password_hash = bcrypt.hashpw(
                    password_bytes, bcrypt.gensalt()
                ).decode("utf-8")
                session.delete(pending)

    if failure:
        raise HTTPException(status_code=400, detail=failure)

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
    with session_scope() as session:
        jobs = session.scalars(
            select(Job)
            .where(Job.owner_id == user["id"])
            .order_by(Job.created_at.desc())
        )
        return [job_to_dict(job) for job in jobs]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, user: dict = Depends(get_current_user)):
    return get_owned_job(job_id, user)


@app.delete("/api/jobs/{job_id}", status_code=204)
def delete_job(job_id: str, user: dict = Depends(get_current_user)):
    job = get_owned_job(job_id, user)
    if job["status"] in {"QUEUED", "PROCESSING", "PACKAGING"}:
        raise HTTPException(status_code=409, detail="Job is still running")
    remove_job_files(job["id"])
    with session_scope() as session:
        record = session.get(Job, job["id"])
        if record is None or record.owner_id != user["id"]:
            raise HTTPException(status_code=404, detail="Job not found")
        session.delete(record)


@app.get("/api/jobs/{job_id}/predictions")
def get_predictions(job_id: str, user: dict = Depends(get_current_user)):
    job = get_owned_job(job_id, user)
    path = RESULTS_DIR / job["id"] / "predictions.json"
    if job["status"] != "COMPLETED" or not path.exists():
        raise HTTPException(status_code=409, detail="Results are not ready")
    return FileResponse(path, media_type="application/json")


@app.get("/api/jobs/{job_id}/gallery")
def get_job_gallery(
    job_id: str,
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    filter_by: Literal[
        "all", "with_detections", "no_detections", "failed"
    ] = Query(default="all", alias="filter"),
    search: str = Query(default="", max_length=200),
    user: dict = Depends(get_current_user),
):
    job = get_owned_job(job_id, user)
    if job["status"] != "COMPLETED":
        raise HTTPException(status_code=409, detail="Results are not ready")

    try:
        predictions_path = gallery_predictions_file(job["id"])
        stat = predictions_path.stat()
    except (HTTPException, OSError):
        raise HTTPException(status_code=409, detail="Results are not ready")
    predictions = load_gallery_predictions(
        str(predictions_path.resolve()), stat.st_mtime_ns, stat.st_size
    )

    items = []
    for index, prediction in enumerate(predictions, start=1):
        source_name = prediction.get("image")
        if not isinstance(source_name, str) or not source_name:
            continue
        filename = PurePosixPath(source_name.replace("\\", "/")).name
        detections = prediction.get("detections")
        if not isinstance(detections, list):
            detections = []
        safe_detections = [
            {
                "class_id": detection.get("class_id"),
                "class_name": detection.get("class_name"),
                "confidence": detection.get("confidence"),
                "box": detection.get("box"),
            }
            for detection in detections
            if isinstance(detection, dict)
        ]
        if prediction.get("error"):
            status = "failed"
        elif safe_detections:
            status = "with_detections"
        else:
            status = "no_detections"
        items.append(
            {
                "index": index,
                "filename": filename or f"Image {index}",
                "status": status,
                "detection_count": len(safe_detections),
                "detections": safe_detections,
                "thumbnail_url": (
                    f"/api/jobs/{job['id']}/gallery/images/{index}?size=thumbnail"
                ),
                "image_url": f"/api/jobs/{job['id']}/gallery/images/{index}?size=full",
            }
        )

    normalized_search = search.casefold().strip()
    filtered_items = [
        item
        for item in items
        if (filter_by == "all" or item["status"] == filter_by)
        and (not normalized_search or normalized_search in item["filename"].casefold())
    ]
    total = len(filtered_items)
    start = (page - 1) * limit
    return {
        "items": filtered_items[start : start + limit],
        "total": total,
        "page": page,
        "limit": limit,
        "pages": math.ceil(total / limit),
    }


@app.get("/api/jobs/{job_id}/gallery/images/{image_index}")
def get_gallery_image(
    job_id: str,
    image_index: int,
    size: Literal["thumbnail", "full"] = Query(default="thumbnail"),
    user: dict = Depends(get_current_user),
):
    job = get_owned_job(job_id, user)
    if job["status"] != "COMPLETED":
        raise HTTPException(status_code=409, detail="Results are not ready")

    try:
        predictions_path = gallery_predictions_file(job["id"])
        stat = predictions_path.stat()
    except (HTTPException, OSError):
        raise HTTPException(status_code=404, detail="Image not found")
    predictions = load_gallery_predictions(
        str(predictions_path.resolve()), stat.st_mtime_ns, stat.st_size
    )
    if image_index < 1 or image_index > len(predictions):
        raise HTTPException(status_code=404, detail="Image not found")
    source_name = predictions[image_index - 1].get("image")
    if not isinstance(source_name, str):
        raise HTTPException(status_code=404, detail="Image not found")
    image_path = gallery_image_path(job["id"], image_index, source_name)

    try:
        stat = image_path.stat()
        if size == "thumbnail":
            content = create_gallery_thumbnail(
                str(image_path), stat.st_mtime_ns, stat.st_size
            )
            return Response(
                content=content,
                media_type="image/jpeg",
                headers={"Cache-Control": "private, max-age=300"},
            )
    except (OSError, Image.DecompressionBombError, ValueError):
        raise HTTPException(status_code=404, detail="Image not found")

    return FileResponse(
        image_path,
        media_type=mimetypes.guess_type(image_path.name)[0] or "application/octet-stream",
        headers={"Cache-Control": "private, max-age=300"},
    )


@app.get("/api/jobs/{job_id}/result")
def download_result(job_id: str, user: dict = Depends(get_current_user)):
    job = get_owned_job(job_id, user)
    path = RESULTS_DIR / job["id"] / "result.zip"
    if job["status"] != "COMPLETED" or not path.exists():
        raise HTTPException(status_code=409, detail="Results are not ready")
    return FileResponse(
        path, media_type="application/zip", filename=f"job-{job['id']}-result.zip"
    )