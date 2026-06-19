from flask import (
    Flask,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)
import base64
import binascii
import io
import importlib.util
import math
import os
import re
import sqlite3
import shutil
from datetime import datetime
from functools import wraps

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(dotenv_path=None, override=False, *_args, **_kwargs):
        env_path = dotenv_path or os.path.join(os.path.dirname(__file__), ".env")
        if not os.path.exists(env_path):
            return False

        loaded = False
        with open(env_path, "r", encoding="utf-8") as env_file:
            for raw_line in env_file:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue

                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if not key:
                    continue

                if override or key not in os.environ:
                    os.environ[key] = value
                    loaded = True

        return loaded

try:
    from flask_mail import Mail, Message
except ImportError:
    Mail = None
    Message = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from google import genai
except ImportError:
    genai = None

try:
    from google.auth.transport.requests import Request as GoogleAuthRequest
    from google.oauth2 import id_token as google_id_token
except ImportError:
    GoogleAuthRequest = None
    google_id_token = None

from PIL import Image, ImageFilter, ImageStat, UnidentifiedImageError
import pytesseract
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

load_dotenv()

MPL_CONFIG_DIR = os.path.join(os.path.dirname(__file__), "matplotlib-cache")
os.makedirs(MPL_CONFIG_DIR, exist_ok=True)
os.environ["MPLCONFIGDIR"] = MPL_CONFIG_DIR


def configure_tesseract():
    configured_path = os.environ.get("TESSERACT_CMD", "").strip()
    if configured_path:
        pytesseract.pytesseract.tesseract_cmd = configured_path
        return

    discovered_path = shutil.which("tesseract")
    if discovered_path:
        pytesseract.pytesseract.tesseract_cmd = discovered_path
        return

    default_windows_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(default_windows_path):
        pytesseract.pytesseract.tesseract_cmd = default_windows_path


configure_tesseract()


# Flask application setup
app = Flask(__name__)
application = app
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "change-this-secret-key")
app.config["UPLOAD_FOLDER"] = os.path.join(app.root_path, "uploads")
app.config["DATABASE_PATH"] = os.path.join(app.root_path, "database.db")
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", "12")) * 1024 * 1024
app.config["ALLOWED_EXTENSIONS"] = {"png", "jpg", "jpeg", "bmp", "tiff", "webp"}
app.config["MAIL_SERVER"] = os.environ.get("MAIL_SERVER", "smtp.gmail.com")
app.config["MAIL_PORT"] = int(os.environ.get("MAIL_PORT", "587"))
app.config["MAIL_USERNAME"] = os.environ.get("MAIL_USERNAME", "").strip()
app.config["MAIL_PASSWORD"] = os.environ.get("MAIL_PASSWORD", "").strip()
app.config["MAIL_DEFAULT_SENDER"] = os.environ.get("MAIL_DEFAULT_SENDER", app.config["MAIL_USERNAME"]).strip()
app.config["ADMIN_EMAIL"] = os.environ.get("ADMIN_EMAIL", "").strip()
app.config["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "").strip()
app.config["OPENAI_MODEL"] = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini").strip()
app.config["GEMINI_API_KEY"] = os.environ.get("GEMINI_API_KEY", os.environ.get("GOOGLE_API_KEY", "")).strip()
app.config["GEMINI_MODEL"] = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
app.config["GOOGLE_CLIENT_ID"] = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
app.config["SHOW_OCR_TEXT"] = env_flag("SHOW_OCR_TEXT", False) if "env_flag" in globals() else False
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

FLASH_CATEGORY_TO_BOOTSTRAP = {
    "success": "success",
    "error": "danger",
    "warning": "warning",
    "info": "info",
}


def env_flag(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


app.config["MAIL_USE_TLS"] = env_flag("MAIL_USE_TLS", True)
app.config["MAIL_USE_SSL"] = env_flag("MAIL_USE_SSL", False)
app.config["MAIL_SUPPRESS_SEND"] = env_flag("MAIL_SUPPRESS_SEND", False)
app.config["MAIL_ENABLED"] = env_flag("MAIL_ENABLED", True)
app.config["SHOW_OCR_TEXT"] = env_flag("SHOW_OCR_TEXT", False)
mail = Mail(app) if Mail is not None else None


def get_ssl_context():
    cert_path = os.environ.get("FLASK_SSL_CERT", "").strip()
    key_path = os.environ.get("FLASK_SSL_KEY", "").strip()

    if cert_path or key_path:
        if not cert_path or not key_path:
            raise RuntimeError("Set both FLASK_SSL_CERT and FLASK_SSL_KEY to enable HTTPS with certificate files.")
        if not os.path.exists(cert_path):
            raise RuntimeError(f"SSL certificate file was not found: {cert_path}")
        if not os.path.exists(key_path):
            raise RuntimeError(f"SSL key file was not found: {key_path}")
        return cert_path, key_path

    if env_flag("FLASK_USE_HTTPS", False):
        if importlib.util.find_spec("cryptography") is None:
            raise RuntimeError(
                "HTTPS is enabled, but the 'cryptography' package is not installed. "
                "Install it with '.venv\\Scripts\\python.exe -m pip install cryptography' "
                "or set FLASK_USE_HTTPS=false to run without HTTPS."
            )
        return "adhoc"

    return None


# Database helpers
def get_db_connection():
    connection = sqlite3.connect(app.config["DATABASE_PATH"])
    connection.row_factory = sqlite3.Row
    return connection


def get_db():
    if "db" not in g:
        g.db = get_db_connection()
    return g.db


@app.teardown_appcontext
def close_db(_error):
    connection = g.pop("db", None)
    if connection is not None:
        connection.close()


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error):
    message = (
        f"The uploaded image is too large. Please use a receipt image under "
        f"{app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)} MB."
    )
    if request.endpoint == "upload" and is_logged_in():
        notify(message, "error", persist=False)
        return redirect(url_for("index"))
    return message, 413


def save_notification_record(message, category, user_id=None):
    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute(
        """
        INSERT INTO notifications (user_id, message, type)
        VALUES (?, ?, ?)
        """,
        (user_id, message, category),
    )
    connection.commit()
    connection.close()


def mail_is_ready():
    required_fields = (
        app.config.get("MAIL_USERNAME"),
        app.config.get("MAIL_PASSWORD"),
        app.config.get("MAIL_DEFAULT_SENDER"),
        app.config.get("ADMIN_EMAIL"),
    )
    return bool(app.config.get("MAIL_ENABLED") and mail and Message and all(required_fields))


def format_event_time():
    return datetime.now().strftime("%Y-%m-%d %I:%M %p")


def get_request_ip():
    forwarded_for = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    return forwarded_for or request.remote_addr or "Unknown"


def openai_is_ready():
    return bool(OpenAI and app.config.get("OPENAI_API_KEY"))


def get_openai_client():
    if not openai_is_ready():
        raise RuntimeError("OpenAI is not configured. Set OPENAI_API_KEY in the environment.")
    return OpenAI(api_key=app.config["OPENAI_API_KEY"])


def gemini_is_ready():
    return bool(genai and app.config.get("GEMINI_API_KEY"))


def get_gemini_client():
    if not gemini_is_ready():
        raise RuntimeError("Gemini is not configured. Set GEMINI_API_KEY in the environment.")
    return genai.Client(api_key=app.config["GEMINI_API_KEY"])


def google_login_is_ready():
    return bool(app.config.get("GOOGLE_CLIENT_ID") and GoogleAuthRequest and google_id_token)


def build_admin_email_message(summary, details=None, closing="Please review immediately."):
    lines = [summary, ""]
    for label, value in details or []:
        lines.append(f"{label}: {value}")
    if closing:
        lines.extend(["", closing])
    return "\n".join(lines)


def send_admin_email(subject, message):
    if not mail_is_ready():
        app.logger.warning("Admin email not sent because mail configuration is incomplete or Flask-Mail is unavailable.")
        return False

    try:
        email_message = Message(
            subject=subject,
            recipients=[app.config["ADMIN_EMAIL"]],
            body=message,
        )
        mail.send(email_message)
        return True
    except Exception:
        app.logger.exception("Failed to send admin email.")
        try:
            save_notification_record(f"Admin email delivery failed for: {subject}", "error", session.get("user_id"))
        except sqlite3.Error:
            app.logger.exception("Failed to save admin email failure notification.")
        return False


def notify(message, category="info", *, user_id=None, persist=True, email_subject=None, email_message=None):
    flash(message, category)
    if persist:
        notification_user_id = user_id if user_id is not None else session.get("user_id")
        try:
            save_notification_record(message, category, notification_user_id)
        except sqlite3.Error:
            app.logger.exception("Failed to save notification record.")
            flash("Database error while saving the notification.", "error")

    if email_subject and email_message:
        send_admin_email(email_subject, email_message)


def notify_database_error(action, *, user_id=None, details=None):
    message = f"Database error while {action}. Please try again."
    email_message = build_admin_email_message(
        f"A system/database error occurred while {action}.",
        details=(details or []) + [("Time", format_event_time())],
    )
    notify(
        message,
        "error",
        user_id=user_id,
        persist=True,
        email_subject="System/Database Error",
        email_message=email_message,
    )


def column_exists(cursor, table_name, column_name):
    cursor.execute(f"PRAGMA table_info({table_name})")
    columns = cursor.fetchall()
    return any(column["name"] == column_name for column in columns)


def migrate_users_table(cursor):
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            email TEXT,
            role TEXT NOT NULL DEFAULT 'student'
        )
        """
    )

    if not column_exists(cursor, "users", "email"):
        cursor.execute("ALTER TABLE users ADD COLUMN email TEXT")


def migrate_payments_table(cursor):
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS payments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            amount TEXT NOT NULL,
            reference TEXT UNIQUE NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    if not column_exists(cursor, "payments", "created_at"):
        cursor.execute("ALTER TABLE payments ADD COLUMN created_at TEXT")
        cursor.execute(
            """
            UPDATE payments
            SET created_at = COALESCE(created_at, ?)
            """,
            (datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),),
        )


def migrate_receipt_verifications_table(cursor):
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS receipt_verifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            predicted_status TEXT NOT NULL,
            amount_detected INTEGER NOT NULL DEFAULT 0,
            reference_detected INTEGER NOT NULL DEFAULT 0,
            payment_matched INTEGER NOT NULL DEFAULT 0,
            valid_payment_matched INTEGER NOT NULL DEFAULT 0,
            bank_details_present INTEGER NOT NULL DEFAULT 0,
            blurry_image INTEGER NOT NULL DEFAULT 0,
            screenshot_like INTEGER NOT NULL DEFAULT 0,
            duplicate_reference INTEGER NOT NULL DEFAULT 0,
            issue_count INTEGER NOT NULL DEFAULT 0,
            amount_candidate_count INTEGER NOT NULL DEFAULT 0,
            reference_candidate_count INTEGER NOT NULL DEFAULT 0,
            text_length INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def migrate_notifications_table(cursor):
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            message TEXT NOT NULL,
            type TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
        """
    )

def init_db():
    connection = get_db_connection()
    cursor = connection.cursor()
    migrate_users_table(cursor)
    migrate_payments_table(cursor)
    migrate_receipt_verifications_table(cursor)
    migrate_notifications_table(cursor)
    connection.commit()
    connection.close()


def ensure_default_admin():
    admin_username = os.environ.get("DEFAULT_ADMIN_USERNAME", "admin").strip()
    admin_password = os.environ.get("DEFAULT_ADMIN_PASSWORD", "admin123")

    if not admin_username or find_user_by_username(admin_username):
        return

    create_user(admin_username, admin_password, role="admin")


# Authentication and session helpers
def is_logged_in():
    return "user_id" in session


def is_admin():
    return session.get("role") == "admin"


def login_required(view_func):
    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        if not is_logged_in():
            notify("Please sign in to continue.", "warning", persist=False)
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped_view


def role_required(required_role):
    def decorator(view_func):
        @wraps(view_func)
        def wrapped_view(*args, **kwargs):
            if not is_logged_in():
                notify("Please sign in to continue.", "warning", persist=False)
                return redirect(url_for("login"))
            if session.get("role") != required_role:
                notify("You do not have permission to access that page.", "error", persist=False)
                return redirect(url_for("index"))
            return view_func(*args, **kwargs)

        return wrapped_view

    return decorator


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]


def extension_from_mime(mime_type):
    mime_map = {
        "image/png": "png",
        "image/jpeg": "jpg",
        "image/webp": "webp",
        "image/bmp": "bmp",
        "image/tiff": "tiff",
    }
    return mime_map.get((mime_type or "").lower())


def save_camera_capture(data_url):
    if not data_url:
        raise ValueError("Missing camera image data.")

    match = re.match(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", data_url)
    if not match:
        raise ValueError("Camera image format is invalid.")

    mime_type, encoded_data = match.groups()
    extension = extension_from_mime(mime_type)
    if not extension or extension not in app.config["ALLOWED_EXTENSIONS"]:
        raise ValueError("Unsupported camera image type.")

    try:
        image_bytes = base64.b64decode(encoded_data, validate=True)
    except binascii.Error as error:
        raise ValueError("Camera image data could not be decoded.") from error

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    filename = f"{timestamp}_camera_capture.{extension}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    with open(filepath, "wb") as image_file:
        image_file.write(image_bytes)

    return filename, filepath


def save_uploaded_receipt(uploaded_file):
    if uploaded_file and uploaded_file.filename:
        if not allowed_file(uploaded_file.filename):
            raise ValueError("Unsupported file type. Upload PNG, JPG, JPEG, BMP, TIFF, or WEBP.")

        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        filename = f"{timestamp}_{secure_filename(uploaded_file.filename)}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        uploaded_file.save(filepath)
        return filename, filepath

    camera_image = request.form.get("camera_image", "").strip()
    if camera_image:
        return save_camera_capture(camera_image)

    raise ValueError("Please choose a receipt image or capture one with the camera.")


def create_user(username, password, role="student", email=None):
    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute(
        "INSERT INTO users (username, password, role, email) VALUES (?, ?, ?, ?)",
        (username, generate_password_hash(password), role, email),
    )
    connection.commit()
    connection.close()


def find_user_by_username(username):
    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
    user = cursor.fetchone()
    connection.close()
    return user


def find_user_by_email(email):
    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
    user = cursor.fetchone()
    connection.close()
    return user


def build_unique_username(base_username):
    candidate = re.sub(r"[^a-zA-Z0-9_.-]", "", (base_username or "").strip())[:40] or "google_user"
    unique_username = candidate
    suffix = 1
    while find_user_by_username(unique_username):
        unique_username = f"{candidate}_{suffix}"
        suffix += 1
    return unique_username


def find_or_create_google_user(email, display_name=""):
    if not email:
        raise ValueError("Google account email is required.")

    existing_user = find_user_by_email(email)
    if existing_user:
        return existing_user

    base_username = display_name.strip() or email.split("@", 1)[0]
    username = build_unique_username(base_username)
    create_user(username, os.urandom(24).hex(), role="student", email=email)
    return find_user_by_email(email)


def verify_password(user_row, password):
    stored_password = user_row["password"]
    if stored_password.startswith("pbkdf2:") or stored_password.startswith("scrypt:"):
        return check_password_hash(stored_password, password)
    if stored_password == password:
        connection = get_db_connection()
        cursor = connection.cursor()
        cursor.execute(
            "UPDATE users SET password = ? WHERE id = ?",
            (generate_password_hash(password), user_row["id"]),
        )
        connection.commit()
        connection.close()
        return True
    return False


init_db()
ensure_default_admin()


# OCR and validation helpers
def normalize_amount(value):
    cleaned = re.sub(r"[^\d.,]", "", (value or "").strip())
    if not cleaned:
        return None

    if cleaned.count(",") > 1 and cleaned.count(".") == 0:
        cleaned = cleaned.replace(",", "")
    elif cleaned.count(".") > 1 and cleaned.count(",") == 0:
        cleaned = cleaned.replace(".", "")
    elif cleaned.count(",") == 1 and cleaned.count(".") == 0:
        integer, fraction = cleaned.split(",", 1)
        if len(fraction) == 2:
            cleaned = f"{integer}.{fraction}"
        else:
            cleaned = cleaned.replace(",", "")
    elif cleaned.count(".") == 1 and cleaned.count(",") > 0:
        if cleaned.index(",") < cleaned.index("."):
            cleaned = cleaned.replace(",", "")
        else:
            cleaned = cleaned.replace(".", "").replace(",", ".")
    else:
        cleaned = cleaned.replace(",", "")

    try:
        return f"{float(cleaned):.2f}"
    except ValueError:
        return None


def normalize_reference(value):
    cleaned = re.sub(r"[^A-Z0-9]", "", (value or "").upper())
    return cleaned or None


def detect_amount_format_issues(text):
    issues = []
    raw_matches = re.findall(r"(?<![A-Z0-9])([0-9][0-9.,]{1,}[0-9])(?![A-Z0-9])", text)
    for raw_value in raw_matches:
        normalized = normalize_amount(raw_value)
        if normalized is None:
            issues.append(f"Unreadable amount format: {raw_value}")
            continue
        if raw_value.count(",") > 0 and raw_value.count(".") > 0 and raw_value.index(",") > raw_value.index("."):
            issues.append("Receipt amount appears in a non-standard format (e.g. 1.000,00).")
        elif raw_value.count(",") > 0 and len(raw_value.split(",")[-1]) != 2 and raw_value.count(".") == 0:
            issues.append("Receipt amount uses comma separators inconsistently.")
    return list(dict.fromkeys(issues))


def has_bank_details(text):
    bank_terms = [
        "bank",
        "branch",
        "ifsc",
        "account",
        "a/c",
        "iban",
        "swift",
        "branch code",
        "bank code",
        "transaction",
        "payment",
    ]
    normalized = (text or "").lower()
    return any(term in normalized for term in bank_terms)


def is_screenshot_like(filename, text):
    if filename and "screenshot" in filename.lower():
        return True
    screenshot_indicators = [
        r"\bbattery\b",
        r"\bwifi\b",
        r"\bnetwork\b",
        r"\bnotification\b",
        r"\bcarrier\b",
        r"\bmobile data\b",
        r"\bbluetooth\b",
    ]
    for indicator in screenshot_indicators:
        if re.search(indicator, text, flags=re.IGNORECASE):
            return True
    return False


def is_blurry_image(image_path):
    image = Image.open(image_path).convert("L")
    edges = image.filter(ImageFilter.FIND_EDGES)
    stat = ImageStat.Stat(edges)
    variance = stat.var[0]
    return variance < 120


def find_duplicate_reference_in_session(reference):
    normalized = normalize_reference(reference)
    if not normalized:
        return False
    history = session.get("verified_references", [])
    return normalized in history


def register_verified_reference(reference):
    normalized = normalize_reference(reference)
    if not normalized:
        return
    history = session.get("verified_references", [])
    if normalized not in history:
        history.append(normalized)
    session["verified_references"] = history


def preprocess_receipt_image(image_path):
    image = Image.open(image_path).convert("L")
    image = image.point(lambda pixel: 255 if pixel > 160 else 0)
    image = image.resize((image.width * 2, image.height * 2))
    return image


def amount_context_score(line_text, raw_value):
    score = 0
    normalized_line = line_text.lower()
    normalized_value = normalize_amount(raw_value)

    if re.fullmatch(r"(?:\d{4}|\d{1,2})[.,/-](?:\d{1,2})[.,/-](?:\d{1,2}|\d{4})", raw_value):
        return -10

    amount_labels = (
        "trans amount",
        "transaction amount",
        "transfer amount",
        "amount",
        "total",
        "paid",
        "payment",
        "fee",
        "deposit",
        "lkr",
        "rs",
    )
    if any(label in normalized_line for label in ("trans amount", "transaction amount", "transfer amount")):
        score += 12

    priority_keywords = amount_labels
    if any(keyword in normalized_line for keyword in priority_keywords):
        score += 6

    if re.search(r"\b(?:lkr|rs\.?)\s*" + re.escape(raw_value), line_text, flags=re.IGNORECASE):
        score += 6

    if re.search(
        r"(trans(?:action|fer)?\s+amount|amount|total|paid|payment|fee)\s*[:\-]?\s*" + re.escape(raw_value),
        line_text,
        flags=re.IGNORECASE,
    ):
        score += 8

    negative_keywords = (
        "available balance",
        "ledger balance",
        "closing balance",
        "balance",
        "daily limit",
        "maximum",
        "min",
        "max",
    )
    if any(keyword in normalized_line for keyword in negative_keywords):
        score -= 8

    if re.search(r"(date|time|tel|phone|mobile|invoice|ref|reference)", normalized_line):
        score -= 4

    if raw_value.count(".") == 0 and raw_value.count(",") == 0 and len(re.sub(r"\D", "", raw_value)) >= 6:
        score -= 3

    if normalized_value:
        amount_number = float(normalized_value)
        if amount_number >= 100:
            score += 2
        if amount_number >= 1000:
            score += 1
        if amount_number >= 100000 and "trans amount" not in normalized_line and "transaction amount" not in normalized_line:
            score -= 6
        elif amount_number >= 50000 and "trans amount" not in normalized_line and "transaction amount" not in normalized_line:
            score -= 3

    return score


def extract_amount_candidates(text):
    pattern = re.compile(
        r"(?<![A-Z0-9])(?:RS\.?|LKR)?\s*([0-9][0-9.,]*[0-9])(?![A-Z0-9])",
        flags=re.IGNORECASE,
    )
    candidate_scores = {}

    for line in (text or "").splitlines():
        for raw_value in pattern.findall(line):
            normalized = normalize_amount(raw_value)
            if not normalized or float(normalized) <= 0:
                continue
            score = amount_context_score(line, raw_value)
            if score < 0:
                continue
            candidate_scores[normalized] = max(candidate_scores.get(normalized, -999), score)

    if not candidate_scores:
        for raw_value in pattern.findall(text or ""):
            normalized = normalize_amount(raw_value)
            if normalized and float(normalized) > 0:
                candidate_scores[normalized] = max(candidate_scores.get(normalized, -999), 0)

    ranked_candidates = sorted(
        candidate_scores.items(),
        key=lambda item: (-item[1], -float(item[0]), item[0]),
    )
    return [value for value, _score in ranked_candidates]


def extract_reference_candidates(text):
    normalized_text = re.sub(r"[^A-Z0-9\s]", " ", text.upper())
    matches = re.findall(r"\b[A-Z0-9]{6,20}\b", normalized_text)
    candidates = []
    for raw_value in matches:
        normalized = normalize_reference(raw_value)
        if normalized and re.search(r"[A-Z]", normalized) and re.search(r"\d", normalized):
            candidates.append(normalized)
    return list(dict.fromkeys(candidates))


def extract_receipt_details(image_path):
    processed_image = preprocess_receipt_image(image_path)
    original_image = Image.open(image_path)
    ocr_variants = [
        pytesseract.image_to_string(original_image, config="--psm 6"),
        pytesseract.image_to_string(processed_image, config="--psm 6"),
        pytesseract.image_to_string(processed_image, config="--psm 11"),
    ]

    combined_text = "\n".join(text.strip() for text in ocr_variants if text.strip())
    amount_candidates = extract_amount_candidates(combined_text)
    reference_candidates = extract_reference_candidates(combined_text)

    return {
        "text": combined_text or "No readable text was detected.",
        "amount_candidates": amount_candidates,
        "reference_candidates": reference_candidates,
    }


def find_matching_payment(amount_candidates, reference_candidates):
    if not amount_candidates or not reference_candidates:
        return None

    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute("SELECT * FROM payments")
    rows = cursor.fetchall()
    connection.close()

    normalized_amounts = {normalize_amount(value) for value in amount_candidates}
    normalized_references = {normalize_reference(value) for value in reference_candidates}

    for row in rows:
        if normalize_amount(row["amount"]) in normalized_amounts and normalize_reference(row["reference"]) in normalized_references:
            return row
    return None


def classify_receipt(amount_candidates, reference_candidates, matched_payment, issues):
    issue_message = "".join([f"{item} " for item in issues])
    if not amount_candidates or not reference_candidates:
        return "SUSPICIOUS", "Key payment fields could not be extracted from the receipt."

    if matched_payment and matched_payment["status"] == "VALID":
        if issues:
            return "SUSPICIOUS", f"Receipt matched a valid payment record, but additional anomalies were detected: {'; '.join(issues)}"
        return "ACCESS GRANTED", "Receipt data matched a valid payment record."

    if matched_payment:
        note = f"Receipt matched a payment record, but its database status is {matched_payment['status']}." 
        if issues:
            note += f" Additional anomalies were detected: {'; '.join(issues)}"
        return "ACCESS DENIED", note

    if issues:
        return "SUSPICIOUS", f"Extracted receipt details did not match any payment record and anomalies were detected: {'; '.join(issues)}"

    return "ACCESS DENIED", "Extracted receipt details did not match any payment record."


def build_ml_feature_map(
    text,
    amount_candidates,
    reference_candidates,
    matched_payment,
    filename,
    issues,
    bank_details_present,
    blurry_image,
    screenshot_like,
    duplicate_reference,
):
    return {
        "filename": filename,
        "amount_detected": int(bool(amount_candidates)),
        "reference_detected": int(bool(reference_candidates)),
        "payment_matched": int(bool(matched_payment)),
        "valid_payment_matched": int(bool(matched_payment and matched_payment["status"] == "VALID")),
        "bank_details_present": int(bank_details_present),
        "blurry_image": int(blurry_image),
        "screenshot_like": int(screenshot_like),
        "duplicate_reference": int(duplicate_reference),
        "issue_count": len(issues),
        "amount_candidate_count": len(amount_candidates),
        "reference_candidate_count": len(reference_candidates),
        "text_length": len((text or "").strip()),
    }


def feature_vector_from_map(feature_map):
    text_scale = min(feature_map["text_length"], 1200) / 1200
    return [
        feature_map["amount_detected"],
        feature_map["reference_detected"],
        feature_map["payment_matched"],
        feature_map["valid_payment_matched"],
        feature_map["bank_details_present"],
        feature_map["blurry_image"],
        feature_map["screenshot_like"],
        feature_map["duplicate_reference"],
        min(feature_map["issue_count"], 6) / 6,
        min(feature_map["amount_candidate_count"], 5) / 5,
        min(feature_map["reference_candidate_count"], 5) / 5,
        text_scale,
    ]


def build_seed_training_samples():
    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute("SELECT status FROM payments")
    rows = cursor.fetchall()
    connection.close()

    samples = []
    for row in rows:
        is_valid = row["status"] == "VALID"
        feature_map = {
            "amount_detected": 1,
            "reference_detected": 1,
            "payment_matched": 1,
            "valid_payment_matched": int(is_valid),
            "bank_details_present": 1,
            "blurry_image": 0,
            "screenshot_like": 0,
            "duplicate_reference": 0,
            "issue_count": 0 if is_valid else 2,
            "amount_candidate_count": 1,
            "reference_candidate_count": 1,
            "text_length": 240 if is_valid else 140,
        }
        samples.append(
            {
                "label": "ACCESS GRANTED" if is_valid else "ACCESS DENIED",
                "vector": feature_vector_from_map(feature_map),
            }
        )

    return samples


def build_verification_training_samples():
    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute(
        """
        SELECT
            predicted_status,
            amount_detected,
            reference_detected,
            payment_matched,
            valid_payment_matched,
            bank_details_present,
            blurry_image,
            screenshot_like,
            duplicate_reference,
            issue_count,
            amount_candidate_count,
            reference_candidate_count,
            text_length
        FROM receipt_verifications
        ORDER BY id DESC
        LIMIT 250
        """
    )
    rows = cursor.fetchall()
    connection.close()

    samples = []
    for row in rows:
        feature_map = dict(row)
        samples.append(
            {
                "label": row["predicted_status"],
                "vector": feature_vector_from_map(feature_map),
            }
        )
    return samples


def calculate_distance(left_vector, right_vector):
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(left_vector, right_vector)))


def predict_receipt_ml(feature_map):
    training_samples = build_seed_training_samples() + build_verification_training_samples()
    if not training_samples:
        fallback_label = "ACCESS GRANTED" if feature_map["valid_payment_matched"] else "SUSPICIOUS"
        return {
            "label": fallback_label,
            "confidence": 0.5,
            "training_samples": 0,
            "neighbor_count": 0,
        }

    target_vector = feature_vector_from_map(feature_map)
    ranked_neighbors = sorted(
        training_samples,
        key=lambda sample: calculate_distance(target_vector, sample["vector"]),
    )
    neighbor_count = min(5, len(ranked_neighbors))
    neighbors = ranked_neighbors[:neighbor_count]

    scores = {}
    total_weight = 0.0
    for neighbor in neighbors:
        distance = calculate_distance(target_vector, neighbor["vector"])
        weight = 1 / (distance + 0.05)
        total_weight += weight
        scores[neighbor["label"]] = scores.get(neighbor["label"], 0.0) + weight

    predicted_label, predicted_weight = max(scores.items(), key=lambda item: item[1])
    confidence = predicted_weight / total_weight if total_weight else 0.0
    return {
        "label": predicted_label,
        "confidence": round(confidence, 2),
        "training_samples": len(training_samples),
        "neighbor_count": neighbor_count,
    }


def merge_rule_and_ml_decisions(rule_status, rule_note, ml_prediction, issues):
    ml_label = ml_prediction["label"]
    ml_confidence = ml_prediction["confidence"]

    if rule_status == "ACCESS GRANTED" and ml_label != "ACCESS GRANTED" and ml_confidence >= 0.7:
        return (
            "SUSPICIOUS",
            f"{rule_note} The machine-learning verifier flagged this receipt for manual review with {int(ml_confidence * 100)}% confidence."
        )

    if rule_status == "ACCESS DENIED" and ml_label == "ACCESS GRANTED" and not issues and ml_confidence >= 0.75:
        return (
            "SUSPICIOUS",
            f"{rule_note} The machine-learning verifier found it unusually close to previously valid receipts with {int(ml_confidence * 100)}% confidence."
        )

    if rule_status == "SUSPICIOUS" and ml_label == "ACCESS DENIED" and ml_confidence >= 0.7:
        return (
            "SUSPICIOUS",
            f"{rule_note} The machine-learning verifier also leaned toward denial with {int(ml_confidence * 100)}% confidence."
        )

    return rule_status, rule_note


def save_receipt_verification(feature_map, predicted_status):
    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute(
        """
        INSERT INTO receipt_verifications (
            filename,
            predicted_status,
            amount_detected,
            reference_detected,
            payment_matched,
            valid_payment_matched,
            bank_details_present,
            blurry_image,
            screenshot_like,
            duplicate_reference,
            issue_count,
            amount_candidate_count,
            reference_candidate_count,
            text_length
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            feature_map["filename"],
            predicted_status,
            feature_map["amount_detected"],
            feature_map["reference_detected"],
            feature_map["payment_matched"],
            feature_map["valid_payment_matched"],
            feature_map["bank_details_present"],
            feature_map["blurry_image"],
            feature_map["screenshot_like"],
            feature_map["duplicate_reference"],
            feature_map["issue_count"],
            feature_map["amount_candidate_count"],
            feature_map["reference_candidate_count"],
            feature_map["text_length"],
        ),
    )
    connection.commit()
    connection.close()


def build_verification_payload(status, note, amount, reference, text, filename, matched_payment, issues, ml_prediction):
    return {
        "status": status,
        "verification_note": note,
        "amount": f"LKR {amount}" if amount not in {"Unknown", ""} else amount,
        "reference": reference,
        "text": text,
        "filename": filename,
        "student_id": matched_payment["student_id"] if matched_payment else "Not matched",
        "database_status": matched_payment["status"] if matched_payment else "Not matched",
        "issues": issues,
        "ml_prediction": ml_prediction,
        "verified_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "verified_by": session.get("username", "Unknown user"),
    }


def generate_status_chart(valid_count, invalid_count):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart_path = os.path.join(app.root_path, "static", "chart.png")
    plt.figure(figsize=(7, 4))
    colors = ["#22c55e", "#ef4444"]
    plt.bar(["Valid", "Invalid"], [valid_count, invalid_count], color=colors, width=0.55)
    plt.title("Valid vs Invalid Payments")
    plt.ylabel("Count")
    plt.grid(axis="y", alpha=0.15)
    plt.tight_layout()
    plt.savefig(chart_path, dpi=150, facecolor="#0f172a")
    plt.close()
    return chart_path


def fetch_dashboard_metrics(search_term="", status_filter=""):
    connection = get_db_connection()
    cursor = connection.cursor()

    query = "SELECT * FROM payments WHERE 1=1"
    params = []

    if search_term:
        query += " AND (student_id LIKE ? OR reference LIKE ? OR amount LIKE ?)"
        wildcard = f"%{search_term}%"
        params.extend([wildcard, wildcard, wildcard])

    if status_filter:
        query += " AND status = ?"
        params.append(status_filter)

    query += " ORDER BY datetime(created_at) DESC, id DESC"
    cursor.execute(query, params)
    payments = cursor.fetchall()

    cursor.execute("SELECT COUNT(*) AS total FROM payments")
    total_payments = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS count FROM payments WHERE status = 'VALID'")
    valid_payments = cursor.fetchone()["count"]

    cursor.execute("SELECT COUNT(*) AS count FROM payments WHERE status != 'VALID'")
    invalid_payments = cursor.fetchone()["count"]

    connection.close()
    return payments, total_payments, valid_payments, invalid_payments


@app.context_processor
def inject_user_context():
    return {
        "current_user": session.get("username"),
        "current_role": session.get("role"),
        "is_logged_in": is_logged_in(),
        "is_admin_user": is_admin(),
        "flash_category_map": FLASH_CATEGORY_TO_BOOTSTRAP,
        "google_login_enabled": google_login_is_ready(),
        "google_client_id": app.config.get("GOOGLE_CLIENT_ID"),
        "show_ocr_text": app.config.get("SHOW_OCR_TEXT", False),
    }


# Authentication routes
@app.route("/login", methods=["GET", "POST"])
@app.route("/signin", methods=["GET", "POST"])
def login():
    if is_logged_in():
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            notify("Username and password are required.", "warning", persist=False)
            return render_template("login.html")

        try:
            user = find_user_by_username(username)
            if not user or not verify_password(user, password):
                notify(
                    "Invalid username or password.",
                    "error",
                    email_subject="Failed Login Attempt",
                    email_message=build_admin_email_message(
                        "A failed login attempt was detected.",
                        [
                            ("Username", username or "Not provided"),
                            ("IP Address", get_request_ip()),
                            ("Time", format_event_time()),
                        ],
                    ),
                )
                return render_template("login.html")
        except sqlite3.Error:
            notify_database_error(
                "authenticating your account",
                details=[
                    ("Username", username or "Not provided"),
                    ("IP Address", get_request_ip()),
                ],
            )
            return render_template("login.html"), 500

        session.clear()
        session["user_id"] = user["id"]
        session["username"] = user["username"]
        session["role"] = user["role"]
        notify(
            "Login successful.",
            "success",
            user_id=user["id"],
            email_subject="Successful Login",
            email_message=build_admin_email_message(
                "A user signed in successfully.",
                [
                    ("User ID", user["id"]),
                    ("Username", user["username"]),
                    ("Role", user["role"]),
                    ("IP Address", get_request_ip()),
                    ("Time", format_event_time()),
                ],
            ),
        )
        return redirect(url_for("index"))

    return render_template("login.html")


@app.route("/auth/google", methods=["POST"])
def google_login():
    if is_logged_in():
        return jsonify({"ok": True, "redirect": url_for("index")})

    if not google_login_is_ready():
        return jsonify({"ok": False, "message": "Google login is not configured yet."}), 503

    payload = request.get_json(silent=True) or {}
    credential = (payload.get("credential") or "").strip()
    if not credential:
        return jsonify({"ok": False, "message": "Missing Google credential."}), 400

    try:
        token_info = google_id_token.verify_oauth2_token(
            credential,
            GoogleAuthRequest(),
            app.config["GOOGLE_CLIENT_ID"],
        )
        email = (token_info.get("email") or "").strip().lower()
        email_verified = bool(token_info.get("email_verified"))
        display_name = (token_info.get("name") or "").strip()
        if not email or not email_verified:
            return jsonify({"ok": False, "message": "Google account email could not be verified."}), 400

        user = find_or_create_google_user(email, display_name)
    except ValueError as error:
        return jsonify({"ok": False, "message": str(error)}), 400
    except sqlite3.Error:
        notify_database_error(
            "signing in with Google",
            details=[("Email", payload.get("email", "Not provided")), ("IP Address", get_request_ip())],
        )
        return jsonify({"ok": False, "message": "Database error while signing in with Google."}), 500
    except Exception:
        app.logger.exception("Google login failed.")
        return jsonify({"ok": False, "message": "Google login could not be completed."}), 400

    session.clear()
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    session["role"] = user["role"]
    notify(
        "Google login successful.",
        "success",
        user_id=user["id"],
        email_subject="Successful Google Login",
        email_message=build_admin_email_message(
            "A user signed in with Google successfully.",
            [
                ("User ID", user["id"]),
                ("Username", user["username"]),
                ("Email", user["email"] or email),
                ("Role", user["role"]),
                ("IP Address", get_request_ip()),
                ("Time", format_event_time()),
            ],
        ),
    )
    return jsonify({"ok": True, "redirect": url_for("index")})


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if is_logged_in():
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if len(username) < 3:
            notify("Username must be at least 3 characters long.", "warning", persist=False)
            return render_template("signup.html")
        if len(password) < 4:
            notify("Password must be at least 4 characters long.", "warning", persist=False)
            return render_template("signup.html")
        if password != confirm_password:
            notify("Passwords do not match.", "error", persist=False)
            return render_template("signup.html")
        try:
            if find_user_by_username(username):
                notify("That username is already taken.", "error", persist=False)
                return render_template("signup.html")

            create_user(username, password)
            created_user = find_user_by_username(username)
        except sqlite3.Error:
            notify_database_error(
                "creating your account",
                details=[
                    ("Username", username),
                    ("IP Address", get_request_ip()),
                ],
            )
            return render_template("signup.html"), 500

        notify(
            "Registration successful. Please sign in.",
            "success",
            user_id=created_user["id"] if created_user else None,
            email_subject="New User Registration",
            email_message=build_admin_email_message(
                "A new user has registered.",
                [
                    ("User ID", created_user["id"] if created_user else "Unknown"),
                    ("Username", username),
                    ("Role", created_user["role"] if created_user else "student"),
                    ("Time", format_event_time()),
                ],
            ),
        )
        return redirect(url_for("login"))

    return render_template("signup.html")


@app.route("/logout")
@login_required
def logout():
    user_id = session.get("user_id")
    username = session.get("username", "Unknown user")
    session.clear()
    notify(
        "Logout successful.",
        "info",
        user_id=user_id,
        email_subject="User Logout",
        email_message=build_admin_email_message(
            "A user logged out of the system.",
            [
                ("User ID", user_id or "Unknown"),
                ("Username", username),
                ("Time", format_event_time()),
            ],
            closing="This is an informational alert.",
        ),
    )
    return redirect(url_for("login"))


# Student routes
@app.route("/")
@login_required
def index():
    try:
        connection = get_db_connection()
        cursor = connection.cursor()
        cursor.execute("SELECT COUNT(*) AS count FROM payments WHERE status = 'VALID'")
        valid_count = cursor.fetchone()["count"]
        cursor.execute("SELECT COUNT(*) AS count FROM payments")
        total_count = cursor.fetchone()["count"]

        current_user = session.get("username")
        cursor.execute(
            """
            SELECT * FROM payments
            WHERE student_id = ?
            ORDER BY datetime(created_at) DESC, id DESC
            LIMIT 5
            """,
            (current_user,),
        )
        recent_payments = cursor.fetchall()
        connection.close()
    except sqlite3.Error:
        notify_database_error("loading the dashboard")
        return render_template("index.html", valid_count=0, total_count=0, recent_payments=[]), 500

    return render_template(
        "index.html",
        valid_count=valid_count,
        total_count=total_count,
        recent_payments=recent_payments,
    )


@app.route("/upload", methods=["POST"])
@login_required
def upload():
    current_user_id = session.get("user_id")
    current_username = session.get("username", "Unknown user")

    try:
        filename, filepath = save_uploaded_receipt(request.files.get("receipt"))
    except ValueError as error:
        notify(str(error), "error", persist=False)
        return redirect(url_for("index"))

    notify(
        "Receipt uploaded successfully.",
        "success",
        user_id=current_user_id,
        email_subject="Payment Receipt Upload",
        email_message=build_admin_email_message(
            "A payment receipt was uploaded.",
            [
                ("User ID", current_user_id or "Unknown"),
                ("Username", current_username),
                ("Receipt File", filename),
                ("Time", format_event_time()),
            ],
        ),
    )

    try:
        receipt_details = extract_receipt_details(filepath)
    except pytesseract.TesseractNotFoundError:
        notify(
            "OCR processing failure: Tesseract OCR is not installed or not reachable on this machine.",
            "error",
            user_id=current_user_id,
            email_subject="OCR Extraction Failure",
            email_message=build_admin_email_message(
                "OCR failed because Tesseract OCR is not installed or not reachable.",
                [
                    ("User ID", current_user_id or "Unknown"),
                    ("Username", current_username),
                    ("Receipt File", filename),
                    ("Time", format_event_time()),
                ],
            ),
        )
        return redirect(url_for("index"))
    except (OSError, UnidentifiedImageError):
        notify(
            "OCR processing failure: the uploaded file could not be processed as an image.",
            "error",
            user_id=current_user_id,
            email_subject="OCR Extraction Failure",
            email_message=build_admin_email_message(
                "OCR failed because the uploaded file could not be processed as an image.",
                [
                    ("User ID", current_user_id or "Unknown"),
                    ("Username", current_username),
                    ("Receipt File", filename),
                    ("Time", format_event_time()),
                ],
            ),
        )
        return redirect(url_for("index"))
    except pytesseract.TesseractError:
        notify(
            "OCR processing failure: the receipt could not be read. Please try a clearer image.",
            "error",
            user_id=current_user_id,
            email_subject="OCR Extraction Failure",
            email_message=build_admin_email_message(
                "OCR failed while reading a receipt image.",
                [
                    ("User ID", current_user_id or "Unknown"),
                    ("Username", current_username),
                    ("Receipt File", filename),
                    ("Time", format_event_time()),
                ],
            ),
        )
        return redirect(url_for("index"))
    except sqlite3.Error:
        notify_database_error(
            "starting receipt verification",
            user_id=current_user_id,
            details=[
                ("Username", current_username),
                ("Receipt File", filename),
            ],
        )
        return redirect(url_for("index"))

    text = receipt_details["text"]
    amount_candidates = receipt_details["amount_candidates"]
    reference_candidates = receipt_details["reference_candidates"]
    try:
        matched_payment = find_matching_payment(amount_candidates, reference_candidates)
    except sqlite3.Error:
        notify_database_error(
            "matching the receipt against payment records",
            user_id=current_user_id,
            details=[
                ("Username", current_username),
                ("Receipt File", filename),
            ],
        )
        return redirect(url_for("index"))

    amount = matched_payment["amount"] if matched_payment else (amount_candidates[0] if amount_candidates else "Unknown")
    display_amount = f"LKR {amount}" if amount != "Unknown" else amount
    reference = reference_candidates[0] if reference_candidates else "Unknown"

    issues = []
    issues.extend(detect_amount_format_issues(text))
    bank_details_present = has_bank_details(text)
    if not bank_details_present:
        issues.append("Bank details are missing or unreadable from the receipt.")
    blurry_image = is_blurry_image(filepath)
    if blurry_image:
        issues.append("Receipt image appears blurry or low contrast.")
    screenshot_like = is_screenshot_like(filename, text)
    if screenshot_like:
        issues.append("Receipt may be a screenshot or digital copy rather than an original printout.")
    duplicate_reference = reference != "Unknown" and find_duplicate_reference_in_session(reference)
    if duplicate_reference:
        issues.append("Duplicate transaction reference detected from a prior verification attempt.")

    feature_map = build_ml_feature_map(
        text=text,
        amount_candidates=amount_candidates,
        reference_candidates=reference_candidates,
        matched_payment=matched_payment,
        filename=filename,
        issues=issues,
        bank_details_present=bank_details_present,
        blurry_image=blurry_image,
        screenshot_like=screenshot_like,
        duplicate_reference=duplicate_reference,
    )

    rule_status, rule_note = classify_receipt(amount_candidates, reference_candidates, matched_payment, issues)
    try:
        ml_prediction = predict_receipt_ml(feature_map)
    except sqlite3.Error:
        notify_database_error(
            "running the machine-learning verification step",
            user_id=current_user_id,
            details=[
                ("Username", current_username),
                ("Receipt File", filename),
            ],
        )
        return redirect(url_for("index"))
    status, verification_note = merge_rule_and_ml_decisions(rule_status, rule_note, ml_prediction, issues)

    register_verified_reference(reference)
    try:
        save_receipt_verification(feature_map, status)
    except sqlite3.Error:
        notify_database_error(
            "saving the verification result",
            user_id=current_user_id,
            details=[
                ("Username", current_username),
                ("Receipt File", filename),
                ("Reference", reference),
            ],
        )
        return redirect(url_for("index"))

    if status == "ACCESS GRANTED":
        notify(
            "Payment verified successfully.",
            "success",
            user_id=current_user_id,
            email_subject="Successful Payment Verification",
            email_message=build_admin_email_message(
                "A payment receipt was verified successfully.",
                [
                    ("Student ID", matched_payment["student_id"] if matched_payment else current_username),
                    ("Reference No", reference),
                    ("Amount", display_amount),
                    ("Receipt File", filename),
                    ("Time", format_event_time()),
                ],
            ),
        )
    elif status == "ACCESS DENIED":
        notify(
            "Access denied. The receipt did not match a valid payment record.",
            "error",
            user_id=current_user_id,
            email_subject="Invalid Payment Detected",
            email_message=build_admin_email_message(
                "An invalid payment receipt was detected.",
                [
                    ("Student ID", matched_payment["student_id"] if matched_payment else current_username),
                    ("Reference No", reference),
                    ("Amount", display_amount),
                    ("Receipt File", filename),
                    ("Time", format_event_time()),
                ],
            ),
        )
    else:
        notify(
            "Suspicious payment detected. Manual review is recommended.",
            "warning",
            user_id=current_user_id,
            email_subject="Suspicious Payment Detected",
            email_message=build_admin_email_message(
                "A suspicious payment receipt was uploaded.",
                [
                    ("Student ID", matched_payment["student_id"] if matched_payment else current_username),
                    ("Reference No", reference),
                    ("Amount", display_amount),
                    ("Receipt File", filename),
                    ("Time", format_event_time()),
                    ("Issues", "; ".join(issues) if issues else "No explicit anomalies recorded"),
                ],
            ),
        )

    session["last_verification"] = build_verification_payload(
        status=status,
        note=verification_note,
        amount=amount,
        reference=reference,
        text=text,
        filename=filename,
        matched_payment=matched_payment,
        issues=issues,
        ml_prediction=ml_prediction,
    )

    return render_template(
        "result.html",
        text=text,
        status=status,
        amount=display_amount,
        reference=reference,
        matched_payment=matched_payment,
        amount_candidates=amount_candidates,
        reference_candidates=reference_candidates,
        verification_note=verification_note,
        uploaded_file=filename,
        issues=issues,
        ml_prediction=ml_prediction,
    )


@app.route("/uploads/<path:filename>")
@login_required
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/download-slip")
@login_required
def download_slip():
    verification = session.get("last_verification")
    if not verification:
        notify("No verification slip is available yet.", "warning", persist=False)
        return redirect(url_for("index"))

    slip_content = (
        f"AI Payment & Hostel Verification Slip\n"
        f"Verified At: {verification['verified_at']}\n"
        f"Verified By: {verification['verified_by']}\n"
        f"Status: {verification['status']}\n"
        f"Amount: {verification['amount']}\n"
        f"Reference: {verification['reference']}\n"
        f"Student ID: {verification['student_id']}\n"
        f"Database Status: {verification['database_status']}\n"
        f"Receipt File: {verification['filename']}\n"
        f"Note: {verification['verification_note']}\n"
    )

    if verification.get('issues'):
        slip_content += "Detected anomalies:\n"
        for issue in verification['issues']:
            slip_content += f"- {issue}\n"

    buffer = io.BytesIO(slip_content.encode("utf-8"))
    buffer.seek(0)
    return send_file(
        buffer,
        as_attachment=True,
        download_name="verification-slip.txt",
        mimetype="text/plain",
    )


# Admin routes
@app.route("/admin")
@role_required("admin")
def admin():
    search_term = request.args.get("q", "").strip()
    status_filter = request.args.get("status", "").strip().upper()
    try:
        payments, total_payments, valid_payments, invalid_payments = fetch_dashboard_metrics(search_term, status_filter)
    except sqlite3.Error:
        notify_database_error("loading the admin dashboard")
        return render_template(
            "admin.html",
            data=[],
            total_payments=0,
            valid_payments=0,
            invalid_payments=0,
            search_term=search_term,
            status_filter=status_filter,
        ), 500

    return render_template(
        "admin.html",
        data=payments,
        total_payments=total_payments,
        valid_payments=valid_payments,
        invalid_payments=invalid_payments,
        search_term=search_term,
        status_filter=status_filter,
    )


@app.route("/chart")
@role_required("admin")
def chart():
    try:
        connection = get_db_connection()
        cursor = connection.cursor()
        cursor.execute("SELECT COUNT(*) AS count FROM payments WHERE status = 'VALID'")
        valid_payments = cursor.fetchone()["count"]
        cursor.execute("SELECT COUNT(*) AS count FROM payments WHERE status != 'VALID'")
        invalid_payments = cursor.fetchone()["count"]
        connection.close()
    except sqlite3.Error:
        notify_database_error("loading the analytics chart")
        return redirect(url_for("admin"))

    generate_status_chart(valid_payments, invalid_payments)
    return render_template(
        "chart.html",
        valid_payments=valid_payments,
        invalid_payments=invalid_payments,
    )


if __name__ == "__main__":
    debug_mode = env_flag("FLASK_DEBUG", True)
    host = os.environ.get("FLASK_HOST", "0.0.0.0")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    ssl_context = get_ssl_context()
    protocol = "https" if ssl_context else "http"

    print(f"Starting server at {protocol}://{host}:{port}")
    app.run(
        host=host,
        port=port,
        debug=debug_mode,
        use_reloader=False,
        ssl_context=ssl_context,
    )
