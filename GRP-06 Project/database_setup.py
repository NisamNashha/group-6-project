import os
import sqlite3
from datetime import datetime


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, "database.db")


def get_db():
    return sqlite3.connect("database.db")


def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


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
    connection = get_connection()
    cursor = connection.cursor()
    migrate_users_table(cursor)
    migrate_payments_table(cursor)
    migrate_receipt_verifications_table(cursor)
    migrate_notifications_table(cursor)
    connection.commit()
    connection.close()


if __name__ == "__main__":
    init_db()
    print(f"Database setup completed: {DATABASE_PATH}")
