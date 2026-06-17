import sqlite3
from pathlib import Path
from datetime import datetime
from werkzeug.security import generate_password_hash

BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "backend" / "fraudtrack.db"


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS claims (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            claim_amount REAL NOT NULL,
            policy_type TEXT NOT NULL,
            incident_type TEXT NOT NULL,
            customer_history TEXT NOT NULL,
            claim_date TEXT NOT NULL,
            predicted_label TEXT NOT NULL,
            fraud_probability REAL NOT NULL,
            explanation TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    conn.commit()

    seed_default_users(conn)
    conn.close()


def seed_default_users(conn):
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) AS count FROM users")
    count = cursor.fetchone()["count"]
    if count > 0:
        return

    now = datetime.utcnow().isoformat()
    users = [
        ("admin", generate_password_hash("admin123"), "admin", now),
        ("analyst", generate_password_hash("analyst123"), "analyst", now),
        ("user", generate_password_hash("user123"), "user", now),
    ]
    cursor.executemany(
        "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
        users,
    )
    conn.commit()
