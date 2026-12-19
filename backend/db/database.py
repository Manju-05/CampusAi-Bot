import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "backend" / "campus.db"


def get_connection() -> sqlite3.Connection:
    """Return a SQLite connection with dictionary-style rows and foreign keys enabled."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


MIGRATIONS: list[tuple[str, list[str]]] = [
    (
        "001_core_tables",
        [
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                department TEXT NOT NULL,
                semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 8),
                cgpa REAL NOT NULL CHECK (cgpa BETWEEN 0.0 AND 10.0),
                attendance_pct REAL NOT NULL CHECK (attendance_pct BETWEEN 0.0 AND 100.0),
                mentor TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS subjects (
                subject_code TEXT PRIMARY KEY,
                subject_name TEXT NOT NULL,
                department TEXT NOT NULL,
                semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 8),
                credits INTEGER NOT NULL CHECK (credits BETWEEN 1 AND 6),
                faculty_name TEXT NOT NULL,
                syllabus_summary TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS enrollments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                subject_code TEXT NOT NULL,
                grade TEXT CHECK (grade IN ('O', 'A+', 'A', 'B+', 'B', 'C+', 'C', 'F')),
                UNIQUE(student_id, subject_code),
                FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE,
                FOREIGN KEY (subject_code) REFERENCES subjects(subject_code) ON DELETE CASCADE
            )
            """,
        ],
    ),
    (
        "002_normalized_campus_tables",
        [
            """
            CREATE TABLE IF NOT EXISTS departments (
                dept_code TEXT PRIMARY KEY,
                department_name TEXT NOT NULL UNIQUE,
                hod_name TEXT NOT NULL,
                building TEXT NOT NULL,
                intake_capacity INTEGER NOT NULL CHECK (intake_capacity > 0)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS faculty (
                faculty_id TEXT PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                department TEXT NOT NULL,
                designation TEXT NOT NULL,
                office_hours TEXT NOT NULL,
                FOREIGN KEY (department) REFERENCES departments(department_name)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS academic_terms (
                term_id TEXT PRIMARY KEY,
                term_name TEXT NOT NULL UNIQUE,
                academic_year TEXT NOT NULL,
                season TEXT NOT NULL CHECK (season IN ('ODD', 'EVEN')),
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                is_current INTEGER NOT NULL DEFAULT 0 CHECK (is_current IN (0, 1))
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS student_term_performance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                term_id TEXT NOT NULL,
                semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 8),
                sgpa REAL NOT NULL CHECK (sgpa BETWEEN 0.0 AND 10.0),
                cgpa REAL NOT NULL CHECK (cgpa BETWEEN 0.0 AND 10.0),
                attendance_pct REAL NOT NULL CHECK (attendance_pct BETWEEN 0.0 AND 100.0),
                backlogs INTEGER NOT NULL DEFAULT 0 CHECK (backlogs >= 0),
                UNIQUE(student_id, semester),
                FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE,
                FOREIGN KEY (term_id) REFERENCES academic_terms(term_id)
            )
            """,
        ],
    ),
    (
        "003_performance_indexes",
        [
            "CREATE INDEX IF NOT EXISTS idx_students_dept ON students(department)",
            "CREATE INDEX IF NOT EXISTS idx_students_cgpa ON students(cgpa)",
            "CREATE INDEX IF NOT EXISTS idx_students_att ON students(attendance_pct)",
            "CREATE INDEX IF NOT EXISTS idx_enrollments_sub ON enrollments(subject_code)",
            "CREATE INDEX IF NOT EXISTS idx_enrollments_sid ON enrollments(student_id)",
            "CREATE INDEX IF NOT EXISTS idx_enrollments_grade ON enrollments(grade)",
            "CREATE INDEX IF NOT EXISTS idx_faculty_dept ON faculty(department)",
            "CREATE INDEX IF NOT EXISTS idx_stp_student ON student_term_performance(student_id)",
            "CREATE INDEX IF NOT EXISTS idx_stp_term ON student_term_performance(term_id)",
            "CREATE INDEX IF NOT EXISTS idx_stp_sem ON student_term_performance(semester)",
        ],
    ),
]


def run_migrations(conn: sqlite3.Connection) -> list[str]:
    """Apply pending SQLite schema migrations idempotently."""
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY,
            applied_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)
    applied = {
        row["version"]
        for row in cursor.execute("SELECT version FROM schema_migrations").fetchall()
    }

    newly_applied: list[str] = []
    for version, statements in MIGRATIONS:
        if version in applied:
            continue
        for stmt in statements:
            cursor.execute(stmt)
        cursor.execute(
            "INSERT INTO schema_migrations (version) VALUES (?)",
            (version,),
        )
        newly_applied.append(version)

    conn.commit()
    return newly_applied


def init_db() -> list[str]:
    """Initialize database and run any pending schema migrations."""
    conn = get_connection()
    applied = run_migrations(conn)
    conn.close()
    return applied


if __name__ == "__main__":
    applied = init_db()
    print(f"Migrations applied: {applied or 'Already up to date'}")
