from backend.db.database import get_connection

BRANCH_ALIASES = {
    "cs": "CSE",
    "cse": "CSE",
    "computer science": "CSE",
    "ai": "AIML",
    "aiml": "AIML",
    "ai/ml": "AIML",
    "ai & ml": "AIML",
    "ds": "Data Science",
    "data science": "Data Science",
    "datascience": "Data Science",
    "cyb": "Cyber Security",
    "cyber": "Cyber Security",
    "cybersecurity": "Cyber Security",
    "cyber security": "Cyber Security",
    "ece": "ECE",
    "eee": "EEE",
    "me": "MECH",
    "mech": "MECH",
    "mechanical": "MECH",
    "ce": "CIVIL",
    "civil": "CIVIL",
}

SUBJECT_ACRONYMS = {
    "dsa": "Data Structures & Algorithms",
    "dbms": "Database Management Systems",
    "ml": "Machine Learning",
    "nlp": "Natural Language Processing",
    "dsp": "Digital Signal Processing",
    "vlsi": "VLSI Design",
    "iot": "Embedded Systems & IoT",
    "os": "Operating Systems",
}


def normalize_branch(term: str | None) -> str | None:
    if not term:
        return None
    cleaned = term.strip().lower()
    return BRANCH_ALIASES.get(cleaned, term.strip())


def search_students(query: str) -> list[dict]:
    """Search students by ID, name, or department (case-insensitive) with their subjects."""
    conn = get_connection()
    cursor = conn.cursor()

    cleaned = query.strip().lower()
    expanded = SUBJECT_ACRONYMS.get(cleaned) or normalize_branch(query) or query.strip()
    like_q = f"%{expanded}%"
    cursor.execute("""
        SELECT * FROM students
        WHERE LOWER(student_id) LIKE LOWER(?)
           OR LOWER(name) LIKE LOWER(?)
           OR LOWER(department) LIKE LOWER(?)
    """, (like_q, like_q, like_q))

    rows = [dict(row) for row in cursor.fetchall()]

    for student in rows:
        cursor.execute("""
            SELECT s.subject_code, s.subject_name, e.grade
            FROM enrollments e
            JOIN subjects s ON e.subject_code = s.subject_code
            WHERE e.student_id = ?
        """, (student["student_id"],))
        student["enrolled_subjects"] = [dict(r) for r in cursor.fetchall()]

    conn.close()
    return rows


def search_subjects(query: str) -> list[dict]:
    """Search subjects by code, name, department, or faculty name."""
    conn = get_connection()
    cursor = conn.cursor()

    cleaned = query.strip().lower()
    expanded = SUBJECT_ACRONYMS.get(cleaned) or normalize_branch(query) or query.strip()
    like_q = f"%{expanded}%"
    cursor.execute("""
        SELECT * FROM subjects
        WHERE LOWER(subject_code) LIKE LOWER(?)
           OR LOWER(subject_name) LIKE LOWER(?)
           OR LOWER(department) LIKE LOWER(?)
           OR LOWER(faculty_name) LIKE LOWER(?)
    """, (like_q, like_q, like_q, like_q))

    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_all_summary() -> dict:
    """Return branch-wise student counts, average CGPA/attendance, and all subjects."""
    conn = get_connection()
    cursor = conn.cursor()
    branch_stats = [
        dict(r)
        for r in cursor.execute("""
            SELECT department,
                   COUNT(*) AS student_count,
                   ROUND(AVG(cgpa), 2) AS avg_cgpa,
                   ROUND(AVG(attendance_pct), 1) AS avg_attendance_pct
            FROM students
            GROUP BY department
            ORDER BY department
        """).fetchall()
    ]
    subjects = [dict(r) for r in cursor.execute("SELECT * FROM subjects").fetchall()]
    conn.close()
    return {"branch_summary": branch_stats, "subjects": subjects}


SORT_MAP = {
    "cgpa_desc": "cgpa DESC",
    "cgpa_asc": "cgpa ASC",
    "attendance_desc": "attendance_pct DESC",
    "attendance_asc": "attendance_pct ASC",
    "name_asc": "name ASC",
}


def filter_students(
    department: str | None = None,
    min_cgpa: float | None = None,
    max_cgpa: float | None = None,
    min_attendance: float | None = None,
    max_attendance: float | None = None,
    semester: int | None = None,
    mentor: str | None = None,
    sort_by: str = "cgpa_desc",
    limit: int = 10,
) -> dict:
    """Filter and rank students safely with SQL conditions and return exact count + rows."""
    conditions = []
    params = []

    if department:
        conditions.append("LOWER(department) = LOWER(?)")
        params.append(normalize_branch(department) or department.strip())
    if min_cgpa is not None:
        conditions.append("cgpa >= ?")
        params.append(min_cgpa)
    if max_cgpa is not None:
        conditions.append("cgpa <= ?")
        params.append(max_cgpa)
    if min_attendance is not None:
        conditions.append("attendance_pct >= ?")
        params.append(min_attendance)
    if max_attendance is not None:
        conditions.append("attendance_pct <= ?")
        params.append(max_attendance)
    if semester is not None:
        conditions.append("semester = ?")
        params.append(semester)
    if mentor:
        conditions.append("LOWER(mentor) LIKE LOWER(?)")
        params.append(f"%{mentor.strip()}%")

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    order_clause = SORT_MAP.get(sort_by, "cgpa DESC")
    safe_limit = max(1, min(int(limit), 25))

    conn = get_connection()
    cursor = conn.cursor()

    total_count = cursor.execute(
        f"SELECT COUNT(*) FROM students {where_clause}", params
    ).fetchone()[0]

    rows = [
        dict(r)
        for r in cursor.execute(
            f"SELECT * FROM students {where_clause} ORDER BY {order_clause} LIMIT ?",
            params + [safe_limit],
        ).fetchall()
    ]

    conn.close()
    return {"total_matching": total_count, "students": rows}


def filter_enrollments(
    subject_code: str | None = None,
    grade: str | None = None,
    limit: int = 15,
) -> dict:
    """Filter student enrollments by subject code and/or grade with exact count."""
    conditions = []
    params = []

    if subject_code:
        conditions.append("LOWER(e.subject_code) = LOWER(?)")
        params.append(subject_code.strip())
    if grade:
        conditions.append("LOWER(e.grade) = LOWER(?)")
        params.append(grade.strip())

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    safe_limit = max(1, min(int(limit), 25))

    conn = get_connection()
    cursor = conn.cursor()

    total_count = cursor.execute(
        f"SELECT COUNT(*) FROM enrollments e {where_clause}", params
    ).fetchone()[0]

    rows = [
        dict(r)
        for r in cursor.execute(
            f"""
            SELECT st.student_id, st.name, st.department, st.semester,
                   sub.subject_code, sub.subject_name, e.grade
            FROM enrollments e
            JOIN students st ON e.student_id = st.student_id
            JOIN subjects sub ON e.subject_code = sub.subject_code
            {where_clause}
            ORDER BY st.student_id ASC
            LIMIT ?
            """,
            params + [safe_limit],
        ).fetchall()
    ]

    conn.close()
    return {"total_matching": total_count, "enrollments": rows}


def get_semester_cgpa_trends(department: str | None = None) -> list[dict]:
    """Return semester-wise average SGPA, CGPA, attendance, and total backlogs."""
    conn = get_connection()
    cursor = conn.cursor()

    if department:
        dept = normalize_branch(department) or department.strip()
        rows = cursor.execute(
            """
            SELECT p.semester,
                   COUNT(*) AS student_records,
                   ROUND(AVG(p.sgpa), 2) AS avg_sgpa,
                   ROUND(AVG(p.cgpa), 2) AS avg_cgpa,
                   ROUND(AVG(p.attendance_pct), 1) AS avg_attendance_pct,
                   SUM(p.backlogs) AS total_backlogs
            FROM student_term_performance p
            JOIN students s ON p.student_id = s.student_id
            WHERE LOWER(s.department) = LOWER(?)
            GROUP BY p.semester
            ORDER BY p.semester ASC
            """,
            (dept,),
        ).fetchall()
    else:
        rows = cursor.execute(
            """
            SELECT semester,
                   COUNT(*) AS student_records,
                   ROUND(AVG(sgpa), 2) AS avg_sgpa,
                   ROUND(AVG(cgpa), 2) AS avg_cgpa,
                   ROUND(AVG(attendance_pct), 1) AS avg_attendance_pct,
                   SUM(backlogs) AS total_backlogs
            FROM student_term_performance
            GROUP BY semester
            ORDER BY semester ASC
            """
        ).fetchall()

    conn.close()
    return [dict(r) for r in rows]


def get_subject_failure_rates(department: str | None = None, limit: int = 10) -> list[dict]:
    """Return enrollment counts, failures ('F'), and failure % per subject."""
    conn = get_connection()
    cursor = conn.cursor()
    safe_limit = max(1, min(int(limit), 25))

    if department:
        dept = normalize_branch(department) or department.strip()
        rows = cursor.execute(
            """
            SELECT sub.subject_code, sub.subject_name, sub.department,
                   COUNT(e.id) AS total_enrolled,
                   SUM(CASE WHEN e.grade = 'F' THEN 1 ELSE 0 END) AS failed_count,
                   ROUND(100.0 * SUM(CASE WHEN e.grade = 'F' THEN 1 ELSE 0 END) / COUNT(e.id), 1) AS failure_rate_pct
            FROM enrollments e
            JOIN subjects sub ON e.subject_code = sub.subject_code
            WHERE LOWER(sub.department) = LOWER(?)
            GROUP BY sub.subject_code, sub.subject_name, sub.department
            ORDER BY failure_rate_pct DESC, failed_count DESC
            LIMIT ?
            """,
            (dept, safe_limit),
        ).fetchall()
    else:
        rows = cursor.execute(
            """
            SELECT sub.subject_code, sub.subject_name, sub.department,
                   COUNT(e.id) AS total_enrolled,
                   SUM(CASE WHEN e.grade = 'F' THEN 1 ELSE 0 END) AS failed_count,
                   ROUND(100.0 * SUM(CASE WHEN e.grade = 'F' THEN 1 ELSE 0 END) / COUNT(e.id), 1) AS failure_rate_pct
            FROM enrollments e
            JOIN subjects sub ON e.subject_code = sub.subject_code
            GROUP BY sub.subject_code, sub.subject_name, sub.department
            ORDER BY failure_rate_pct DESC, failed_count DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()

    conn.close()
    return [dict(r) for r in rows]


def get_department_attendance_analysis(threshold: float = 75.0) -> list[dict]:
    """Return department-wise attendance stats and count/percent below threshold."""
    conn = get_connection()
    cursor = conn.cursor()
    rows = cursor.execute(
        """
        SELECT department,
               COUNT(*) AS total_students,
               ROUND(AVG(attendance_pct), 1) AS avg_attendance_pct,
               ROUND(MIN(attendance_pct), 1) AS min_attendance_pct,
               ROUND(MAX(attendance_pct), 1) AS max_attendance_pct,
               SUM(CASE WHEN attendance_pct < ? THEN 1 ELSE 0 END) AS below_threshold_count,
               ROUND(100.0 * SUM(CASE WHEN attendance_pct < ? THEN 1 ELSE 0 END) / COUNT(*), 1) AS below_threshold_pct
        FROM students
        GROUP BY department
        ORDER BY below_threshold_count DESC, avg_attendance_pct ASC
        """,
        (float(threshold), float(threshold)),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_students_below_attendance(
    threshold: float = 75.0,
    department: str | None = None,
    limit: int = 15,
) -> dict:
    """Return exact count and lowest-attendance students strictly below threshold."""
    conn = get_connection()
    cursor = conn.cursor()
    safe_limit = max(1, min(int(limit), 30))

    if department:
        dept = normalize_branch(department) or department.strip()
        total = cursor.execute(
            "SELECT COUNT(*) FROM students WHERE attendance_pct < ? AND LOWER(department) = LOWER(?)",
            (float(threshold), dept),
        ).fetchone()[0]
        rows = cursor.execute(
            """
            SELECT student_id, name, department, semester, cgpa, attendance_pct, mentor
            FROM students
            WHERE attendance_pct < ? AND LOWER(department) = LOWER(?)
            ORDER BY attendance_pct ASC
            LIMIT ?
            """,
            (float(threshold), dept, safe_limit),
        ).fetchall()
    else:
        total = cursor.execute(
            "SELECT COUNT(*) FROM students WHERE attendance_pct < ?",
            (float(threshold),),
        ).fetchone()[0]
        rows = cursor.execute(
            """
            SELECT student_id, name, department, semester, cgpa, attendance_pct, mentor
            FROM students
            WHERE attendance_pct < ?
            ORDER BY attendance_pct ASC
            LIMIT ?
            """,
            (float(threshold), safe_limit),
        ).fetchall()

    conn.close()
    return {
        "threshold": float(threshold),
        "total_below_threshold": total,
        "students": [dict(r) for r in rows],
    }


def get_faculty_directory(department: str | None = None) -> list[dict]:
    """Return faculty records (with HOD designation, email, office hours)."""
    conn = get_connection()
    cursor = conn.cursor()
    if department:
        dept = normalize_branch(department) or department.strip()
        rows = cursor.execute(
            "SELECT * FROM faculty WHERE LOWER(department) = LOWER(?) ORDER BY faculty_id",
            (dept,),
        ).fetchall()
    else:
        rows = cursor.execute("SELECT * FROM faculty ORDER BY department, faculty_id").fetchall()
    conn.close()
    return [dict(r) for r in rows]


if __name__ == "__main__":
    print("--- Search Student: Aarav ---")
    print(search_students("Aarav"))
    print("\n--- Search Subject: CS302 ---")
    print(search_subjects("CS302"))