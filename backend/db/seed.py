import random
from backend.db.database import get_connection, init_db

BRANCHES = {
    "CSE": {
        "code": "CSE",
        "hod": "Dr. Vikram Singh",
        "building": "Block A - Computing Wing",
        "intake": 120,
        "mentors": ["Dr. Meera Nair", "Dr. Vikram Singh", "Prof. Arjun Rao"],
        "subjects": [
            ("CSE301", "Data Structures & Algorithms", 4, 4, "Dr. Meera Nair",
             "Arrays, linked lists, trees, graphs, dynamic programming, and complexity analysis."),
            ("CSE302", "Database Management Systems", 6, 4, "Dr. Vikram Singh",
             "ER modeling, relational algebra, SQL, normalization, transactions, and indexing."),
            ("CSE401", "Cloud Computing & DevOps", 8, 3, "Prof. Arjun Rao",
             "Virtualization, containers, AWS basics, CI/CD pipelines, and microservices."),
        ],
    },
    "AIML": {
        "code": "AIML",
        "hod": "Dr. Kavita Iyer",
        "building": "Block B - AI Innovation Lab",
        "intake": 60,
        "mentors": ["Dr. Kavita Iyer", "Prof. Siddharth Joshi"],
        "subjects": [
            ("AIML301", "Machine Learning Foundations", 4, 4, "Dr. Kavita Iyer",
             "Regression, classification, decision trees, SVMs, clustering, and model evaluation."),
            ("AIML302", "Deep Learning & Neural Networks", 6, 4, "Prof. Siddharth Joshi",
             "CNNs, RNNs, transformers, attention mechanisms, and backpropagation."),
            ("AIML401", "Natural Language Processing & LLMs", 8, 4, "Dr. Kavita Iyer",
             "Tokenization, embeddings, RAG architectures, prompt engineering, and agents."),
        ],
    },
    "Data Science": {
        "code": "DS",
        "hod": "Dr. Rohini Menon",
        "building": "Block B - Analytics Wing",
        "intake": 60,
        "mentors": ["Dr. Rohini Menon", "Prof. Aditya Kulkarni"],
        "subjects": [
            ("DS301", "Probability & Statistics for Data Science", 4, 4, "Dr. Rohini Menon",
             "Distributions, hypothesis testing, Bayesian inference, and ANOVA."),
            ("DS302", "Big Data Analytics", 6, 4, "Prof. Aditya Kulkarni",
             "Hadoop ecosystem, Apache Spark, distributed storage, and stream processing."),
            ("DS401", "Data Visualization & BI", 8, 3, "Dr. Rohini Menon",
             "Exploratory data analysis, dashboards, storytelling with data, and Tableau/PowerBI."),
        ],
    },
    "Cyber Security": {
        "code": "CYB",
        "hod": "Dr. Nikhil Deshmukh",
        "building": "Block C - Security Center",
        "intake": 60,
        "mentors": ["Dr. Nikhil Deshmukh", "Prof. Pooja Hegde"],
        "subjects": [
            ("CYB301", "Network Security & Cryptography", 4, 4, "Dr. Nikhil Deshmukh",
             "Symmetric/asymmetric encryption, RSA, TLS/SSL, firewalls, and intrusion detection."),
            ("CYB302", "Ethical Hacking & Penetration Testing", 6, 4, "Prof. Pooja Hegde",
             "Reconnaissance, vulnerability scanning, OWASP Top 10, and exploitation labs."),
            ("CYB401", "Digital Forensics & Incident Response", 8, 3, "Dr. Nikhil Deshmukh",
             "Evidence acquisition, log analysis, malware triage, and incident containment."),
        ],
    },
    "ECE": {
        "code": "ECE",
        "hod": "Prof. Rajesh Kulkarni",
        "building": "Block D - Electronics Wing",
        "intake": 90,
        "mentors": ["Prof. Rajesh Kulkarni", "Dr. Snehalata Bose"],
        "subjects": [
            ("ECE301", "Digital Signal Processing", 4, 4, "Prof. Rajesh Kulkarni",
             "Discrete-time signals, Z-transform, DFT/FFT, and FIR/IIR filter design."),
            ("ECE302", "Embedded Systems & IoT", 6, 4, "Dr. Snehalata Bose",
             "Microcontrollers, RTOS, SPI/I2C protocols, sensor interfacing, and IoT cloud."),
            ("ECE401", "VLSI Design", 8, 3, "Prof. Rajesh Kulkarni",
             "CMOS logic, stick diagrams, timing analysis, and RTL synthesis."),
        ],
    },
    "EEE": {
        "code": "EEE",
        "hod": "Dr. Harishankar Prasad",
        "building": "Block E - Power Systems Block",
        "intake": 60,
        "mentors": ["Dr. Harishankar Prasad", "Prof. Nandini Chatterjee"],
        "subjects": [
            ("EEE301", "Power Systems Analysis", 4, 4, "Dr. Harishankar Prasad",
             "Transmission lines, load flow studies, fault analysis, and grid stability."),
            ("EEE302", "Control Systems Engineering", 6, 4, "Prof. Nandini Chatterjee",
             "Transfer functions, Bode plots, Nyquist stability, and PID controllers."),
            ("EEE401", "Renewable Energy & Smart Grids", 8, 3, "Dr. Harishankar Prasad",
             "Solar PV, wind energy conversion, microgrids, and power electronics."),
        ],
    },
    "MECH": {
        "code": "ME",
        "hod": "Dr. Rameshwar Tiwari",
        "building": "Block F - Mechanical Workshop",
        "intake": 90,
        "mentors": ["Prof. Ananya Das", "Dr. Rameshwar Tiwari"],
        "subjects": [
            ("ME301", "Thermodynamics & Heat Transfer", 4, 4, "Prof. Ananya Das",
             "Laws of thermodynamics, entropy, conduction, convection, and heat exchangers."),
            ("ME302", "CAD/CAM & Robotics", 6, 4, "Dr. Rameshwar Tiwari",
             "3D solid modeling, CNC programming, kinematics, and industrial automation."),
            ("ME401", "Fluid Mechanics & Turbomachinery", 8, 3, "Prof. Ananya Das",
             "Bernoulli equation, boundary layers, pumps, and turbines."),
        ],
    },
    "CIVIL": {
        "code": "CE",
        "hod": "Dr. Suryakant Patil",
        "building": "Block G - Civil Engineering Hall",
        "intake": 60,
        "mentors": ["Dr. Suryakant Patil", "Prof. Vandana Mishra"],
        "subjects": [
            ("CE301", "Structural Analysis", 4, 4, "Dr. Suryakant Patil",
             "Trusses, arches, deflection of beams, matrix methods, and indeterminate structures."),
            ("CE302", "Geotechnical Engineering", 6, 4, "Prof. Vandana Mishra",
             "Soil mechanics, permeability, shear strength, and foundation design."),
            ("CE401", "Transportation & Highway Engineering", 8, 3, "Dr. Suryakant Patil",
             "Geometric highway design, traffic engineering, and pavement materials."),
        ],
    },
}

ACADEMIC_TERMS = [
    ("2024-ODD", "Odd Semester 2024-25", "2024-25", "ODD", "2024-07-15", "2024-12-10", 0),
    ("2025-EVEN", "Even Semester 2024-25", "2024-25", "EVEN", "2025-01-10", "2025-05-30", 0),
    ("2025-ODD", "Odd Semester 2025-26", "2025-26", "ODD", "2025-07-15", "2025-12-10", 0),
    ("2026-EVEN", "Even Semester 2025-26", "2025-26", "EVEN", "2026-01-12", "2026-05-30", 0),
    ("2026-ODD", "Odd Semester 2026-27", "2026-27", "ODD", "2026-07-15", "2026-12-15", 1),
]

FIRST_NAMES = [
    "Aarav", "Priya", "Rohan", "Sneha", "Karthik", "Neha", "Aditya", "Ananya",
    "Vikram", "Ishita", "Siddharth", "Pooja", "Rahul", "Divya", "Arjun", "Kavya",
    "Nikhil", "Meera", "Varun", "Shreya", "Pranav", "Tanvi", "Harsh", "Riya",
    "Abhishek", "Nandini", "Gaurav", "Aditi", "Manish", "Sakshi", "Kunal", "Swati",
    "Deepak", "Aishwarya", "Yash", "Bhavna", "Saurabh", "Kritika", "Tarun", "Pallavi",
    "Vivek", "Simran", "Mayank", "Preeti", "Akash", "Jyoti", "Rishabh", "Mansi",
    "Tushar", "Komal",
]

LAST_NAMES = [
    "Sharma", "Patel", "Verma", "Reddy", "Iyer", "Gupta", "Nair", "Singh",
    "Kulkarni", "Das", "Joshi", "Menon", "Deshmukh", "Bose", "Tiwari", "Patil",
    "Mishra", "Chatterjee", "Rao", "Hegde", "Agarwal", "Banerjee", "Chauhan", "Jain",
]

# Include realistic ~7% F grades for failure-rate analytics
GRADES = ["A+", "A", "A", "B+", "B+", "B", "C+", "C", "F"]


def seed_data():
    init_db()
    rng = random.Random(42)
    conn = get_connection()
    cursor = conn.cursor()

    departments = []
    faculty_rows = []
    students = []
    subjects = []
    enrollments = []
    fac_counter = 1

    for branch_name, info in BRANCHES.items():
        code = info["code"]
        departments.append((code, branch_name, info["hod"], info["building"], info["intake"]))

        for mentor_name in info["mentors"]:
            fid = f"FAC{fac_counter:03d}"
            fac_counter += 1
            email_slug = mentor_name.lower().replace("dr. ", "").replace("prof. ", "").replace(" ", ".")
            designation = "Professor & HOD" if mentor_name == info["hod"] else (
                "Associate Professor" if mentor_name.startswith("Dr.") else "Assistant Professor"
            )
            faculty_rows.append((
                fid,
                mentor_name,
                f"{email_slug}@sigma.edu",
                branch_name,
                designation,
                "Mon-Thu 3:00 PM - 4:00 PM",
            ))

        branch_subjects = info["subjects"]
        for subj in branch_subjects:
            subj_code, subj_name, sem, credits, faculty, summary = subj
            subjects.append((subj_code, subj_name, branch_name, sem, credits, faculty, summary))

        for i in range(1, 51):
            student_id = f"SIT2023{code}{i:03d}"
            full_name = f"{FIRST_NAMES[(i - 1) % len(FIRST_NAMES)]} {rng.choice(LAST_NAMES)}"
            email = f"{full_name.lower().replace(' ', '.')}.{code.lower()}{i}@sigma.edu"
            semester = rng.choice([4, 6, 8])
            cgpa = round(rng.uniform(6.0, 9.8), 2)
            attendance = round(rng.uniform(68.0, 98.0), 1)
            mentor = rng.choice(info["mentors"])

            students.append((student_id, full_name, email, branch_name, semester, cgpa, attendance, mentor))

            enrolled_subs = rng.sample(branch_subjects, k=2)
            for subj in enrolled_subs:
                enrollments.append((student_id, subj[0], rng.choice(GRADES)))

    cursor.executemany(
        "INSERT OR IGNORE INTO departments VALUES (?, ?, ?, ?, ?)",
        departments,
    )
    cursor.executemany(
        "INSERT OR IGNORE INTO faculty VALUES (?, ?, ?, ?, ?, ?)",
        faculty_rows,
    )
    cursor.executemany(
        "INSERT OR IGNORE INTO academic_terms VALUES (?, ?, ?, ?, ?, ?, ?)",
        ACADEMIC_TERMS,
    )
    cursor.executemany(
        "INSERT OR IGNORE INTO students VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        students,
    )
    cursor.executemany(
        "INSERT OR IGNORE INTO subjects VALUES (?, ?, ?, ?, ?, ?, ?)",
        subjects,
    )
    cursor.executemany(
        "INSERT OR IGNORE INTO enrollments (student_id, subject_code, grade) VALUES (?, ?, ?)",
        enrollments,
    )

    # Seed historical semester-wise performance for EVERY existing student in DB
    existing_students = cursor.execute("SELECT student_id, semester, cgpa, attendance_pct FROM students").fetchall()
    term_ids = [t[0] for t in ACADEMIC_TERMS]
    hist_rows = []
    for st in existing_students:
        sid = st["student_id"]
        max_sem = int(st["semester"])
        target_cgpa = float(st["cgpa"])
        target_att = float(st["attendance_pct"])
        running = []
        for sem in range(1, max_sem + 1):
            # Map semesters 1..8 cleanly across available terms
            term_idx = min(len(term_ids) - 1, max(0, (sem - 1) // 2))
            drift = rng.uniform(-0.45, 0.45) if sem < max_sem else 0.0
            sgpa = round(max(4.5, min(10.0, target_cgpa + drift)), 2)
            running.append(sgpa)
            cum_cgpa = round(sum(running) / len(running), 2) if sem < max_sem else target_cgpa
            att_drift = rng.uniform(-4.0, 4.0) if sem < max_sem else 0.0
            att_pct = round(max(55.0, min(100.0, target_att + att_drift)), 1)
            backlogs = 1 if sgpa < 6.0 else 0
            hist_rows.append((sid, term_ids[term_idx], sem, sgpa, cum_cgpa, att_pct, backlogs))

    cursor.executemany(
        """
        INSERT OR IGNORE INTO student_term_performance
        (student_id, term_id, semester, sgpa, cgpa, attendance_pct, backlogs)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        hist_rows,
    )

    # If existing enrollments have zero 'F' grades (from earlier v1 seed), mark ~6% deterministically as 'F'
    # so subject failure-rate analytics work realistically without wiping existing DB data.
    f_count = cursor.execute("SELECT COUNT(*) FROM enrollments WHERE grade = 'F'").fetchone()[0]
    if f_count == 0:
        all_eids = [r[0] for r in cursor.execute("SELECT id FROM enrollments ORDER BY id").fetchall()]
        fail_eids = [(eid,) for idx, eid in enumerate(all_eids) if idx % 17 == 5]
        if fail_eids:
            cursor.executemany("UPDATE enrollments SET grade = 'F' WHERE id = ?", fail_eids)

    conn.commit()
    conn.close()
    print(
        f"Seeded {len(departments)} departments, {len(faculty_rows)} faculty, "
        f"{len(ACADEMIC_TERMS)} academic terms, {len(students)} students, "
        f"{len(subjects)} subjects, and {len(hist_rows)} historical term rows!"
    )


if __name__ == "__main__":
    seed_data()
