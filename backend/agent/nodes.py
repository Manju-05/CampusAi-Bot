import os
import re
from typing import Optional, cast
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from backend.agent.state import AgentState
from backend.rag.retriever import retrieve_policies, compute_confidence
from backend.db.queries import (
    search_students,
    search_subjects,
    get_all_summary,
    filter_students,
    filter_enrollments,
    get_semester_cgpa_trends,
    get_subject_failure_rates,
    get_department_attendance_analysis,
    get_students_below_attendance,
    get_faculty_directory,
)

load_dotenv()
os.environ.setdefault("LANGCHAIN_CALLBACKS_BACKGROUND", "true")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    thinking_budget=0,
    max_retries=3,
    timeout=60,
)

reasoning_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    thinking_budget=512,
    max_retries=3,
    timeout=60,
)

PRONOUN_RE = re.compile(r"\b(he|she|they|them|their|his|her|it|its|that|this|those|these)\b", re.I)


def extract_text(content) -> str:
    """Extract plain text from Gemini's string or block-list response."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


def format_history(history: list[dict], max_turns: int = 6) -> str:
    """Format recent conversation turns for prompt context."""
    if not history:
        return "None"
    recent = history[-max_turns:]
    return "\n".join(
        f"{m.get('role', 'user').capitalize()}: {m.get('text', '')}"
        for m in recent
    )


class QuestionAnalysis(BaseModel):
    standalone_question: str = Field(
        description=(
            "Rewrite the latest user question so it is completely self-contained using the chat history. "
            "Resolve pronouns ('she', 'he', 'they', 'their', 'that branch', 'it') to exact entities."
        )
    )
    intent_summary: str = Field(
        description="Brief 1-sentence summary of what the user is asking for."
    )
    sub_queries: list[str] = Field(
        default_factory=list,
        description=(
            "If the question touches multiple distinct policy topics "
            "(e.g., 'lab attendance AND hostel mess rebate'), split into 1-3 focused search queries."
        ),
    )


def understand_question(state: AgentState) -> dict:
    """Node 1: Question understanding, follow-up resolution, and multi-query decomposition."""
    raw_q = state.get("question", "").strip()
    history = state.get("history", [])

    # Fast path: single-turn question without follow-up pronouns or compound markers
    if not history and not PRONOUN_RE.search(raw_q) and " and " not in raw_q.lower():
        return {
            "standalone_question": raw_q,
            "rag_query": raw_q,
            "intent_summary": raw_q,
            "sub_queries": [raw_q],
            "retry_count": 0,
            "needs_retry": False,
        }

    analyzer = llm.with_structured_output(QuestionAnalysis)
    history_text = format_history(history)
    analysis = cast(
        QuestionAnalysis,
        analyzer.invoke([
            SystemMessage(
                content=(
                    "You analyze user questions for a Campus AI assistant at Sigma Institute of Technology.\n"
                    "Rewrite follow-up questions to be self-contained using chat history, summarize intent, "
                    "and split compound questions into 1-3 focused search queries."
                )
            ),
            HumanMessage(content=f"Chat History:\n{history_text}\n\nLatest Question: {raw_q}"),
        ]),
    )
    standalone = (analysis.standalone_question or raw_q).strip()
    sub_q = [q.strip() for q in analysis.sub_queries[:3] if q.strip()] or [standalone]
    return {
        "standalone_question": standalone,
        "rag_query": standalone,
        "intent_summary": analysis.intent_summary or standalone,
        "sub_queries": sub_q,
        "retry_count": 0,
        "needs_retry": False,
    }


class RouteDecision(BaseModel):
    route: str = Field(
        description="One of: 'policy', 'database', 'both', or 'general'"
    )
    search_term: str = Field(
        default="",
        description=(
            "For simple lookups: student name, student ID, subject code/name, faculty name, "
            "or 'SUMMARY' for branch-wide counts/averages."
        ),
    )
    analytics_type: str = Field(
        default="",
        description=(
            "If querying historical/aggregate analytics, set one of: "
            "'cgpa_trends' (semester-wise CGPA/SGPA trends), "
            "'failure_rates' (subject failure rates / 'F' grades), "
            "'dept_attendance' (department-wise attendance comparison), "
            "'low_attendance' (students below attendance threshold), "
            "'faculty_directory' (faculty list / HOD / office hours), "
            "or '' for regular lookups/filters."
        ),
    )
    attendance_threshold: float = Field(
        default=75.0,
        description="Threshold for attendance analysis (default 75.0, or 80.0 for labs if specified).",
    )
    use_filter: bool = Field(
        default=False,
        description="Set True for conditional or ranking student queries (e.g., top 5 AIML, CGPA > 9).",
    )
    department: Optional[str] = Field(
        default=None,
        description="Exact branch if filtering: CSE, AIML, Data Science, Cyber Security, ECE, EEE, MECH, or CIVIL.",
    )
    min_cgpa: Optional[float] = Field(default=None)
    max_cgpa: Optional[float] = Field(default=None)
    min_attendance: Optional[float] = Field(default=None)
    max_attendance: Optional[float] = Field(default=None)
    semester: Optional[int] = Field(default=None)
    mentor: Optional[str] = Field(default=None)
    subject_code: Optional[str] = Field(default=None)
    grade: Optional[str] = Field(default=None)
    sort_by: str = Field(
        default="cgpa_desc",
        description="One of: cgpa_desc, cgpa_asc, attendance_desc, attendance_asc, name_asc",
    )
    limit: int = Field(default=10)


def route_question(state: AgentState) -> dict:
    """Node 2: Route the understood question to RAG, SQL, Both, or General."""
    structured_llm = llm.with_structured_output(RouteDecision)
    question = state.get("standalone_question") or state.get("question", "")

    system_prompt = (
        "You are a router for a Campus AI assistant at Sigma Institute of Technology.\n"
        "Branches: CSE, AIML, Data Science, Cyber Security, ECE, EEE, MECH, CIVIL.\n"
        "Classify the self-contained question:\n"
        "- 'policy': college rules, attendance, library, admissions, scholarships, placements, faculty, hostel/mess, laboratory, exams/grading, IT/Wi-Fi, sports/clubs, or transport/parking policies.\n"
        "- 'database': student details, CGPA, attendance %, enrolled subjects, grades, subject syllabus/credits/faculty, branch counts, historical CGPA trends, subject failure rates, department attendance analysis, or faculty directory.\n"
        "- 'both': questions needing BOTH student/subject/analytics data AND a policy rule (e.g., placement or exam eligibility for specific students).\n"
        "- 'general': greetings or general chitchat not requiring campus data.\n"
    )

    decision = cast(
        RouteDecision,
        structured_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Question: {question}"),
        ]),
    )

    return {
        "route": decision.route,
        "search_term": decision.search_term,
        "analytics_type": decision.analytics_type,
        "attendance_threshold": decision.attendance_threshold,
        "db_filters": {
            "use_filter": decision.use_filter,
            "department": decision.department,
            "min_cgpa": decision.min_cgpa,
            "max_cgpa": decision.max_cgpa,
            "min_attendance": decision.min_attendance,
            "max_attendance": decision.max_attendance,
            "semester": decision.semester,
            "mentor": decision.mentor,
            "subject_code": decision.subject_code,
            "grade": decision.grade,
            "sort_by": decision.sort_by,
            "limit": decision.limit,
        },
        "policy_context": [],
        "db_context": {},
        "confidence": {"level": "medium", "score": 0.5},
        "sources": [],
        "citations": [],
    }


def rag_node(state: AgentState) -> dict:
    """Node 3A: Hybrid RAG (Dense + BM25 -> RRF -> Rerank) with dynamic K and confidence."""
    retry_count = state.get("retry_count", 0)
    sub_queries = state.get("sub_queries", [])
    fallback_q = state.get("rag_query") or state.get("standalone_question") or state.get("question", "")

    queries = [fallback_q] if (retry_count > 0 or not sub_queries) else sub_queries[:3]
    seen_ids: set[str] = set()
    merged_hits: list[dict] = []

    for q in queries:
        per_k = None if len(queries) == 1 else 4
        for h in retrieve_policies(q, k=per_k):
            uid = h.get("id") or f"{h['source']}:{h['content'][:60]}"
            if uid not in seen_ids:
                seen_ids.add(uid)
                merged_hits.append(h)

    merged_hits.sort(
        key=lambda x: (x.get("rerank_score", 0.0), x.get("rrf_score", 0.0)),
        reverse=True,
    )
    hits = merged_hits[:8]
    confidence = compute_confidence(hits)

    sources = list(state.get("sources", []))
    citations = list(state.get("citations", []))
    for h in hits:
        src = h["source"]
        if src not in sources:
            sources.append(src)
        cit = f"{src} (p.{h.get('page', 1)}, {h.get('section', 'Overview')})"
        if cit not in citations:
            citations.append(cit)

    return {
        "policy_context": hits,
        "confidence": confidence,
        "sources": sources,
        "citations": citations,
    }


def db_node(state: AgentState) -> dict:
    """Node 3B: Structured SQL lookups, filters, enrollments, and historical analytics."""
    filters = state.get("db_filters") or {}
    analytics_type = (state.get("analytics_type") or "").strip()
    threshold = float(state.get("attendance_threshold") or 75.0)
    term = (state.get("search_term") or "").strip()
    dept = filters.get("department")
    limit = int(filters.get("limit") or 10)

    db_result: dict = {}
    sources = list(state.get("sources", []))
    citations = list(state.get("citations", []))

    if analytics_type == "cgpa_trends":
        db_result["semester_cgpa_trends"] = get_semester_cgpa_trends(department=dept)
        sources.append("campus.db (student_term_performance)")
        citations.append("campus.db (student_term_performance)")
    elif analytics_type == "failure_rates":
        db_result["subject_failure_rates"] = get_subject_failure_rates(department=dept, limit=limit)
        sources.append("campus.db (enrollments & subjects)")
        citations.append("campus.db (enrollments & subjects)")
    elif analytics_type == "dept_attendance":
        db_result["department_attendance_analysis"] = get_department_attendance_analysis(threshold=threshold)
        sources.append("campus.db (students attendance)")
        citations.append("campus.db (students attendance)")
    elif analytics_type == "low_attendance":
        db_result["students_below_attendance"] = get_students_below_attendance(
            threshold=threshold, department=dept, limit=limit
        )
        sources.append("campus.db (students below attendance)")
        citations.append("campus.db (students below attendance)")
    elif analytics_type == "faculty_directory":
        db_result["faculty_directory"] = get_faculty_directory(department=dept)
        sources.append("campus.db (faculty)")
        citations.append("campus.db (faculty)")
    elif filters.get("subject_code") or filters.get("grade"):
        db_result["filtered_enrollments"] = filter_enrollments(
            subject_code=filters.get("subject_code"),
            grade=filters.get("grade"),
            limit=filters.get("limit", 15),
        )
        sources.append("campus.db (enrollments)")
        citations.append("campus.db (enrollments)")
    elif filters.get("use_filter"):
        db_result["filtered_students"] = filter_students(
            department=dept,
            min_cgpa=filters.get("min_cgpa"),
            max_cgpa=filters.get("max_cgpa"),
            min_attendance=filters.get("min_attendance"),
            max_attendance=filters.get("max_attendance"),
            semester=filters.get("semester"),
            mentor=filters.get("mentor"),
            sort_by=filters.get("sort_by", "cgpa_desc"),
            limit=limit,
        )
        sources.append("campus.db (filtered students)")
        citations.append("campus.db (filtered students)")
    elif not term or term.upper() == "SUMMARY":
        db_result["summary"] = get_all_summary()
        sources.append("campus.db (branch_summary & subjects)")
        citations.append("campus.db (branch_summary & subjects)")
    else:
        students = search_students(term)
        subjects = search_subjects(term)
        if students:
            db_result["total_matching_students"] = len(students)
            db_result["sample_students"] = students[:10]
            if len(students) > 10:
                db_result["branch_summary"] = get_all_summary()["branch_summary"]
            sources.append("campus.db (students)")
            citations.append("campus.db (students)")
        if subjects:
            db_result["subjects"] = subjects
            sources.append("campus.db (subjects)")
            citations.append("campus.db (subjects)")
        if not students and not subjects:
            db_result["message"] = f"No student or subject records found matching '{term}'."

    # SQL exact results raise overall confidence when present
    confidence = dict(state.get("confidence") or {"level": "medium", "score": 0.5})
    if db_result and "message" not in db_result:
        if state.get("route") == "database":
            confidence = {"level": "high", "score": 0.92}
        elif confidence.get("level") == "low":
            confidence = {"level": "medium", "score": 0.58}

    return {
        "db_context": db_result,
        "confidence": confidence,
        "sources": list(dict.fromkeys(sources)),
        "citations": list(dict.fromkeys(citations)),
    }


def validate_context(state: AgentState) -> dict:
    """Node 4: Validate retrieved context sufficiency and confidence before answering."""
    route = state.get("route", "general")
    retry_count = state.get("retry_count", 0)

    if route == "general":
        return {"needs_retry": False, "validation_reason": "general_query"}
    if retry_count >= 1:
        return {"needs_retry": False, "validation_reason": "max_retries_reached"}

    policy_hits = state.get("policy_context", [])
    conf_level = (state.get("confidence") or {}).get("level", "low")
    db_ctx = state.get("db_context", {})
    db_empty = (not db_ctx) or ("message" in db_ctx)

    if route == "policy" and policy_hits and conf_level != "low":
        return {"needs_retry": False, "validation_reason": "policy_context_valid"}
    if route == "database" and not db_empty:
        return {"needs_retry": False, "validation_reason": "db_context_valid"}
    if route == "both" and policy_hits and conf_level != "low" and not db_empty:
        return {"needs_retry": False, "validation_reason": "both_contexts_valid"}

    return {"needs_retry": True, "validation_reason": "incomplete_or_low_confidence"}


class SelfCorrectionPlan(BaseModel):
    should_retry: bool = Field(
        description="True only if a refined route, broader policy query, or shorter DB term is likely to retrieve missing campus data. False for out-of-scope/non-existent queries."
    )
    refined_route: str = Field(default="")
    refined_rag_query: str = Field(default="")
    refined_search_term: str = Field(default="")


def self_correct(state: AgentState) -> dict:
    """Node 5: Refine route/queries when context validation flags missing or low-confidence data."""
    retry_count = state.get("retry_count", 0)
    question = state.get("standalone_question") or state.get("question", "")
    route = state.get("route", "policy")
    policy_hits = state.get("policy_context", [])
    db_ctx = state.get("db_context", {})

    planner = llm.with_structured_output(SelfCorrectionPlan)
    plan = cast(
        SelfCorrectionPlan,
        planner.invoke([
            SystemMessage(
                content=(
                    "You are the self-correction step of a Campus AI agent.\n"
                    "Context validation reported incomplete or low-confidence results.\n"
                    "Propose a broader/synonym policy query, shorter DB search term, or corrected route ('policy', 'database', 'both').\n"
                    "If the question is clearly out-of-scope (e.g., Wi-Fi password, mess menu, weather, non-existent ID), set should_retry=False."
                )
            ),
            HumanMessage(
                content=(
                    f"Question: {question}\n"
                    f"Route: {route}\n"
                    f"Policy hits: {len(policy_hits)} | Confidence: {state.get('confidence')}\n"
                    f"DB context: {db_ctx}"
                )
            ),
        ]),
    )

    if not plan.should_retry:
        return {"needs_retry": False, "retry_count": retry_count + 1}

    return {
        "needs_retry": True,
        "retry_count": retry_count + 1,
        "route": plan.refined_route or route,
        "rag_query": plan.refined_rag_query or state.get("rag_query", question),
        "search_term": plan.refined_search_term or state.get("search_term", ""),
    }


def build_generation_messages(state: AgentState) -> list:
    """Build grounded, confidence-aware prompt messages for answer generation/streaming."""
    route = state.get("route", "general")
    history_text = format_history(state.get("history", []))
    question = state.get("standalone_question") or state.get("question", "")

    if route == "general":
        return [
            SystemMessage(
                content=(
                    "You are a friendly Campus AI Assistant for Sigma Institute of Technology. "
                    "Reply briefly and mention you can help with campus policies, student records, "
                    "subject details, enrollments, and academic analytics."
                )
            ),
            HumanMessage(content=f"Chat History:\n{history_text}\n\nQuestion: {question}"),
        ]

    context_parts = []
    policy_context = state.get("policy_context", [])
    if policy_context:
        policy_text = "\n\n".join(
            f"[Source: {p['source']} | Page {p.get('page', 1)} | Section: {p.get('section', 'Overview')}]\n{p['content']}"
            for p in policy_context
        )
        context_parts.append(f"=== CAMPUS POLICY DOCUMENTS ===\n{policy_text}")

    db_context = state.get("db_context", {})
    if db_context:
        context_parts.append(f"=== CAMPUS DATABASE RECORDS ===\n{db_context}")

    full_context = "\n\n".join(context_parts) if context_parts else "No relevant records found."
    confidence = state.get("confidence") or {"level": "low", "score": 0.0}
    conf_level = confidence.get("level", "low")

    confidence_instruction = (
        "Retrieval confidence is LOW. Do NOT guess or fabricate details; if the context lacks the exact answer, clearly state that you do not have that information."
        if conf_level == "low"
        else (
            "Retrieval confidence is MEDIUM. Stick strictly to what is directly supported and mention any missing detail."
            if conf_level == "medium"
            else "Retrieval confidence is HIGH. Provide a clear, direct, fully cited answer."
        )
    )

    system_prompt = (
        "You are the Campus AI Assistant for Sigma Institute of Technology.\n"
        "Think carefully through all retrieved policy rules, student/subject records, and calculations.\n"
        "Answer ONLY using the provided context below. Cite sources inline (e.g., [placement_policy.txt] or [campus.db]).\n"
        f"{confidence_instruction}"
    )

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Chat History:\n{history_text}\n\nContext:\n{full_context}\n\nQuestion: {question}"),
    ]


def generate_answer(state: AgentState) -> dict:
    """Node 6: Confidence-aware grounded answer generation using reasoning LLM."""
    messages = build_generation_messages(state)
    response = reasoning_llm.invoke(messages)
    return {"answer": extract_text(response.content)}
