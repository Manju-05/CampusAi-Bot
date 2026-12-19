from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import time
from fastapi import FastAPI, HTTPException, UploadFile, File, Request, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.api.schemas import ChatRequest, ChatResponse, ReferenceItem
from backend.agent.graph import campus_agent
from backend.agent.nodes import (
    reasoning_llm,
    extract_text,
    understand_question,
    route_question,
    rag_node,
    db_node,
    validate_context,
    self_correct,
    build_generation_messages,
)
from backend.rag.ingest import ingest_policies, POLICIES_DIR
from backend.db.queries import (
    get_all_summary,
    get_semester_cgpa_trends,
    get_subject_failure_rates,
    get_department_attendance_analysis,
)

app = FastAPI(title="Campus AI Chatbot API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

RATE_LIMIT_MAX = 20
RATE_LIMIT_WINDOW = 60
_request_log: dict[str, list[float]] = defaultdict(list)


def check_rate_limit(client_ip: str):
    """Allow up to RATE_LIMIT_MAX requests per RATE_LIMIT_WINDOW seconds per IP."""
    now = time.time()
    recent = [t for t in _request_log[client_ip] if now - t < RATE_LIMIT_WINDOW]
    if len(recent) >= RATE_LIMIT_MAX:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a minute before asking again.",
        )
    recent.append(now)
    _request_log[client_ip] = recent


def build_references(result: dict) -> list[ReferenceItem]:
    """Build concise reference cards from retrieved policy chunks and DB records."""
    refs: list[ReferenceItem] = []
    for chunk in result.get("policy_context") or []:
        refs.append(
            ReferenceItem(
                title=chunk.get("source", "Policy Document"),
                snippet=chunk.get("content", "")[:320],
                page=chunk.get("page"),
                section=chunk.get("section"),
            )
        )
    db_ctx = result.get("db_context") or {}
    if db_ctx:
        summary_text = str(db_ctx)
        if len(summary_text) > 320:
            summary_text = summary_text[:317] + "..."
        refs.append(
            ReferenceItem(
                title="campus.db (SQLite)",
                snippet=summary_text,
            )
        )
    return refs


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/stats")
def campus_stats():
    return get_all_summary()


@app.get("/analytics")
def campus_analytics(department: str | None = None, threshold: float = 75.0):
    return {
        "semester_cgpa_trends": get_semester_cgpa_trends(department=department),
        "subject_failure_rates": get_subject_failure_rates(department=department),
        "department_attendance": get_department_attendance_analysis(threshold=threshold),
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request):
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(client_ip)

    last_error = None
    history_payload = [{"role": m.role, "text": m.text} for m in req.history]
    for attempt in range(3):
        try:
            result = campus_agent.invoke({
                "question": req.question,
                "history": history_payload,
            })
            return ChatResponse(
                answer=result.get("answer", "No answer generated."),
                route=result.get("route", "unknown"),
                sources=result.get("sources", []),
                citations=result.get("citations", []),
                confidence=result.get("confidence", {}),
                references=build_references(result),
            )
        except Exception as e:
            last_error = e
            if attempt < 2:
                time.sleep(1)
    raise HTTPException(status_code=500, detail=str(last_error))


@app.post("/chat/stream")
def chat_stream(req: ChatRequest, request: Request):
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(client_ip)

    history_payload = [{"role": m.role, "text": m.text} for m in req.history]

    def event_generator():
        try:
            state = {"question": req.question, "history": history_payload}
            state.update(understand_question(state))
            state.update(route_question(state))

            for _ in range(2):
                route = state.get("route", "general")
                if route in ("policy", "both"):
                    state.update(rag_node(state))
                if route in ("database", "both"):
                    state.update(db_node(state))

                state.update(validate_context(state))
                if not state.get("needs_retry"):
                    break
                state.update(self_correct(state))
                if not state.get("needs_retry"):
                    break

            refs = [r.model_dump() for r in build_references(state)]
            meta_payload = {
                "type": "meta",
                "route": state.get("route", "general"),
                "sources": state.get("sources", []),
                "citations": state.get("citations", []),
                "confidence": state.get("confidence", {}),
                "references": refs,
            }
            yield f"data: {json.dumps(meta_payload)}\n\n"

            messages = build_generation_messages(state)
            for chunk in reasoning_llm.stream(messages):
                text = extract_text(chunk.content)
                if text:
                    yield f"data: {json.dumps({'type': 'token', 'text': text})}\n\n"

            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/upload-policy")
def upload_policy(
    file: UploadFile = File(...),
    x_admin_key: str | None = Header(default=None),
):
    admin_key = os.getenv("ADMIN_API_KEY", "").strip()
    if admin_key and x_admin_key != admin_key:
        raise HTTPException(status_code=403, detail="Invalid or missing Admin API key.")

    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower()
    if ext not in {".txt", ".pdf"}:
        raise HTTPException(status_code=400, detail="Only .txt and .pdf files are supported.")

    POLICIES_DIR.mkdir(parents=True, exist_ok=True)
    dest_path = POLICIES_DIR / filename
    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    summary = ingest_policies()
    return {
        "message": f"Uploaded and indexed '{dest_path.name}' successfully.",
        "ingestion": summary,
    }
