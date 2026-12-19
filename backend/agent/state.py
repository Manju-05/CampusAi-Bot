from typing import TypedDict, List, Dict, Any


class AgentState(TypedDict, total=False):
    question: str
    history: List[Dict[str, str]]
    standalone_question: str
    intent_summary: str
    rag_query: str
    sub_queries: List[str]
    route: str
    search_term: str
    analytics_type: str
    attendance_threshold: float
    db_filters: Dict[str, Any]
    policy_context: List[Dict[str, Any]]
    db_context: Dict[str, Any]
    confidence: Dict[str, Any]
    validation_reason: str
    retry_count: int
    needs_retry: bool
    answer: str
    sources: List[str]
    citations: List[str]
