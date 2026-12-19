from langgraph.graph import StateGraph, END
from backend.agent.state import AgentState
from backend.agent.nodes import (
    understand_question,
    route_question,
    rag_node,
    db_node,
    validate_context,
    self_correct,
    generate_answer,
)


def decide_after_router(state: AgentState) -> str:
    route = state.get("route", "general")
    if route in ("policy", "both"):
        return "rag_node"
    if route == "database":
        return "db_node"
    return "generate_answer"


def decide_after_rag(state: AgentState) -> str:
    if state.get("route") == "both":
        return "db_node"
    return "validate_context"


def decide_after_validation(state: AgentState) -> str:
    if state.get("needs_retry"):
        return "self_correct"
    return "generate_answer"


def decide_after_correction(state: AgentState) -> str:
    if state.get("needs_retry"):
        return decide_after_router(state)
    return "generate_answer"


def build_graph():
    """
    START -> understand_question -> router -> (rag_node / db_node)
          -> validate_context -> self_correct (if needed) -> generate_answer -> END
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("understand_question", understand_question)
    workflow.add_node("router", route_question)
    workflow.add_node("rag_node", rag_node)
    workflow.add_node("db_node", db_node)
    workflow.add_node("validate_context", validate_context)
    workflow.add_node("self_correct", self_correct)
    workflow.add_node("generate_answer", generate_answer)

    workflow.set_entry_point("understand_question")
    workflow.add_edge("understand_question", "router")

    workflow.add_conditional_edges(
        "router",
        decide_after_router,
        {
            "rag_node": "rag_node",
            "db_node": "db_node",
            "generate_answer": "generate_answer",
        },
    )

    workflow.add_conditional_edges(
        "rag_node",
        decide_after_rag,
        {
            "db_node": "db_node",
            "validate_context": "validate_context",
        },
    )

    workflow.add_edge("db_node", "validate_context")

    workflow.add_conditional_edges(
        "validate_context",
        decide_after_validation,
        {
            "self_correct": "self_correct",
            "generate_answer": "generate_answer",
        },
    )

    workflow.add_conditional_edges(
        "self_correct",
        decide_after_correction,
        {
            "rag_node": "rag_node",
            "db_node": "db_node",
            "generate_answer": "generate_answer",
        },
    )

    workflow.add_edge("generate_answer", END)
    return workflow.compile()


campus_agent = build_graph()


if __name__ == "__main__":
    test_questions = [
        "What is the minimum attendance required for labs and hostel mess rebate?",
        "Show semester-wise CGPA trends across the college.",
        "Which subjects have the highest failure rates?",
    ]
    for q in test_questions:
        print("=" * 60)
        print(f"Q: {q}")
        result = campus_agent.invoke({"question": q, "history": []})
        print(f"Route: {result.get('route')} | Confidence: {result.get('confidence')}")
        print(f"Answer:\n{result.get('answer')}")
        print(f"Citations: {result.get('citations')}")
