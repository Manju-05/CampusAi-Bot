from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    text: str


class ReferenceItem(BaseModel):
    title: str
    snippet: str
    page: int | None = None
    section: str | None = None


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User's campus question")
    history: list[ChatMessage] = Field(default_factory=list, description="Recent chat history")


class ChatResponse(BaseModel):
    answer: str
    route: str
    sources: list[str]
    citations: list[str] = Field(default_factory=list)
    confidence: dict = Field(default_factory=dict)
    references: list[ReferenceItem] = Field(default_factory=list)
