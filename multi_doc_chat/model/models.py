from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class PromptType(str, Enum):
    CONTEXTUALIZE_QUESTION = "contextualize_question"
    CONTEXT_QA = "context_qa"


class ChatAnswer(BaseModel):
    answer: str = Field(description="Answer returned by the conversational RAG pipeline")


class ChatMessage(BaseModel):
    role: str = Field(description="'human' or 'ai' / 'assistant'")
    content: str = Field(description="Content of the message")


class SourceCitation(BaseModel):
    source: str = Field(description="Filename or identifier of the source document")
    page: Optional[int] = Field(default=None, description="1-indexed page number if available (e.g. for PDFs)")
    snippet: str = Field(default="", description="Relevant text passage snippet from the document chunk")


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", description="Session identifier for multi-user isolation")
    query: str = Field(..., description="User question")
    chat_history: List[ChatMessage] = Field(default=[], description="Previous conversation turns")


class ChatResponse(BaseModel):
    session_id: str
    query: str
    answer: str
    citations: List[SourceCitation] = Field(default=[], description="Source document citations with page numbers and excerpts")
    cache_hit: bool = False
    cache_tier: Optional[str] = None
    latency_ms: float
    run_id: Optional[str] = None


class FeedbackRequest(BaseModel):
    run_id: str = Field(..., description="LangSmith Run ID")
    score: float = Field(..., ge=0.0, le=1.0, description="Score from 0.0 (negative) to 1.0 (positive)")
    key: str = Field(default="user_satisfaction", description="Feedback metric key")
    comment: Optional[str] = Field(default=None, description="Optional user comment or reason")


class FeedbackResponse(BaseModel):
    success: bool
    feedback_id: Optional[str] = None
    message: str


class IngestResponse(BaseModel):
    session_id: str
    files: List[str]
    chunks_count: int
    message: str
    security_scan_status: str = Field(default="clean", description="'clean' or 'suspicious'")
    security_warnings: List[str] = Field(default=[], description="List of detected adversarial or injection warnings")


class HealthResponse(BaseModel):
    status: str
    active_sessions: int
    model_name: str
    embedding_provider: str
    caching_enabled: bool
    langsmith_tracing: bool = False
    langsmith_project: Optional[str] = None
    persistence_enabled: bool = True


class AlertsResponse(BaseModel):
    statistics: dict
    recent_alerts: list


class CacheStatsResponse(BaseModel):
    total_queries: int = Field(default=0, description="Total cache lookup queries executed")
    total_hits: int = Field(default=0, description="Total queries served from cache")
    hits_l1: int = Field(default=0, description="Total Tier-1 exact match cache hits")
    hits_l2: int = Field(default=0, description="Total Tier-2 vector similarity cache hits")
    misses: int = Field(default=0, description="Total cache misses requiring full RAG/LLM synthesis")
    hit_rate_pct: float = Field(default=0.0, description="Cache hit percentage (0.0 - 100.0%)")
    cached_entries: int = Field(default=0, description="Current number of cached entries")
    estimated_latency_saved_ms: float = Field(default=0.0, description="Estimated total latency saved in milliseconds")
    estimated_cost_saved_usd: float = Field(default=0.0, description="Estimated LLM API cost saved in USD")
    redis_connected: bool = Field(default=False, description="Whether Redis distributed caching is active")

