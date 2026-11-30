import io
import json
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from multi_doc_chat.src.document_chat.retrieval import ConversationalRAG


def test_citation_extraction_from_documents():
    """Unit test for ConversationalRAG._extract_citations with page numbers and snippets."""
    docs = [
        Document(
            page_content="The Transformer model is based entirely on attention mechanisms.",
            metadata={"source": "data/session_1/attention_paper.pdf", "page": 0},
        ),
        Document(
            page_content="Multi-head attention allows joint attendance across representation subspaces.",
            metadata={"source": "data/session_1/attention_paper.pdf", "page": 4},
        ),
        Document(
            page_content="Agentic AI systems can plan and execute multi-step workflows.",
            metadata={"source": "data/session_1/agentic_notes.txt"},
        ),
    ]

    citations = ConversationalRAG._extract_citations(docs)
    assert len(citations) == 3

    # Check 1st citation: PDF page 0 -> page 1 (1-indexed for display)
    assert citations[0].source == "attention_paper.pdf"
    assert citations[0].page == 1
    assert "Transformer model" in citations[0].snippet

    # Check 2nd citation: PDF page 4 -> page 5
    assert citations[1].source == "attention_paper.pdf"
    assert citations[1].page == 5
    assert "Multi-head attention" in citations[1].snippet

    # Check 3rd citation: TXT file has no page number -> None
    assert citations[2].source == "agentic_notes.txt"
    assert citations[2].page is None
    assert "Agentic AI systems" in citations[2].snippet


def test_chat_endpoint_returns_citations(client: TestClient):
    """Integration test verifying POST /api/v1/chat returns citations."""
    session_id = "test_citations_session"
    content = b"Reinforcement Learning with Human Feedback (RLHF) aligns LLM generation to user intent."
    files = [("files", ("rlhf_guide.txt", io.BytesIO(content), "text/plain"))]

    # Ingest document
    ingest_resp = client.post("/api/v1/ingest", files=files, data={"session_id": session_id})
    assert ingest_resp.status_code == 200

    # Query chat endpoint
    chat_resp = client.post(
        "/api/v1/chat",
        json={"session_id": session_id, "query": "What is RLHF used for?"},
    )
    assert chat_resp.status_code == 200
    data = chat_resp.json()

    assert "citations" in data
    assert isinstance(data["citations"], list)
    assert len(data["citations"]) > 0

    first_cite = data["citations"][0]
    assert first_cite["source"] in ("rlhf_guide.txt", "document") or first_cite["source"].endswith(".txt")
    assert "snippet" in first_cite
    assert len(first_cite["snippet"]) > 0


def test_chat_stream_endpoint_delivers_citations(client: TestClient):
    """Integration test verifying POST /api/v1/chat/stream delivers citations in SSE completion event."""
    session_id = "test_stream_citations_session"
    content = b"Self-RAG utilizes reflection tokens to evaluate context relevance and answer quality."
    files = [("files", ("self_rag_paper.txt", io.BytesIO(content), "text/plain"))]

    # Ingest document
    ingest_resp = client.post("/api/v1/ingest", files=files, data={"session_id": session_id})
    assert ingest_resp.status_code == 200

    # Query stream endpoint
    stream_resp = client.post(
        "/api/v1/chat/stream",
        json={"session_id": session_id, "query": "How does Self-RAG evaluate context?"},
    )
    assert stream_resp.status_code == 200
    assert "text/event-stream" in stream_resp.headers.get("content-type", "")

    # Parse SSE events
    done_event_found = False
    citations_received = None

    for line in stream_resp.text.split("\n\n"):
        if line.startswith("data: "):
            try:
                payload = json.loads(line[6:])
                if payload.get("done") is True:
                    done_event_found = True
                    citations_received = payload.get("citations")
            except Exception:
                pass

    assert done_event_found is True
    assert citations_received is not None
    assert isinstance(citations_received, list)
    assert len(citations_received) > 0
    assert any("snippet" in c and len(c["snippet"]) > 0 for c in citations_received)
