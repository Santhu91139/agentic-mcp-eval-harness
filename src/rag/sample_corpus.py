from src.rag.chunker import Document

SAMPLE_DOCUMENTS: list[Document] = [
    Document(
        doc_id="runbook-auth",
        title="Auth Service OAuth Key Rotation Runbook",
        category="runbook",
        text=(
            "When auth-service shows degraded latency after an OAuth key rotation, "
            "first verify token cache invalidation across worker nodes. "
            "Check open high-severity incident tickets for auth-service before rolling back. "
            "Retry logic should use exponential backoff with a cap of three attempts "
            "for transient 503 responses, and never retry 401 unauthorized errors."
        ),
    ),
    Document(
        doc_id="runbook-payments",
        title="Payments API Webhook Reliability Guide",
        category="runbook",
        text=(
            "Payments API webhooks must be idempotent using the event_id header. "
            "If intermittent timeouts occur during webhook retry batches, inspect queue depth "
            "and confirm downstream database transaction latency stays below 100ms. "
            "Escalate to the on-call backend engineer if uptime drops below 99.5 percent."
        ),
    ),
    Document(
        doc_id="guide-rag",
        title="RAG Chunking and Knowledge Placement Policy",
        category="policy",
        text=(
            "Use sentence chunking for policy documents and runbooks so procedural steps "
            "stay intact. Use fixed-size overlapping chunks for dense logs or transcripts. "
            "Store static behavioral rules in the system prompt, evolving runbooks in the "
            "Chroma RAG index, and exact entity relationships in structured tables or ontologies."
        ),
    ),
]