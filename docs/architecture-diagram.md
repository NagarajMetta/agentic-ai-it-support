# SmartDesk Architecture Diagram

The diagram shows the application entry points, LangGraph workflow, knowledge
retrieval, ticket lifecycle, persistence, ingestion, and external services.

```mermaid
flowchart LR
    Employee([Employee])

    subgraph Application["Application"]
        UI[Streamlit chat UI<br/>streamlit_app.py]
        Caller[Python caller / API client]
    end

    subgraph Workflow["LangGraph workflow"]
        Graph[SmartDesk workflow]
        Router{Intent router}
        Clarify[Clarification]
        IT[IT support agent]
        HR[HR support agent]
        Ticket[Ticket creation agent]
        Status[Ticket status flow]
        RAG[RAG knowledge agent]
    end

    subgraph Knowledge["Knowledge services"]
        Retrieval[Retrieval service]
        Embedding[Embedding service]
        LLM[LLM service]
        Chroma[(Persistent ChromaDB<br/>vector_store/)]
    end

    subgraph Ticketing["Ticket services"]
        GitHubService[GitHub Issues service]
        Ledger[(Ticket request ledger<br/>SQLite)]
        Checkpoint[(Workflow checkpoints<br/>SQLite)]
    end

    subgraph Ingestion["Knowledge ingestion"]
        Markdown[Markdown knowledge files]
        Loader[Load / clean / chunk]
        IngestEmbed[Embedding service]
        IngestStore[Chroma store]
    end

    subgraph External["External services"]
        EmbedAPI[OpenAI-compatible<br/>embedding API]
        ChatAPI[OpenAI-compatible<br/>chat API]
        GitHub[GitHub Issues API]
    end

    subgraph CrossCutting["Cross-cutting"]
        Observability[Observability<br/>logs, traces, metrics]
        Evaluation[Deterministic evaluation]
    end

    Employee --> UI
    UI -->|invoke / resume with thread_id| Graph
    Caller -->|invoke / resume with thread_id| Graph

    Graph --> Router
    Router -->|IT| IT
    Router -->|HR| HR
    Router -->|ticket request| Ticket
    Router -->|ticket status| Status
    Router -->|ambiguous / out of scope| Clarify

    IT --> RAG
    HR --> RAG
    RAG --> Retrieval
    Retrieval --> Embedding
    Embedding --> EmbedAPI
    Retrieval --> Chroma
    RAG --> LLM
    LLM --> ChatAPI

    Ticket --> GitHubService
    Status --> GitHubService
    GitHubService --> GitHub
    Ticket --> Ledger
    Status --> Ledger
    Graph <-->|pause / resume state| Checkpoint

    Markdown --> Loader
    Loader --> IngestEmbed
    IngestEmbed --> EmbedAPI
    Loader --> IngestStore
    IngestStore --> Chroma

    Graph -. structured events / spans .-> Observability
    Graph -. execution metrics .-> Observability
    Evaluation -. regression checks .-> Graph

    Clarify --> UI
    IT --> UI
    HR --> UI
    Ticket --> UI
    Status --> UI
```

## Runtime paths

- The Streamlit UI and Python callers invoke the same compiled LangGraph
  workflow.
- IT and HR requests use the shared RAG agent, category-filtered retrieval,
  ChromaDB, and an OpenAI-compatible chat API.
- Ticket creation uses an atomic SQLite claim, explicit user approval, and the
  GitHub Issues API. Reconciliation is read-only and never retries a POST
  automatically.
- Ticket status uses locally recorded issue numbers and verified caller
  identity, then retrieves the known issues from GitHub.
- The workflow checkpoint database stores interrupt/resume state. The ticket
  ledger stores request ownership and lifecycle separately.
- The ingestion pipeline loads Markdown documents, creates embeddings, and
  upserts chunks into the same persistent ChromaDB collection used at query
  time.
