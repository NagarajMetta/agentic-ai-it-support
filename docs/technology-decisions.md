# Technology Decisions

This document records the technologies named in the capstone brief and their intended MVP roles. These are planned decisions; implementation details such as the LLM provider's embedding support still need confirmation.

## Selected technology

| Technology | Purpose | Why it was selected |
|---|---|---|
| Python | Application language and integration code. | It is specified in the capstone stack and supports the selected AI, UI, and testing libraries. |
| LangGraph | Define the request workflow, state, and intent-based routing. | The project needs multiple explicit paths and multi-turn context. A graph makes those paths visible and testable without requiring autonomous agents. |
| ChromaDB | Store and search vector representations of IT knowledge. | RAG requires retrieval of semantically relevant content; ChromaDB is the selected vector store. It does not itself choose or create the embedding model, so an embedding model dependency is required. |
| Supplied LLM API | Classify or interpret requests and generate responses grounded in retrieved content. | It is the model API provided for the project, avoiding an unrequested provider choice. |
| GitHub Issues API | Create support issues and retrieve issue status. | Both capabilities are explicit project requirements, and GitHub Issues is the selected ticket interface. |
| Streamlit | Present the conversational interface. | It is specified in the stack and keeps the MVP UI within the selected Python ecosystem. |
| Pytest | Test workflow paths, service behavior, and error handling. | It is specified in the stack and supports automated regression checks. |

## Why these choices fit the MVP

- **One graph instead of multiple autonomous agents:** The required behaviors are a small set of known routes. Explicit nodes and edges are easier for a learner to understand and for tests to verify.
- **A vector store for knowledge retrieval:** Semantic retrieval can find relevant passages even when a user's wording differs from the document wording.
- **A service boundary around APIs:** Keeping LLM and GitHub calls behind small Python modules makes failures easier to handle and services easier to mock in tests.
- **A simple Python UI:** Streamlit provides a path to a working demonstration without introducing a separate frontend stack.
- **One consistent embedding model:** Use compatible model and configuration settings to embed documents and user queries; otherwise their vectors may not be comparable for retrieval.

## Alternatives considered

These are examples of alternatives, not requirements to evaluate or adopt.

| Area | Selected | Possible alternatives | Reason to retain the selected option for the MVP |
|---|---|---|---|
| Workflow orchestration | LangGraph | Direct Python functions or another workflow framework | LangGraph is already in the specified stack and represents stateful routing explicitly. |
| Vector storage | ChromaDB | FAISS or a managed vector database | ChromaDB is already in the specified stack; a managed service is unnecessary unless deployment needs require it. |
| User interface | Streamlit | A command-line interface or a web framework with a separate frontend | Streamlit is already in the specified stack and suits a compact demonstration. |
| Ticket tracking | GitHub Issues API | A dedicated IT service-management platform | GitHub Issues is specified; other platforms would add integration and setup work beyond the brief. |
| Testing | Pytest | Python's built-in `unittest` | Pytest is specified and is a common fit for concise Python tests. |
| LLM integration | Supplied LLM API | Another hosted or locally run model | The supplied API is a project constraint; switching providers would be outside the current scope. |

## Dependencies and external services

### Planned Python dependencies

- LangGraph, ChromaDB, Streamlit, and Pytest.
- The supplied LLM provider's Python SDK, if available, or an HTTP client supported by the project.
- A compatible embedding model or embedding API. This is required to embed both indexed documents and user queries for ChromaDB. Use the same model and relevant settings for both. The supplied LLM API may include embeddings, but this is not confirmed; if not, a separate embedding dependency must be selected. Its package/model choice is intentionally left open rather than assumed.
- A GitHub API client or HTTP client for the GitHub Issues API.

Exact package names and versions should be selected during implementation after checking the supplied API's documentation and the Python environment.

### External APIs and configuration

- **Supplied LLM API:** Requires provider-specific endpoint/model details and a credential. Whether it also supplies embeddings is an open question.
- **GitHub Issues API:** Requires the target repository and suitable authentication/permissions. Keep credentials outside source control.
- **Embedding service/model:** Required for ChromaDB vector search unless supplied by the LLM API. Ingestion and query-time vectors must use the same compatible model and settings.

## Technical risks

| Risk | Impact | Mitigation for the MVP |
|---|---|---|
| Embedding service not identified or inconsistent | RAG cannot create vectors, or query vectors may not match the indexed document vectors. | Confirm embedding availability and use the same compatible model and settings for indexing and search. |
| Low-quality or outdated knowledge documents | Retrieval and answers may be incomplete or misleading. | Begin with a small reviewed document set and make source material visible where practical. |
| Confidence policy is undefined | The system may answer when it should escalate, or escalate too often. | Agree on a simple initial policy and test it with representative supported and unsupported questions. |
| LLM intent errors or unsupported output | Requests may take the wrong path or produce unreliable answers. | Limit routes to known actions, validate required data in Python, and clarify ambiguous requests. |
| GitHub API errors or rate limits | Creation or status lookup may fail. | Handle errors explicitly, use sensible timeouts, and never report success unless the API confirms it. |
| Credential exposure | A leaked token could allow unauthorized repository access. | Keep secrets in environment/secret storage, limit permissions, and redact them from logs. |
| Conversation state is temporary | Context may disappear after a session ends or the app restarts. | Treat persistence as an open requirement; do not imply that MVP session context is durable. |
| Unspecified escalation destination | The application may offer escalation without a real human handoff. | Confirm whether GitHub issue creation is the intended handoff or whether another support channel is required. |

## Decisions still to confirm

1. Does the supplied LLM API include an embedding endpoint, or should a separate embedding model be used?
2. Which support documents and formats should be indexed?
3. Which repository and GitHub permissions should the app use?
4. What does human escalation mean for this capstone: an offer to create a GitHub issue, or a connection to another human-support channel?
5. What confidence policy is acceptable, and must conversation context survive a restart?
