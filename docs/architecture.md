# Architecture

## High-level architecture

The MVP is a Streamlit application backed by one explicit LangGraph workflow. The workflow identifies the user's intent and routes the request to knowledge assistance, GitHub issue creation, GitHub issue status retrieval, or clarification. Python service modules handle retrieval and external API operations.

```mermaid
flowchart TD
    U[User] --> UI[Streamlit UI]
    UI <--> S[Conversation state]
    UI --> G[LangGraph workflow]
    G --> R[Intent routing]
    R -->|Knowledge question| K[Knowledge service]
    K --> C[(ChromaDB)]
    K --> L[Supplied LLM API]
    K --> Q{Enough confidence?}
    Q -->|Yes| A[Answer with knowledge context]
    Q -->|No| E[Offer human escalation]
    R -->|Create issue| V[Validate required issue fields and configuration]
    V -->|Invalid| CL[Ask for clarification or corrections]
    V -->|Valid| GC[GitHub issue service]
    GC --> GHC[GitHub issue creation API]
    GHC -->|Success| CR[Verify response and return issue details]
    GHC -->|Known safe transient failure| CRT[Bounded retry with backoff]
    CRT --> GHC
    GHC -->|Permanent error or ambiguous outcome| ER[Report failure or uncertainty]
    R -->|Check issue status| GS[GitHub issue service]
    GS --> GHS[GitHub issue status API]
    GHS -->|Success| SR[Report issue status]
    GHS -->|Transient failure| SRT[Bounded status retry]
    SRT --> GHS
    GHS -->|Not found, permanent error, or retries exhausted| ER
    R -->|Unclear| CL
    L -. transient failure .-> LR[Bounded LLM retry]
    LR -. attempts remain .-> L
    LR -. retries exhausted .-> ER
    C -. retrieval error .-> ER
    A --> UI
    E --> UI
    CR --> UI
    SR --> UI
    CL --> UI
    ER --> UI
    D[IT knowledge documents] --> I[Document ingestion]
    I --> EM[Embedding model]
    I --> C
    G -. errors and diagnostics .-> LOG[Logging]
    K -. errors and diagnostics .-> LOG
    GC -. errors and diagnostics .-> LOG
    GS -. errors and diagnostics .-> LOG
    ER -. diagnostics .-> LOG
```

Retry loops in this diagram are bounded by a configured attempt limit. The create-issue API is retried only when it is known that the request was not submitted; an ambiguous timeout follows the failure/uncertainty path to avoid accidentally creating a duplicate issue.

## Component descriptions

| Component | Responsibility |
|---|---|
| Streamlit UI | Collect user messages and display answers, clarifications, escalation offers, and issue results. |
| Conversation state | Keep recent relevant turns and structured workflow details for the active Streamlit session. It is temporary and is not assumed to survive session clearing or application restart. |
| LangGraph workflow | Represent workflow state and sequence the request through intent routing and the chosen operation. Receives relevant conversation context and returns updated state for the next turn. |
| Intent routing | Select a supported path: knowledge assistance, issue creation, issue status, or clarification. |
| Knowledge service | Retrieve relevant content from ChromaDB and use the supplied LLM API to produce a grounded answer. |
| Confidence / escalation step | Use retrieval relevance and answer support as evidence gates; answer only when the configured policy is met, otherwise offer escalation. |
| Document ingestion | Prepare knowledge documents, create embeddings with a compatible embedding model, and store vectors and source metadata in ChromaDB. This is separate from processing a user question. |
| GitHub issue service | Validate required issue fields and repository configuration before submission, then encapsulate issue creation and retrieval through the GitHub Issues API. |
| Logging, retries, and error handling | Report failures clearly and log safe diagnostics. Retry only bounded, transient failures where repeating the operation is safe; do not blindly repeat an issue-creation request after an ambiguous timeout. |

## Data flow

### Knowledge assistance (RAG)

1. The user submits a question in Streamlit.
2. The workflow receives the message and relevant active-conversation context.
3. Intent routing selects the knowledge path.
4. The knowledge service searches ChromaDB for relevant indexed passages.
5. The supplied LLM API uses the question and retrieved passages to draft an answer.
6. The confidence step checks the configured retrieval relevance and answer-grounding policy. If evidence is insufficient or borderline, the workflow offers escalation instead of presenting an unsupported answer as reliable.
7. Streamlit displays the answer or escalation offer.

Knowledge content follows a separate ingestion path: documents are prepared, converted to vectors by an embedding model, then stored in ChromaDB with source metadata. The same compatible embedding model and settings must be used when embedding user queries. The supplied LLM API may provide this model, but that is unconfirmed.

### Ticket creation

1. The user requests a support issue.
2. Intent routing selects issue creation. The workflow collects any information required by the chosen issue format.
3. Before any API call, validate required fields and configured repository details. If validation fails, explain what is missing or invalid and ask the user to correct it.
4. The GitHub issue service sends a validated request to the configured repository through the GitHub Issues API.
5. On success, verify the response contains the expected issue details and return the issue's identifying information to the user.
6. For safe transient failures, apply a small bounded retry policy with backoff. Do not retry validation errors, authorization/other permanent client errors, or an issue-creation timeout with an ambiguous outcome: the issue may already have been created. Report the uncertainty and advise checking GitHub before manually retrying.
7. On final failure, report that creation was not confirmed and log diagnostic information without credentials.

Whether issue creation requires a separate user confirmation step is an assumption to confirm; field and configuration validation is required before the API call.

### Ticket status

1. The user asks for an issue's status and provides enough information to identify it.
2. Intent routing selects issue status retrieval.
3. The GitHub issue service requests issue data from the GitHub Issues API. It may retry bounded transient failures, but should not retry not-found or authorization responses.
4. The application summarizes the returned status for the user.
5. Missing issue data, exhausted retries, or API failures are reported clearly and logged safely.

## Workflow summaries

### RAG workflow

`Question + relevant active-session context → intent routing → ChromaDB retrieval → LLM grounded response → configurable confidence decision → answer or escalation offer`

### Issue creation workflow

`Creation request → intent routing → collect details → validate fields/configuration → GitHub Issues API → verify response → return issue information`

`Transient safe failure → bounded retry → success or clear failure`; `ambiguous create timeout → do not blindly retry → report uncertain outcome and advise checking GitHub`

### Issue status workflow

`Status request → intent routing → identify issue → GitHub Issues API → bounded retry for transient failures → report status or explain lookup failure`

## Conversation state and multi-turn context

Streamlit holds the active conversation's recent messages for the current session and passes relevant history into the LangGraph workflow. The workflow state should also carry structured values needed to continue an operation, such as the current intent, a collected issue identifier, or incomplete issue details. This avoids depending on free-form model memory alone.

Use only relevant context for a follow-up. If the history does not identify a needed value, or contains conflicting values, ask the user to clarify rather than infer it. The MVP does not promise persistence across session clearing or application restarts. Durable conversation storage is an open requirement, not included by assumption.

## Proposed confidence and escalation policy

The initial policy is a configurable evidence gate:

1. Retrieve passages and assess whether their relevance meets a configured minimum.
2. Check that the proposed answer is supported by the retrieved passages using a configured grounding check/threshold.
3. Answer only when all required checks pass. If retrieval is empty, a check fails, or the result is borderline, say the answer cannot be confirmed and offer the agreed human escalation path.
4. Honor a direct user request for escalation.

The capstone brief does not provide threshold values or a scoring method. Keep relevance and grounding thresholds configurable; calibrate and validate them with representative supported, unsupported, and ambiguous questions before use. Do not assume raw ChromaDB distances have a universal cutoff; their interpretation depends on the embedding and distance configuration. Escalation's final destination is also not defined by the brief.

## Retry and error handling

- Retry only transient failures (for example, selected timeouts, rate limits, or server errors) with a small configured attempt limit and backoff.
- Do not retry invalid input, not-found responses, or permanent authorization/configuration failures.
- Retrying read-only status lookups is generally safe within the configured limit.
- Issue creation changes external state. If a timeout occurs after submission and the result is unknown, do not automatically repeat the create call; the first request may have succeeded. Report that the outcome is uncertain and direct the user to check the repository before retrying. Retry only when it is known the request was not submitted or a safe duplicate-prevention mechanism is established.
- For exhausted retries or non-retryable errors, return a clear failure message and record a sanitized diagnostic event. Never log credentials.
- A ChromaDB/retrieval failure must not be presented as “no matching knowledge”; surface it as a service failure and offer the configured fallback/escalation path.

## Boundaries and assumptions

- The architecture uses the supplied LLM API for language tasks. Availability of embeddings from that API is unconfirmed.
- ChromaDB stores searchable vectors; a compatible embedding model dependency is required for both ingestion and query-time retrieval. The same model/configuration must be used consistently. Whether it is supplied by the LLM API or a separate service is unconfirmed.
- The target GitHub repository, authentication method, and issue fields are not specified.
- The brief does not identify a live human-support system. An escalation offer can be included, but the eventual handoff mechanism must be decided separately.
- Session-scoped conversation state is the proposed MVP behavior; long-term persistence is not specified.
- The confidence signals, threshold values, retry limits, and backoff values are configurable implementation choices requiring validation; they are not given by the brief.
- A separate user confirmation before issue submission is optional pending confirmation; pre-submission field/configuration validation is part of the proposed workflow.