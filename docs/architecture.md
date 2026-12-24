# SmartDesk AI Architecture

## Scope and runtime

SmartDesk is a Python application composed of a Streamlit chat UI, specialist
agents, services, and a LangGraph workflow. A Python caller can also invoke the
compiled graph directly and is responsible for presenting interrupt payloads
and resuming the graph.

The workflow is built by `build_smartdesk_workflow` in `app/workflow/smartdesk_workflow.py`. It uses deterministic rules from `app/workflow/router.py`, typed shared state from `app/workflow/state.py`, and a file-backed SQLite checkpointer by default.

## Components and responsibilities

| Component | Responsibility |
|---|---|
| Intent router | Deterministically identifies `it`, `hr`, `ticket`, `ticket_status`, or `clarify`. Ticket-status phrases are checked before ticket creation and IT/HR keywords; ambiguous, mixed, and unrelated questions are clarified. |
| IT support agent | Calls the shared RAG agent with the `it` category and IT-specific response instructions. |
| HR support agent | Calls the shared RAG agent with the `hr` category and HR-specific response instructions. |
| RAG knowledge agent | Uses retrieved passages as evidence for an OpenAI-compatible chat-completion request. If retrieval returns no passages, it returns a knowledge-base insufficiency response without calling the LLM. |
| Retrieval service | Embeds the question, searches ChromaDB with an optional category filter, and returns up to three chunks by default. Its default minimum similarity is `0.40`. |
| Embedding service | Generates query and document vectors through the configured OpenAI-compatible embedding API. The default embedding model is `text-embedding-3-small`. |
| ChromaDB store | Persists the `it_support_knowledge` collection under `vector_store/` by default, using cosine distance and source/category metadata. |
| LLM service | Generates grounded responses through the configured OpenAI-compatible chat-completion API. The default chat model is `gpt-4o-mini`. |
| Ticket creation/status agent | Validates and prepares ticket details without an API call, invokes issue creation only after explicit confirmation, and retrieves status for known issue numbers. |
| GitHub Issues service | Creates issues and retrieves known issues from the configured repository. It validates responses and reports timeouts and ambiguous creation outcomes without retrying the POST. |
| Ticket request ledger | Stores ticket request ownership and lifecycle in SQLite, including created issue number, URL, title, and normalized employee email association. It atomically claims a request before the GitHub call and supports lookup of created tickets by email. |
| LangGraph checkpointer | Persists graph state independently of the ticket ledger so an interrupted workflow can be resumed using its original `thread_id`. |

By default, the workflow creates one `RAGKnowledgeAgent` and injects it into both specialist agents. Tests or callers may provide agent, checkpointer, and ledger instances to the workflow builder.

## Architecture diagram

For the current, dedicated diagram, see
[SmartDesk Architecture Diagram](architecture-diagram.md).

The detailed Mermaid diagram below shows the implemented request and recovery
paths:

```mermaid
flowchart TD
    U[Caller / application] -->|question and state| R[LangGraph router]
    R -->|IT| IT[ITSupportAgent]
    R -->|HR| HR[HRSupportAgent]
    IT --> RA[Shared RAGKnowledgeAgent]
    HR --> RA
    RA --> RS[RetrievalService]
    RS --> ES[EmbeddingService]
    ES --> EA[OpenAI-compatible embedding API]
    RS --> C[(Persistent ChromaDB<br/>vector_store/)]
    RA --> LS[LLMService]
    LS --> LA[OpenAI-compatible chat API]
    IT -->|answer and sources| U
    HR -->|answer and sources| U
    R -->|ambiguous, mixed, or out of scope| CL[Clarification node]
    CL --> U

    R -->|ticket status| AUTH[Require trusted caller identity]
    AUTH -->|missing or mismatched| AUTHERR[Safe identity error]
    AUTH -->|verified email| EMAIL[Collect/validate email]
    EMAIL --> LEDLOOKUP[Find created issue numbers in SQLite ledger]
    LEDLOOKUP -->|known issue numbers only| GETISSUE[GET each GitHub issue by number]
    GETISSUE --> GH
    GETISSUE -->|one result| STATUS[Return number, title, state, link, dates]
    GETISSUE -->|multiple results| SELECT[Interrupt for numbered selection]
    SELECT -. resume with original thread_id .-> CP
    SELECT --> STATUS
    AUTHERR --> U
    STATUS --> U

    R -->|ticket request| COL[Collect required details]
    COL --> PREP[Validate and prepare ticket]
    PREP --> PREVIEW[Show preview and interrupt]
    PREVIEW -->|decline| CANCEL[Cancel request]
    PREVIEW -->|approve| CLAIM[Atomic SQLite creation claim]
    CLAIM -->|created| REC[Return stored result]
    CLAIM -->|creating / uncertain| CHECK{Creating older than 60 seconds?}
    CHECK -->|no| PROGRESS[Return in-progress response]
    CHECK -->|yes, or already uncertain| MARK[Mark uncertain if needed]
    MARK --> LOOKUP[Search up to 1000 GitHub issues for exact request marker]
    LOOKUP -->|GET issues| GH[GitHub Issues API]
    LOOKUP -->|one matching issue| SAVE[Persist recovered issue in ledger]
    LOOKUP -->|none, multiple, or lookup error| UNC[Remain uncertain; no POST retry]
    CLAIM -->|cancelled| CANCELLED[Return cancelled response]
    CLAIM -->|claim acquired| TCA[TicketCreationAgent]
    TCA --> GIS[GitHubIssuesService]
    GIS -->|POST issue| GH
    GH -->|confirmed response| SAVE
    GH -->|ambiguous outcome| UNC
    SAVE --> U
    REC --> U
    PROGRESS --> U
    CANCELLED --> U
    CANCEL --> U
    UNC --> U

    R -. graph state per thread_id .-> CP[(SQLite checkpoint DB)]
    CLAIM -. request lifecycle .-> LED[(SQLite ticket ledger)]
```

The diagram shows the implemented paths. In particular, the graph does not include a separate confidence-classification service or automatic retry of an uncertain issue creation. Marker reconciliation is a read-only lookup used only to recover a prior request.

## IT and HR knowledge flow

1. The caller supplies a question to the graph.
2. The router uses regular-expression keyword rules to select IT, HR, ticket creation, ticket status, or clarification. If it finds both IT and HR intent, neither, or no usable question, it chooses clarification rather than guessing.
3. The IT or HR specialist calls the shared RAG agent with its own category filter and instructions.
4. The retrieval service creates a query embedding and queries the persistent ChromaDB collection for up to three chunks. IT and HR searches are filtered by their category. Results whose derived similarity is below the configured default threshold (`0.40`) are discarded.
5. If no chunks remain, the RAG agent returns a message that the knowledge base did not provide sufficiently relevant information. If evidence exists, the RAG agent sends the question and retrieved text to the LLM with instructions to answer from that evidence.
6. The specialist returns the answer and source chunks in the workflow state.

The similarity threshold is a retrieval filter, not an answer-confidence probability. There is no separate automated fact-checking or hybrid keyword/vector search step. Markdown knowledge documents are loaded from `data/knowledge_base/`; the first directory level determines the category. Ingestion cleans and chunks the documents, generates embeddings, upserts them, and removes stale chunks.

## Ticket creation flow

1. The router recognizes an explicit ticket request. Ticket operations require a non-empty `thread_id` in the LangGraph configuration. If the caller is resuming an interrupted operation, it must reuse the same `thread_id`.
2. The workflow collects `employee_email`, `issue_summary`, and `issue_description`; `category` and `priority` are optional.
3. The ticket creation agent validates these values and prepares a title and body without contacting GitHub. The workflow records or retrieves the ticket request in the ledger.
4. The workflow interrupts with a preview and asks whether to create the issue. An explicit no cancels the request. Unclear answers prompt for a clear yes or no.
5. On explicit approval, the ledger atomically claims the request by changing it from `awaiting_confirmation` to `creating`. The SQLite transaction is committed before the GitHub HTTP request, so the database lock is not held during network I/O.
6. The ticket creation agent adds a request marker (`<!-- smartdesk-ticket-request:<request_id> -->`) to the issue body and calls the GitHub Issues service.
7. After a confirmed GitHub response, the workflow stores the issue number, URL, and title in the ledger and returns the issue link.
8. If the request has already been created, the workflow returns the stored issue details. A `creating` request younger than the 60-second recovery grace is reported as in progress. A stale `creating` request, or an `uncertain` request, is reconciled by listing up to ten pages (1,000 issues) and matching the exact marker. A unique match is persisted as `created`; no match, an ambiguous duplicate marker, a longer repository history, or a lookup failure leaves the request `uncertain`.

The GitHub service uses finite request timeouts and does not retry POST requests. Timeouts, connection failures, and ambiguous API outcomes are treated conservatively as uncertain. Marker reconciliation performs GET requests only. Even when the lookup finds no marker, the workflow does not retry the POST automatically: absence is not sufficient proof that a prior request cannot still appear. Definitive failures that the creation agent classifies as safe to retry can release the claim back to `awaiting_confirmation` for a new explicit approval; this is not an automatic retry loop.

## Ticket status retrieval

1. The router recognizes status requests such as “What is the status of my ticket?”, “Show my open tickets,” or “I want an update on my issue” before ticket-creation patterns.
2. The caller must put a verified employee address in `configurable.authenticated_email`. This value is an application-trusted identity claim, not user input. The workflow fails closed if it is missing or invalid.
3. If the employee email is missing from workflow state, the graph interrupts to collect it. The entered address must be syntactically valid and match the verified caller address case-insensitively. The caller must use the same `thread_id` when resuming.
4. `TicketRequestLedger.list_created_for_employee` queries only locally recorded `created` requests with a matching normalized email and issue number. The workflow does not search GitHub issue bodies by email.
5. `TicketCreationAgent.get_ticket_status` calls `GitHubIssuesService.get_issue` for each known issue number. The service validates the issue number, title, open/closed state, URL, and optional creation/update dates. GitHub API errors, timeouts, and malformed responses return a safe workflow error; no issue data is fabricated.
6. No matches produce a clear no-ticket response. One match returns its number, title, current state, URL, and available dates. Multiple matches are presented as numbered choices; the selection interrupt and ticket list are checkpointed and resumed on the same thread.

The ledger schema is migrated in place to add a nullable `employee_email` column and an index. The email association is recorded in the same SQLite transaction that marks a ticket created, including when a previously created issue is recovered by its request marker. Existing rows without an email association remain unmapped; the system does not infer owners by searching GitHub descriptions. Employee email is personal data stored in the local ledger, whose encryption and retention policies are outside this repository.

## Ticket ledger, checkpointing, and thread ownership

The ticket ledger and LangGraph checkpointer serve separate purposes and use separate SQLite files by default:

- `data/runtime/ticket_requests.sqlite3` stores the ticket request ID, its owning thread ID, lifecycle status, created issue details, and (for created tickets) normalized employee email.
- `data/runtime/workflow_checkpoints.sqlite3` stores LangGraph state needed to resume an interrupted thread.

The ledger lifecycle is:

| Status | Meaning and replay behavior |
|---|---|
| `awaiting_confirmation` | The request is prepared and awaiting explicit approval. `approved` is recorded in LangGraph checkpoint state, not as a separate durable ledger status. |
| `creating` | A caller acquired the atomic claim before sending a POST. Recent requests return in progress; after 60 seconds the workflow marks the request uncertain and performs marker reconciliation. |
| `created` | The confirmed or reconciled issue number, URL, and title are stored. Replay returns those details and does not create another issue. |
| `uncertain` | GitHub may have created the issue, but the result was not confirmed or persisted. Replay performs marker reconciliation; a missing/ambiguous result or lookup failure stays uncertain, with no POST retry. |
| `cancelled` | The request was declined. It cannot be used to create an issue. |

`failed` is a workflow result, not a ledger status. When the creation agent classifies a failure as definitive, the ledger claim is released to `awaiting_confirmation`; another POST still requires a new explicit user approval.

`claim_creation` uses a short `BEGIN IMMEDIATE` transaction and only the caller that changes the state from `awaiting_confirmation` to `creating` may proceed to the GitHub service. Concurrent approvals for the same request therefore cannot both acquire the claim. Other requests can progress independently aside from SQLite's short write-transaction serialization; no ledger transaction is held across the network call.

The ledger associates each request ID with its original thread ID. A conflicting thread cannot take ownership of the request. The workflow also fails closed when it detects a progressed checkpoint without a compatible ledger record, or incompatible checkpoint and ledger states, rather than starting a new POST.

The default checkpointer is file-backed and survives process restarts as long as the database file remains available and the original `thread_id` is reused. The `ManagedSqliteSaver` connection has an explicit `close()` lifecycle; callers that manage the checkpointer should close it during shutdown. The workflow builder also accepts an injected checkpointer and database path.

## Failure and recovery boundaries

- **Crash after claim, before POST:** The ledger can remain `creating`. After the 60-second grace, replay checks GitHub for the marker. If no match is found, the request becomes/remains `uncertain`; the workflow never infers that retrying is safe.
- **POST succeeds, ledger persistence fails:** The graph reports an uncertain outcome and attempts to mark the ledger uncertain. On replay, marker lookup can find the issue and persist its result without another POST.
- **Timeout or ambiguous service response:** The request becomes `uncertain`; a later replay performs a read-only marker lookup. A match recovers the created issue. A missing marker or lookup failure remains observable as uncertain and requires manual verification.
- **Multiple matching markers or more than 1,000 repository issues to inspect:** Reconciliation reports an error and does not choose an issue or retry creation.
- **Concurrent approval/resume:** The ledger claim is the creation guard. A caller that loses the claim cannot call the GitHub service.
- **Checkpoint/ledger disagreement:** Detectable mismatches are handled conservatively as recovery-required/uncertain. The workflow does not reset a progressed request to a retryable state automatically.

The ledger, checkpoint database, and GitHub API cannot be committed as one transaction. The marker is an application-level reconciliation key, not a GitHub-enforced idempotency key. GitHub issue listing can be delayed or fail, and a missing result cannot prove that a timed-out POST will never appear. The workflow prevents blind application-level replay but does not claim an exactly-once guarantee across every external crash boundary. SQLite files are local to the host; multi-host coordination and operational backup/retention are outside the current implementation.

## Observability and evaluation

`app/observability.py` provides stdlib-based instrumentation without changing
the graph topology or adding an external monitoring dependency:

- The `ObservedWorkflow` wrapper measures synchronous graph `invoke` and
  `stream` executions while delegating other compiled-graph APIs.
- Nested spans cover routing, IT/HR/RAG/ticket agent execution, retrieval,
  LLM generation, and GitHub issue creation/reconciliation/status retrieval.
- Workflow events record approval decisions and ticket creation/recovery
  transitions plus status lookup start/completion/failure and selection. Each structured JSON log includes an event name and UTC
  timestamp, with trace/span and thread IDs where available, duration,
  status, and exception type where applicable.
- Log attributes are allowlisted (`intent`, category, request/approval
  status, and retrieval source count). Questions, prompts, answers, source
  text, credentials, and exception messages are not emitted.
- Metrics are process-local counters for workflow totals/success/failure/
  pause/cancellation, agent executions and duration, tool calls/failures,
  LLM calls, and retrieval calls. Workflow and agent duration summaries
  include count, total, average, and maximum milliseconds.

The default `Observability` instance keeps at most 250 traces in memory.
Inspect traces for a thread with
`get_observability().get_traces(thread_id="...")` and aggregate metrics with
`get_observability().get_metrics()`. Metrics are global to this process rather
than partitioned by thread; traces retain their thread IDs. Neither traces nor
metrics persist after process shutdown. This is diagnostic instrumentation,
not distributed tracing, an audit log, or a monitoring/alerting service.

`app/evaluation.py` provides deterministic evaluators for rule-based routing,
retrieved chunk/topic matches, response relevance/context support/abstention/
unsupported policy phrasing, and ticket-tool outcomes. Tool scenario
expectations cover GitHub success/failure, accepted/declined approval,
duplicate approval, and uncertain recovery; accepted and duplicate-approval
cases require exactly one POST, and uncertain recovery must not add another
POST. The tests use fixture chunks and mocked outcomes,
not live LLM or GitHub calls. Response evaluation relies on lexical overlap
and phrase matching, so it is a regression heuristic rather than semantic
verification or proof that an answer is correct.

Run the focused checks from the repository root:

```powershell
python -m pytest -q tests/test_observability.py tests/test_evaluation.py
```

## Configuration and verification

The LLM and embedding clients use the OpenAI-compatible configuration described in the root `README.md`. Ticket creation additionally requires `GITHUB_TOKEN` and `GITHUB_REPOSITORY` (`owner/repository`). Credentials are read from the local environment and are not part of this document.

The default `python -m pytest -q` run excludes tests marked `integration` through `pytest.ini`. The ten marked cases cover real RAG retrieval/routing against configured embedding and chat APIs plus the persistent ChromaDB collection. Ticket workflow tests use mocked GitHub calls. See the root README for setup, exact test commands, and the most recently verified default-suite result.

## Not implemented

- Web or chat UI, HTTP API, and application-server lifecycle.
- Automatic retries of uncertain ticket creation.
- Hybrid retrieval or a separate answer-confidence verification stage.
- Distributed or multi-host ticket/checkpoint storage.
- An employee authentication provider. Status lookup depends on a trusted caller supplying `configurable.authenticated_email`; the workflow itself does not authenticate users.
