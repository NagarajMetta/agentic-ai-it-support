# SmartDesk AI IT Support

SmartDesk is an Agentic AI capstone project for helping employees get answers to common IT and HR questions from an internal knowledge base, and for preparing support tickets when a question needs follow-up. It combines deterministic intent routing, retrieval-augmented generation (RAG), specialist agents, and a human-approved GitHub Issues workflow.

The repository currently provides Python agents, services, and a callable LangGraph workflow. It does **not** include a web UI, HTTP server, or command-line chat application.

## Current capabilities

- Route recognizable IT questions to an IT specialist and HR questions to an HR specialist. Ambiguous, mixed, and out-of-scope questions are sent to clarification.
- Retrieve relevant IT or HR passages from a persistent ChromaDB collection and use an OpenAI-compatible chat-completion API to draft an answer grounded in those passages.
- Collect support-ticket details, show a preview, and pause for explicit human approval before creating a GitHub issue.
- Persist ticket request state in SQLite, checkpoint paused workflows in a separate SQLite database, and require a stable `thread_id` for ticket operations.
- Protect ticket creation from duplicate approval/replay with atomic request claims. A created issue's number and URL are stored for replay.
- Reconcile stale or uncertain ticket requests by looking for the exact request marker on GitHub Issues. A matching issue is saved into the ledger; no match or lookup failure stays uncertain and never triggers another POST.
- Retrieve ticket status for the verified employee, using the local ticket ledger to map email addresses to known GitHub issue numbers. Show one result directly or let the employee select from multiple results.

Automatic retry after an uncertain creation, hybrid search, and a user-facing UI are not implemented. Ticket status lookup requires an authorized caller to pass a verified `authenticated_email` in LangGraph's `configurable` context; an email entered by the user is not treated as authentication.

## Architecture

The LangGraph workflow in [`app/workflow/smartdesk_workflow.py`](app/workflow/smartdesk_workflow.py) routes requests using the deterministic rules in [`app/workflow/router.py`](app/workflow/router.py). By default, the workflow creates one `RAGKnowledgeAgent` and injects it into both `ITSupportAgent` and `HRSupportAgent`.

For knowledge questions, the specialist selects the `it` or `hr` category. [`RetrievalService`](app/services/retrieval_service.py) generates a query embedding and searches the persistent ChromaDB collection; it returns up to three chunks by default and filters out results below its configured similarity threshold (default `0.40`). This score is a retrieval signal, not a probability that an answer is correct. If no chunks meet the threshold, the RAG agent says it could not find sufficiently relevant information. Otherwise, it asks the configured LLM to answer using the retrieved evidence.

The ticket path uses [`TicketCreationAgent`](app/agents/ticket_creation_agent.py) to validate and prepare a title and body without contacting GitHub. The workflow previews the ticket and waits for an explicit yes/no confirmation. After approval, it atomically claims the request in [`TicketRequestLedger`](app/services/ticket_request_ledger.py), then calls [`GitHubIssuesService`](app/services/github_issues_service.py). The GitHub request is not made while the ledger transaction is open.

For ticket-status requests, the workflow verifies the requested email against the trusted `authenticated_email` supplied in `RunnableConfig.configurable`. The ledger associates completed ticket requests with normalized employee email addresses. The service then fetches each known issue by its stored issue number; it does not search GitHub issue descriptions by email. Multiple results pause for a numbered selection and can be resumed with the original `thread_id`.

For additional detail, see [`docs/architecture.md`](docs/architecture.md).

## Technology

- Python
- LangGraph and `langgraph-checkpoint-sqlite`
- ChromaDB persistent storage
- OpenAI Python SDK with an OpenAI-compatible chat and embedding API
- SQLite for the ticket request ledger and LangGraph checkpoints
- GitHub Issues REST API for ticket creation and status retrieval
- Pytest

## Project layout

```text
app/
  agents/       RAG, IT, HR, and ticket preparation/creation agents
  evaluation.py Deterministic routing, retrieval, response, and tool evaluators
  ingestion/    Markdown loading, cleaning, chunking, ChromaDB storage, ingestion
  observability.py Structured logs, in-process traces, and aggregate metrics
  services/     Embeddings, LLM, retrieval, GitHub Issues, ticket ledger
  workflow/     Typed workflow state, intent router, graph, SQLite checkpointing
data/
  knowledge_base/
    hr/         HR policy and employee information
    it/         IT support documents
    qa/         Knowledge-base evaluation data
    metadata.json
docs/           Requirements, decisions, and architecture
scripts/        Knowledge-base checks and diagnostic helpers
tests/          Unit tests and separately marked live RAG integration tests
vector_store/   Local persistent ChromaDB data (ignored by Git)
```

The default runtime databases are `data/runtime/workflow_checkpoints.sqlite3` and `data/runtime/ticket_requests.sqlite3`. They are local state and are ignored by Git. The ticket ledger stores employee email associations for created tickets.

## Setup (Windows PowerShell)

Use a Python version compatible with the installed package versions. The repository does not currently declare a Python version range.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` locally:

- Set `OPENAI_API_KEY` for chat and embedding requests.
- `OPENAI_MODEL` defaults to `gpt-4o-mini`; `OPENAI_BASE_URL` is optional and defaults to the OpenAI API endpoint.
- `OPENAI_EMBEDDING_MODEL` is optional and defaults to `text-embedding-3-small`.
- Add `GITHUB_TOKEN` and `GITHUB_REPOSITORY` (`owner/repository`) to enable ticket creation. The current `.env.example` does not list these GitHub settings.

Do not commit `.env` or paste credentials into logs or documentation. The `.env` file and local vector/checkpoint/ledger data are ignored by Git.

**Dependency note:** `requirements.txt` does not currently declare `chromadb`, although the application imports it. As a result, installing only from that file may not prepare a clean environment for all features. The test results below are from the project's existing virtual environment; this documentation-only change does not alter dependencies.

## Knowledge-base ingestion

Ingestion reads Markdown files recursively from `data/knowledge_base/`, uses the first directory below that path as the document category, creates chunks and embeddings, and upserts them into the persistent ChromaDB collection. It also removes stale chunks and records for documents that were removed from the knowledge base.

From the project root, with the environment configured:

```powershell
python -m app.ingestion.ingest_knowledge_base
```

The default collection is `it_support_knowledge` in `vector_store/`. Ingestion makes embedding API requests and modifies that local collection.

## Tests

Run the default suite from the project root:

```powershell
python -m pytest -q
```

`pytest.ini` applies `-m "not integration"` by default. The latest full
verification after ticket-status retrieval was **218 passed, 10 deselected,
18 warnings in 20.40s**.
The ten deselected cases are marked `integration`, not failures:

- Five cases in `tests/test_agents_integration.py`: password reset, VPN, sick leave, work-from-home, and unsupported free-parking retrieval.
- Five cases in `tests/test_workflow_integration.py`: four parameterized IT/HR routing-and-evidence cases and one unsupported free-parking clarification case.

These marked tests exercise the live embedding/LLM-backed RAG path and persistent ChromaDB; they require configured API access and an ingested knowledge base. To explicitly select them (and override the default pytest selection):

```powershell
python -m pytest -o addopts= -m integration -q
```

Ticket workflow tests use mocked GitHub services and do not require a real GitHub API call.

Run the focused status lookup and related regression tests:

```powershell
python -m pytest -q tests/test_ticket_status_workflow.py tests/test_ticket_request_ledger.py tests/test_github_issues_service.py tests/test_workflow.py tests/test_ticket_workflow.py
```

## Observability and evaluation

`app/observability.py` adds structured JSON events to Python's
`smartdesk.observability` logger and instruments the synchronous workflow
`invoke`/`stream` entry points, router, specialist agents, RAG retrieval,
LLM generation, and GitHub create/reconciliation/status calls. Events contain
timestamps, trace/span IDs, thread IDs when available, durations, statuses,
and exception types. User questions, prompts, answers, document text,
credentials, and exception messages are not logged; structured attributes
are allowlisted.

Traces are held in process memory with a 250-trace bound. Aggregate counters
and duration summaries are available through
`get_observability().get_metrics()`; traces can be read with
`get_observability().get_traces(thread_id=...)`. This is lightweight local
diagnostic instrumentation, not persistent distributed tracing or a
monitoring backend. Workflow metrics include total, successful, failed,
paused, and cancelled executions; agent duration, tool call/failure counts,
LLM calls, and retrieval calls are also counted.

`app/evaluation.py` supplies deterministic routing, retrieved-topic,
response, and ticket-tool evaluators. The checks are deliberately
lexical/invariant-based rather than model-graded; ordinary unit tests use
fixture chunks and mocked tool outcomes, so they do not call live LLM or
GitHub APIs. Run the focused suite with:

```powershell
python -m pytest -q tests/test_observability.py tests/test_evaluation.py
```

These metrics and evaluations do not establish answer correctness or
guarantee that a retrieved chunk is sufficient; they are basic regression
signals for this capstone.

## Limitations and future work

- There is no web UI, HTTP API, or interactive chat entry point yet; callers must invoke the workflow from Python and manage interrupt/resume.
- Ticket status lookup depends on the caller supplying a trusted, verified `authenticated_email` in `configurable`. The repository does not implement employee authentication; applications must not populate this field from user-controlled input.
- Email associations are recorded for tickets created or reconciled after this feature is deployed. Existing ledger rows with no email association cannot be discovered by email automatically; they need a controlled manual backfill. The system does not search issue bodies by email.
- Employee email addresses are stored in the local SQLite ticket ledger for created tickets. Encryption, retention, access control, and multi-host storage policies are not configured.
- A unique request marker is included in the issue body. Stale `creating` requests (after a 60-second grace period) and `uncertain` requests are reconciled against up to 1,000 GitHub repository issues. If the marker is found, the issue result is persisted. If no marker is found, or the lookup is unavailable/ambiguous, the request remains uncertain and no POST retry is attempted; a person must verify the repository before deciding what to do next.
- The SQLite ledger and LangGraph checkpoint database are separate from each other and from GitHub. They cannot participate in one atomic transaction with the external API. A crash around issue creation can require manual reconciliation; exactly-once creation across that boundary is not guaranteed.
- Requests in `creating` or `uncertain` are not automatically retried. If reconciliation finds no marker or cannot complete, a request remains blocked for manual verification, including when the process stopped after claiming it but before sending the HTTP request.
- The default SQLite files are local to the application host; multi-host deployment, operational backup, retention, and database lifecycle policies are not configured here.
- Retrieval uses vector similarity with category filtering; no hybrid keyword/vector search or separate answer-confidence verification is implemented.
- Traces and metrics are process-local and are lost at shutdown. The deterministic response evaluator uses lexical overlap and conservative phrase checks, not semantic entailment or a live LLM judge.
