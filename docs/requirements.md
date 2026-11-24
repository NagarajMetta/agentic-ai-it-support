# Requirements

## Project problem statement

IT support users need a simple way to ask common support questions, find reliable guidance from IT knowledge documents, and get help when the available information is not enough. They also need to create and check the status of GitHub issues. The capstone project will bring these capabilities together in a conversational application.

## Functional requirements

The application must:

1. Answer IT knowledge questions using retrieval-augmented generation (RAG): retrieve relevant knowledge content and use it to help form an answer.
2. Assess whether it has enough confidence to answer; when confidence is insufficient, offer escalation to human support rather than presenting an unsupported answer as reliable.
3. Create a GitHub issue for a support request.
4. Retrieve and report the status of a GitHub issue.
5. Route requests according to their intent, including knowledge assistance, issue creation, and issue status retrieval.
6. Preserve conversation context across multiple turns.
7. Handle errors and log useful operational information.

## Definition of Done

A requirement is done when its observable behavior is implemented, its acceptance criteria are covered by automated tests, and its relevant failure path is tested. For external APIs, success and representative failure responses must be tested using mocks or controlled integration tests. Documentation must reflect behavior that actually exists. “Integration test passed” does not require live credentials in routine test runs.

| Requirement | Definition of Done |
|---|---|
| RAG knowledge assistance | A question retrieves relevant indexed content and the response is grounded in that content; tests cover a supported question and retrieval failure or no useful results. |
| Confidence-based escalation | The configured policy distinguishes supported answers from insufficient evidence; tests cover both answer and escalation outcomes. The selected signals and thresholds are documented and validated a
gainst representative questions. |
| GitHub issue creation | Required fields are validated before an API request; a successful response returns the created issue's identifier/link; validation failures and API failures do not report success. |
| GitHub issue status retrieval | A valid issue identifier is used to retrieve and report status; tests cover success, not found/inaccessible, and API failure. |
| Intent-based routing | Supported intents reach the correct workflow path, while ambiguous requests ask for clarification; each path is covered by routing tests. |
| Multi-turn conversation context | A follow-up can use relevant information from earlier turns in the active conversation; tests cover context use and missing/ambiguous context. The persistence boundary is documented. |
| Error handling and logging | Representative model, retrieval, and GitHub failures produce clear user-facing outcomes and useful diagnostic logs; tests verify secrets are not included in logs. |

## Non-functional requirements

The application should:

- Be modular so the user interface, workflow, retrieval, and GitHub integration can be tested independently.
- Make failures understandable to the user and diagnosable from logs.
- Avoid exposing credentials in source code or logs.
- Be testable with Pytest.
- Keep the initial implementation simple enough for a capstone MVP.

These are quality expectations derived from the requested capabilities, not additional user-facing features.

## MVP scope

The initial version covers the seven functional requirements above using Python, LangGraph, ChromaDB, the supplied LLM API, the GitHub Issues API, Streamlit, and Pytest.

The MVP does not presume a live support queue, persistent conversations across application restarts, multiple repositories, or production-scale deployment. Those are not specified in the capstone brief.

## Assumptions to confirm

- **Knowledge content:** A set of IT support documents will be available for indexing; its format, owner, and update process are not yet specified.
- **Embedding model:** ChromaDB needs vector embeddings. The supplied LLM API may provide an embedding endpoint, but this has not been confirmed.
- **GitHub destination and access:** The target repository and the required GitHub authentication method/permissions have not been specified.
- **Escalation meaning:** The brief requires escalation to human support but does not define a live handoff channel. Creating a GitHub issue is a possible handoff, not a confirmed equivalence.
- **Confidence policy:** The initial policy proposed below is a design assumption. Its relevance/grounding thresholds must be configurable and calibrated with representative examples before being treated as acceptable.
- **Conversation storage:** The brief requires multi-turn context but does not specify whether it must persist after a session or application restart.
- **Issue confirmation:** A confirmation step before submitting an otherwise valid issue is a proposed safety measure, not an explicit requirement; confirm whether it is desired.

## Proposed confidence and escalation policy

Use a conservative, evidence-based gate rather than trusting an LLM's self-reported confidence alone:

1. Retrieve candidate knowledge passages for the current question and relevant conversation context.
2. Compare the retrieval relevance with a configurable minimum relevance threshold.
3. Check that the drafted answer is supported by the retrieved passages. Any answer-grounding threshold or check must also be configurable.
4. Answer only when retrieval and grounding meet the configured policy. If no useful passage is found, a required check fails, or the result is borderline, state that the answer cannot be confirmed and offer the agreed human escalation path.
5. If the user asks for escalation directly, follow the escalation path without trying to override that request with a confident answer.

**Thresholds are not fixed by the capstone brief.** Their values, scoring method, and any borderline band are configurable implementation choices and must be calibrated and validated against representative supported, unsupported, and ambiguous questions. ChromaDB distance values depend on the embedding and distance configuration, so a raw similarity cutoff must not be copied between configurations without validation.

## Conversation state and multi-turn context

For the MVP, retain the active conversation's recent user/assistant turns in the Streamlit session and pass the relevant history into the LangGraph workflow. Keep structured details needed for an ongoing action (for example, the selected intent or an issue identifier) in workflow state rather than relying only on free-form chat history. Use the recent, relevant context to interpret follow-ups; ask for clarification if required details are missing or conflicting.

This is temporary, session-scoped context. The brief does not require history to survive a browser session ending, session-state clearing, or application restart. Long-term conversation storage is out of MVP scope unless later confirmed.

## Acceptance criteria

The following criteria describe observable MVP behavior. Exact confidence thresholds and response-time targets remain open until agreed.

1. **Knowledge assistance:** Given a knowledge question and relevant indexed content, the application retrieves relevant content and returns an answer based on it.
2. **Insufficient evidence:** When the configured confidence policy finds evidence insufficient, the application offers the configured human escalation path instead of presenting an unsupported answer as certain.
3. **Intent routing:** Knowledge questions, issue-creation requests, and issue-status requests reach their respective workflow paths. An unclear request is clarified rather than silently routed to an unrelated action.
4. **Issue creation:** Required issue fields and repository configuration are validated before the GitHub API is called. A valid support request can create an issue in the configured repository, and the user receives the created issue’s identifying information. Validation or API failure is reported as failure, not success.
5. **Issue status:** Given an issue identifier, the application retrieves and reports the status from GitHub. Missing issues and API failures are reported clearly.
6. **Conversation context:** A follow-up message can use relevant information from earlier turns in the active conversation.
7. **Errors and logs:** Failures in the model, retrieval, or GitHub integration are handled without an unhandled user-facing crash, and diagnostic logs do not disclose credentials. Retriable transient failures use a bounded retry policy; non-retriable errors are surfaced without repeated calls.
8. **Tests:** Pytest tests cover routing, confidence/escalation behavior, conversation context, and GitHub success and error paths.

## Test scenarios

| Scenario | Input / condition | Expected result |
|---|---|---|
| Supported knowledge question | Ask about a topic covered by indexed IT content. | Relevant content is retrieved and used in the response. |
| No useful knowledge found | Ask about a topic not covered by indexed content. | The confidence policy triggers an escalation offer or an explicit indication that a reliable answer is unavailable. |
| Knowledge follow-up | Ask a follow-up that depends on the previous turn. | The application uses the active conversation context to interpret it. |
| Create a support issue | Request issue creation with the information required by the configured workflow. | An issue is created in the configured repository and its identifying information is returned. |
| Invalid issue details | Omit a required field or use invalid repository configuration. | Validation explains what must be corrected and no creation request is sent. |
| GitHub rejects or cannot process creation | Simulate an API error or unavailable service. | The app reports that creation failed and does not claim an issue exists. |
| Ambiguous issue-creation timeout | Simulate a timeout where GitHub may have created the issue but the response was not received. | The app does not blindly repeat the non-idempotent create request; it reports the uncertain result and advises checking GitHub before retrying. |
| Retrieve issue status | Ask for the status of an existing issue. | The returned status reflects the GitHub issue data. |
| Issue not found | Request the status of a nonexistent or inaccessible issue. | The app reports that the issue could not be found or accessed. |
| Ambiguous intent | Send a message that cannot be confidently assigned to a supported path. | The app asks a clarifying question instead of taking an unintended action. |
| Integration failure | Simulate an LLM, retrieval, or GitHub dependency failure. | The failure is handled, useful diagnostics are logged, and secrets are not logged. |
| Transient API failure | Simulate a retryable timeout or rate-limit/server response. | A bounded retry policy is applied where safe; the final failure is reported if retries are exhausted. |
