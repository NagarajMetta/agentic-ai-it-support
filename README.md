# IT Support Agentic AI

## Project overview

This capstone project is a planned conversational IT support application. It will use retrieval-augmented generation (RAG) to answer questions from IT knowledge content, route requests by intent, offer human escalation when confidence is insufficient, and integrate with GitHub Issues for ticket creation and status retrieval.

The application is under development. The reusable LLM service is implemented; RAG and agent workflows are not implemented yet.

## Objectives

- Help users find answers in IT knowledge material.
- Avoid presenting unsupported answers as certain and provide a path to human support when needed.
- Create GitHub issues for support requests and retrieve their status.
- Preserve context across multiple turns of a conversation.
- Handle errors and provide useful, safe operational logs.

## Key features

- RAG-based IT knowledge assistance using ChromaDB.
- Confidence-based escalation behavior.
- Intent-based routing with LangGraph.
- GitHub issue creation and status lookup.
- Multi-turn conversation context.
- Streamlit user interface.
- Pytest-based automated testing.

## Planned technology stack

| Technology | Planned role |
|---|---|
| Python | Application and integration code |
| LangGraph | Stateful workflow and request routing |
| ChromaDB | Vector storage and knowledge retrieval |
| Supplied LLM API | Request understanding and grounded response generation |
| GitHub Issues API | Ticket creation and status retrieval |
| Streamlit | User interface |
| Pytest | Automated tests |

An embedding model/service is also needed for vector indexing and retrieval. Whether the supplied LLM API provides embeddings is not yet confirmed.

## Development roadmap

1. **Confirm open assumptions:** Select knowledge sources, embedding approach, GitHub repository/access, escalation destination, confidence policy, and conversation-state expectations.
2. **Prepare knowledge retrieval:** Ingest a small set of approved support documents into ChromaDB.
3. **Build the request workflow:** Add intent routing and the knowledge-answer path with an explicit confidence/escalation decision.
4. **Add GitHub integration:** Implement issue creation and status retrieval with clear error handling.
5. **Connect the user interface and context:** Use Streamlit for the conversation and maintain the required multi-turn context.
6. **Test and refine:** Add Pytest coverage for normal paths, ambiguous requests, insufficient evidence, and dependency failures.

The roadmap describes planned work; it does not imply these features are already implemented.

## Documentation

- [Requirements](docs/requirements.md)
- [Architecture](docs/architecture.md)
- [Technology decisions](docs/technology-decisions.md)
