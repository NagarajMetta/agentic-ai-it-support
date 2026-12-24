import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock, patch

import requests
import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agents.ticket_creation_agent import TicketCreationAgent
from app.services.github_issues_service import GitHubIssuesService
from app.services.ticket_request_ledger import TicketRequestLedger
from app.workflow.checkpointing import create_sqlite_checkpointer
from app.workflow.smartdesk_workflow import build_smartdesk_workflow

_TICKET_INPUT = {
    "question": "Please create a support ticket.",
    "employee_email": "employee@example.com",
    "issue_summary": "VPN connection failure",
    "issue_description": "The VPN disconnects during sign-in.",
    "category": "Network",
}
_THREAD_ID = "workflow-to-github-integration"


def build_workflow(tmp_path, *, ledger=None, checkpointer=None):
    with patch.dict(
        os.environ,
        {
            "GITHUB_TOKEN": "test-token",
            "GITHUB_REPOSITORY": "example/support",
        },
    ):
        service = GitHubIssuesService(env_file=tmp_path / "test.env")
    ticket_agent = TicketCreationAgent(service)
    workflow = build_smartdesk_workflow(
        it_agent=Mock(),
        hr_agent=Mock(),
        ticket_agent=ticket_agent,
        checkpointer=checkpointer if checkpointer is not None else MemorySaver(),
        ticket_ledger=(
            ledger
            if ledger is not None
            else TicketRequestLedger(tmp_path / "ticket-ledger.sqlite3")
        ),
    )
    return workflow


def make_github_response():
    response = Mock()
    response.status_code = 201
    response.json.return_value = {
        "number": 42,
        "html_url": "https://github.com/example/support/issues/42",
        "title": "VPN connection failure",
    }
    return response


def make_github_reconciliation_response(issues):
    response = Mock()
    response.status_code = 200
    response.headers = {}
    response.json.return_value = issues
    return response


def pause_at_confirmation(workflow):
    return workflow.invoke(
        _TICKET_INPUT,
        config={"configurable": {"thread_id": _THREAD_ID}},
    )


def test_approval_creates_one_github_issue_after_preview(tmp_path):
    workflow = build_workflow(tmp_path)
    response = make_github_response()

    with (
        patch.dict(
            os.environ,
            {
                "GITHUB_TOKEN": "test-token",
                "GITHUB_REPOSITORY": "example/support",
            },
        ),
        patch("app.services.github_issues_service.requests.post", return_value=response)
        as post,
    ):
        paused = pause_at_confirmation(workflow)
        interrupt_value = paused["__interrupt__"][0].value
        request_id = interrupt_value["ticket_request_id"]
        assert interrupt_value["kind"] == "ticket_confirmation"
        assert interrupt_value["preview"]["title"] == "VPN connection failure"
        assert post.call_count == 0

        result = workflow.invoke(
            Command(resume="yes"),
            config={"configurable": {"thread_id": _THREAD_ID}},
        )
        try:
            workflow.invoke(
                Command(resume="yes"),
                config={"configurable": {"thread_id": _THREAD_ID}},
            )
        except (ValueError, KeyError):
            pass
        replay = workflow.invoke(
            {
                "question": _TICKET_INPUT["question"],
                "ticket_request_id": request_id,
            },
            config={"configurable": {"thread_id": _THREAD_ID}},
        )

    assert result["ticket_creation_status"] == "created"
    assert result["ticket_result"]["issue"]["number"] == 42
    assert replay["ticket_creation_status"] == "created"
    assert replay["ticket_result"]["issue"]["number"] == 42
    assert post.call_count == 1
    payload = post.call_args.kwargs["json"]
    assert payload["title"] == "VPN connection failure"
    assert "employee@example.com" in payload["body"]
    assert "The VPN disconnects during sign-in." in payload["body"]
    assert "smartdesk-ticket-request:" in payload["body"]


def test_rejection_never_posts_to_github(tmp_path):
    workflow = build_workflow(tmp_path)

    with (
        patch.dict(
            os.environ,
            {
                "GITHUB_TOKEN": "test-token",
                "GITHUB_REPOSITORY": "example/support",
            },
        ),
        patch("app.services.github_issues_service.requests.post") as post,
    ):
        pause_at_confirmation(workflow)
        result = workflow.invoke(
            Command(resume="no"),
            config={"configurable": {"thread_id": _THREAD_ID}},
        )

    assert result["ticket_creation_status"] == "cancelled"
    post.assert_not_called()


def test_timeout_is_uncertain_and_replay_does_not_post_again(tmp_path):
    workflow = build_workflow(tmp_path)

    with (
        patch.dict(
            os.environ,
            {
                "GITHUB_TOKEN": "test-token",
                "GITHUB_REPOSITORY": "example/support",
            },
        ),
        patch(
            "app.services.github_issues_service.requests.post",
            side_effect=requests.exceptions.Timeout,
        ) as post,
        patch(
            "app.services.github_issues_service.requests.get",
            return_value=make_github_reconciliation_response([]),
        ) as get,
    ):
        paused = pause_at_confirmation(workflow)
        request_id = paused["__interrupt__"][0].value["ticket_request_id"]
        result = workflow.invoke(
            Command(resume="yes"),
            config={"configurable": {"thread_id": _THREAD_ID}},
        )
        replay = workflow.invoke(
            {
                "question": _TICKET_INPUT["question"],
                "ticket_request_id": request_id,
            },
            config={"configurable": {"thread_id": _THREAD_ID}},
        )

    assert result["ticket_creation_status"] == "uncertain"
    assert replay["ticket_creation_status"] == "uncertain"
    post.assert_called_once()
    get.assert_called_once()


def test_timeout_replay_recovers_matching_issue_without_second_post(tmp_path):
    ledger = TicketRequestLedger(tmp_path / "timeout-recovery-ledger.sqlite3")
    workflow = build_workflow(tmp_path, ledger=ledger)

    with (
        patch.dict(
            os.environ,
            {
                "GITHUB_TOKEN": "test-token",
                "GITHUB_REPOSITORY": "example/support",
            },
        ),
        patch(
            "app.services.github_issues_service.requests.post",
            side_effect=requests.exceptions.Timeout,
        ) as post,
    ):
        paused = pause_at_confirmation(workflow)
        request_id = paused["__interrupt__"][0].value["ticket_request_id"]
        result = workflow.invoke(
            Command(resume="yes"),
            config={"configurable": {"thread_id": _THREAD_ID}},
        )

    assert result["ticket_creation_status"] == "uncertain"
    issue = {
        "number": 43,
        "html_url": "https://github.com/example/support/issues/43",
        "title": "VPN connection failure",
        "body": (
            "Issue description\n"
            f"<!-- smartdesk-ticket-request:{request_id} -->"
        ),
    }
    with (
        patch.dict(
            os.environ,
            {
                "GITHUB_TOKEN": "test-token",
                "GITHUB_REPOSITORY": "example/support",
            },
        ),
        patch(
            "app.services.github_issues_service.requests.get",
            return_value=make_github_reconciliation_response([issue]),
        ) as get,
        patch("app.services.github_issues_service.requests.post") as retry_post,
    ):
        replay = workflow.invoke(
            {
                "question": _TICKET_INPUT["question"],
                "ticket_request_id": request_id,
            },
            config={"configurable": {"thread_id": _THREAD_ID}},
        )

    assert replay["ticket_creation_status"] == "created"
    assert replay["ticket_result"]["issue"]["number"] == 43
    assert ledger.get_request(request_id, _THREAD_ID)["status"] == "created"
    post.assert_called_once()
    get.assert_called_once()
    retry_post.assert_not_called()


def test_post_success_with_ledger_failure_is_uncertain_and_never_reposted(
    tmp_path,
):
    ledger = TicketRequestLedger(tmp_path / "ledger-write-failure.sqlite3")
    workflow = build_workflow(tmp_path, ledger=ledger)

    with (
        patch.dict(
            os.environ,
            {
                "GITHUB_TOKEN": "test-token",
                "GITHUB_REPOSITORY": "example/support",
            },
        ),
        patch(
            "app.services.github_issues_service.requests.post",
            return_value=make_github_response(),
        ) as post,
        patch.object(
            ledger,
            "mark_created",
            side_effect=RuntimeError("simulated ledger persistence failure"),
        ),
    ):
        paused = pause_at_confirmation(workflow)
        request_id = paused["__interrupt__"][0].value["ticket_request_id"]
        result = workflow.invoke(
            Command(resume="yes"),
            config={"configurable": {"thread_id": _THREAD_ID}},
        )

        assert result["ticket_creation_status"] == "uncertain"
        assert "reconciliation is required" in result["answer"].casefold()
        assert post.call_count == 1
        assert ledger.get_request(request_id, _THREAD_ID)["status"] == "uncertain"

    issue = {
        "number": 42,
        "html_url": "https://github.com/example/support/issues/42",
        "title": "VPN connection failure",
        "body": (
            "Issue description\n"
            f"<!-- smartdesk-ticket-request:{request_id} -->"
        ),
    }
    with patch(
        "app.services.github_issues_service.requests.get",
        return_value=make_github_reconciliation_response([issue]),
    ) as get:
        replay = workflow.invoke(
            {
                "question": _TICKET_INPUT["question"],
                "ticket_request_id": request_id,
            },
            config={"configurable": {"thread_id": _THREAD_ID}},
        )

    assert replay["ticket_creation_status"] == "created"
    assert replay["ticket_result"]["issue"]["number"] == 42
    assert ledger.get_request(request_id, _THREAD_ID)["status"] == "created"
    get.assert_called_once()
    post.assert_called_once()


def test_restart_with_creating_request_does_not_send_github_post(tmp_path):
    checkpoint_path = tmp_path / "restart-checkpoints.sqlite3"
    ledger = TicketRequestLedger(tmp_path / "restart-ledger.sqlite3")
    first_saver = create_sqlite_checkpointer(checkpoint_path)

    try:
        first_workflow = build_workflow(
            tmp_path,
            ledger=ledger,
            checkpointer=first_saver,
        )
        paused = pause_at_confirmation(first_workflow)
        request_id = paused["__interrupt__"][0].value["ticket_request_id"]
        assert ledger.claim_creation(request_id, _THREAD_ID)["claimed"]
    finally:
        first_saver.close()

    second_saver = create_sqlite_checkpointer(checkpoint_path)
    try:
        restarted_workflow = build_workflow(
            tmp_path,
            ledger=ledger,
            checkpointer=second_saver,
        )
        with (
            patch.dict(
                os.environ,
                {
                    "GITHUB_TOKEN": "test-token",
                    "GITHUB_REPOSITORY": "example/support",
                },
            ),
            patch("app.services.github_issues_service.requests.post") as post,
        ):
            result = restarted_workflow.invoke(
                Command(resume="yes"),
                config={"configurable": {"thread_id": _THREAD_ID}},
            )
    finally:
        second_saver.close()

    assert result["ticket_request_id"] == request_id
    assert result["ticket_creation_status"] == "creating"
    assert "marked as being created" in result["answer"]
    assert "reconcile" in result["answer"]
    post.assert_not_called()


def test_restart_resumes_stale_creation_by_marker_without_post(tmp_path):
    checkpoint_path = tmp_path / "stale-restart-checkpoints.sqlite3"
    ledger_path = tmp_path / "stale-restart-ledger.sqlite3"
    ledger = TicketRequestLedger(ledger_path)
    first_saver = create_sqlite_checkpointer(checkpoint_path)

    try:
        first_workflow = build_workflow(
            tmp_path,
            ledger=ledger,
            checkpointer=first_saver,
        )
        paused = pause_at_confirmation(first_workflow)
        request_id = paused["__interrupt__"][0].value["ticket_request_id"]
        assert ledger.claim_creation(request_id, _THREAD_ID)["claimed"]
        with sqlite3.connect(ledger_path) as connection:
            connection.execute(
                """
                UPDATE ticket_requests
                SET updated_at = datetime('now', '-5 minutes')
                WHERE request_id = ?
                """,
                (request_id,),
            )
    finally:
        first_saver.close()

    issue = {
        "number": 44,
        "html_url": "https://github.com/example/support/issues/44",
        "title": "VPN connection failure",
        "body": (
            "Issue description\n"
            f"<!-- smartdesk-ticket-request:{request_id} -->"
        ),
    }
    second_saver = create_sqlite_checkpointer(checkpoint_path)
    try:
        restarted_workflow = build_workflow(
            tmp_path,
            ledger=ledger,
            checkpointer=second_saver,
        )
        with (
            patch.dict(
                os.environ,
                {
                    "GITHUB_TOKEN": "test-token",
                    "GITHUB_REPOSITORY": "example/support",
                },
            ),
            patch(
                "app.services.github_issues_service.requests.get",
                return_value=make_github_reconciliation_response([issue]),
            ) as get,
            patch("app.services.github_issues_service.requests.post") as post,
        ):
            result = restarted_workflow.invoke(
                Command(resume="yes"),
                config={"configurable": {"thread_id": _THREAD_ID}},
            )
    finally:
        second_saver.close()

    assert result["ticket_creation_status"] == "created"
    assert result["ticket_result"]["issue"]["number"] == 44
    assert ledger.get_request(request_id, _THREAD_ID)["status"] == "created"
    get.assert_called_once()
    post.assert_not_called()


def test_concurrent_approval_resumes_create_only_one_github_post(tmp_path):
    checkpoint_path = tmp_path / "concurrent-checkpoints.sqlite3"
    saver = create_sqlite_checkpointer(checkpoint_path)
    workflow = build_workflow(tmp_path, checkpointer=saver)
    request_started = Event()
    allow_post_to_finish = Event()
    resume_two_started = Event()
    def delayed_post(*args, **kwargs):
        request_started.set()
        if not allow_post_to_finish.wait(timeout=10):
            raise requests.exceptions.Timeout()
        return make_github_response()

    def resume_again():
        resume_two_started.set()
        try:
            return workflow.invoke(
                Command(resume="yes"),
                config={"configurable": {"thread_id": _THREAD_ID}},
            )
        except ValueError as error:
            return error

    try:
        with (
            patch.dict(
                os.environ,
                {
                    "GITHUB_TOKEN": "test-token",
                    "GITHUB_REPOSITORY": "example/support",
                },
            ),
            patch(
                "app.services.github_issues_service.requests.post",
                side_effect=delayed_post,
            ) as post,
        ):
            pause_at_confirmation(workflow)

            with ThreadPoolExecutor(max_workers=2) as executor:
                first_resume = executor.submit(
                    workflow.invoke,
                    Command(resume="yes"),
                    config={"configurable": {"thread_id": _THREAD_ID}},
                )
                assert request_started.wait(timeout=5)

                second_resume = executor.submit(resume_again)
                assert resume_two_started.wait(timeout=5)
                allow_post_to_finish.set()

                first_result = first_resume.result(timeout=10)
                second_result = second_resume.result(timeout=10)
    finally:
        allow_post_to_finish.set()
        saver.close()

    assert first_result["ticket_creation_status"] == "created"
    if isinstance(second_result, Exception):
        assert isinstance(second_result, ValueError)
        assert any(
            detail in str(second_result).casefold()
            for detail in ("resume", "interrupt", "task")
        )
    else:
        assert second_result["ticket_creation_status"] in {
            "creating",
            "created",
        }
    post.assert_called_once()


def test_distinct_ticket_requests_can_post_concurrently(tmp_path):
    checkpoint_path = tmp_path / "parallel-checkpoints.sqlite3"
    saver = create_sqlite_checkpointer(checkpoint_path)
    ledger = TicketRequestLedger(tmp_path / "parallel-ledger.sqlite3")
    workflow = build_workflow(
        tmp_path,
        ledger=ledger,
        checkpointer=saver,
    )
    post_barrier = Barrier(2)
    thread_ids = ("parallel-request-a", "parallel-request-b")
    configs = [
        {"configurable": {"thread_id": thread_id}}
        for thread_id in thread_ids
    ]

    def concurrent_post(*args, **kwargs):
        post_barrier.wait(timeout=10)
        return make_github_response()

    try:
        with (
            patch.dict(
                os.environ,
                {
                    "GITHUB_TOKEN": "test-token",
                    "GITHUB_REPOSITORY": "example/support",
                },
            ),
            patch(
                "app.services.github_issues_service.requests.post",
                side_effect=concurrent_post,
            ) as post,
        ):
            paused = [
                workflow.invoke(_TICKET_INPUT, config=config)
                for config in configs
            ]
            request_ids = {
                item["__interrupt__"][0].value["ticket_request_id"]
                for item in paused
            }
            assert len(request_ids) == 2

            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(
                        workflow.invoke,
                        Command(resume="yes"),
                        config=config,
                    )
                    for config in configs
                ]
                results = [future.result(timeout=15) for future in futures]

    finally:
        saver.close()

    assert all(result["ticket_creation_status"] == "created" for result in results)
    assert post.call_count == 2


@pytest.mark.parametrize(
    ("ledger_state", "expected_status"),
    [
        ("same", "created"),
        ("missing", "uncertain"),
        ("awaiting_confirmation", "uncertain"),
    ],
)
def test_restart_after_approval_handles_checkpoint_ledger_state(
    tmp_path, ledger_state, expected_status
):
    checkpoint_path = tmp_path / f"approval-{ledger_state}-checkpoints.sqlite3"
    original_ledger = TicketRequestLedger(
        tmp_path / f"approval-{ledger_state}-ledger.sqlite3"
    )
    first_saver = create_sqlite_checkpointer(checkpoint_path)
    second_saver = None

    try:
        with (
            patch.dict(
                os.environ,
                {
                    "GITHUB_TOKEN": "test-token",
                    "GITHUB_REPOSITORY": "example/support",
                },
            ),
            patch(
                "app.services.github_issues_service.requests.post",
                return_value=make_github_response(),
            ) as post,
        ):
            first_workflow = build_workflow(
                tmp_path,
                ledger=original_ledger,
                checkpointer=first_saver,
            )
            paused = pause_at_confirmation(first_workflow)
            request_id = paused["__interrupt__"][0].value["ticket_request_id"]
            created = first_workflow.invoke(
                Command(resume="yes"),
                config={"configurable": {"thread_id": _THREAD_ID}},
            )
            assert created["ticket_creation_status"] == "created"
            assert post.call_count == 1
    finally:
        first_saver.close()

    if ledger_state == "same":
        replay_ledger = original_ledger
    else:
        replay_ledger = TicketRequestLedger(
            tmp_path / f"replay-{ledger_state}-ledger.sqlite3"
        )
        if ledger_state == "awaiting_confirmation":
            replay_ledger.ensure_request(request_id, _THREAD_ID)

    second_saver = create_sqlite_checkpointer(checkpoint_path)
    try:
        replay_workflow = build_workflow(
            tmp_path,
            ledger=replay_ledger,
            checkpointer=second_saver,
        )
        with (
            patch.dict(
                os.environ,
                {
                    "GITHUB_TOKEN": "test-token",
                    "GITHUB_REPOSITORY": "example/support",
                },
            ),
            patch("app.services.github_issues_service.requests.post") as post,
        ):
            replay = replay_workflow.invoke(
                {
                    "question": _TICKET_INPUT["question"],
                    "ticket_request_id": request_id,
                },
                config={"configurable": {"thread_id": _THREAD_ID}},
            )
    finally:
        second_saver.close()

    assert replay["ticket_creation_status"] == expected_status
    if expected_status == "created":
        assert replay["ticket_result"]["issue"]["number"] == 42
        assert replay["ticket_result"]["issue"]["url"].endswith("/42")
    else:
        assert "reconciliation is required" in replay["answer"].casefold()
    post.assert_not_called()


def test_resume_with_missing_ledger_entry_fails_closed(tmp_path):
    checkpoint_path = tmp_path / "missing-resume-checkpoints.sqlite3"
    first_ledger = TicketRequestLedger(tmp_path / "present-ledger.sqlite3")
    first_saver = create_sqlite_checkpointer(checkpoint_path)

    try:
        first_workflow = build_workflow(
            tmp_path,
            ledger=first_ledger,
            checkpointer=first_saver,
        )
        paused = pause_at_confirmation(first_workflow)
        request_id = paused["__interrupt__"][0].value["ticket_request_id"]
    finally:
        first_saver.close()

    second_saver = create_sqlite_checkpointer(checkpoint_path)
    try:
        resumed_workflow = build_workflow(
            tmp_path,
            ledger=TicketRequestLedger(tmp_path / "missing-ledger.sqlite3"),
            checkpointer=second_saver,
        )
        with (
            patch.dict(
                os.environ,
                {
                    "GITHUB_TOKEN": "test-token",
                    "GITHUB_REPOSITORY": "example/support",
                },
            ),
            patch("app.services.github_issues_service.requests.post") as post,
        ):
            result = resumed_workflow.invoke(
                Command(resume="yes"),
                config={"configurable": {"thread_id": _THREAD_ID}},
            )
    finally:
        second_saver.close()

    assert result["ticket_request_id"] == request_id
    assert result["ticket_creation_status"] == "uncertain"
    assert "reconciliation is required" in result["answer"].casefold()
    post.assert_not_called()
