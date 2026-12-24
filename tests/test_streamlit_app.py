import importlib.util
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType


class SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


class FakeStreamlit(ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.session_state = SessionState()
        self.sidebar = nullcontext()
        self.expanders = []
        self.markdowns = []

    @staticmethod
    def cache_resource(func):
        return func

    @staticmethod
    def set_page_config(**kwargs):
        return None

    @staticmethod
    @contextmanager
    def chat_message(role):
        yield

    @staticmethod
    def header(*args, **kwargs):
        return None

    @staticmethod
    def caption(*args, **kwargs):
        return None

    @staticmethod
    def text_input(*args, **kwargs):
        return ""

    @staticmethod
    def button(*args, **kwargs):
        return False

    @staticmethod
    def title(*args, **kwargs):
        return None

    @staticmethod
    def chat_input(*args, **kwargs):
        return None

    def expander(self, label):
        self.expanders.append(label)
        return nullcontext()

    def markdown(self, value):
        self.markdowns.append(value)

    @staticmethod
    def rerun():
        return None


def load_streamlit_app(monkeypatch):
    fake_streamlit = FakeStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", fake_streamlit)
    app_path = Path(__file__).parents[1] / "streamlit_app.py"
    spec = importlib.util.spec_from_file_location("streamlit_app_test", app_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ticket_creation_does_not_display_stale_escalation_answer(monkeypatch):
    app = load_streamlit_app(monkeypatch)
    app.st.session_state.messages = []
    app.st.session_state.pending_interrupt = None
    app.st.session_state.escalation_status = "hand_off_ready"

    app.show_result({
        "ticket_creation_status": "collecting",
        "answer": "Escalation accepted.",
    })

    assert app.st.session_state.messages == []


def test_failed_ticket_displays_generic_error_and_existing_diagnostics(monkeypatch):
    app = load_streamlit_app(monkeypatch)
    app.st.session_state.messages = []
    app.st.session_state.pending_interrupt = None

    app.show_result({
        "ticket_creation_status": "failed",
        "answer": (
            "The support ticket could not be created. "
            "Please check the details and try again later."
        ),
        "ticket_result": {
            "error_message": "The configured repository was not found.",
            "exception_class": "GitHubRepositoryNotFoundError",
            "failure_category": "repository",
            "http_status": 404,
        },
    })

    assert app.st.session_state.messages == [{
        "role": "assistant",
        "content": (
            "The support ticket could not be created. "
            "Please check the details and try again later."
        ),
    }]
    assert app.st.expanders == ["Ticket creation diagnostics"]
    assert "**Error message:** `The configured repository was not found.`" in (
        app.st.markdowns
    )
    assert "**Exception class:** `GitHubRepositoryNotFoundError`" in (
        app.st.markdowns
    )
    assert "**Failure category:** `repository`" in app.st.markdowns
    assert "**HTTP status:** `404`" in app.st.markdowns


def test_failed_ticket_missing_optional_diagnostics_does_not_crash(monkeypatch):
    app = load_streamlit_app(monkeypatch)
    app.st.session_state.messages = []
    app.st.session_state.pending_interrupt = None

    app.show_result({
        "ticket_creation_status": "failed",
        "answer": "The support ticket could not be created.",
        "ticket_result": {
            "error_message": "Sanitized GitHub failure.",
        },
    })

    assert app.st.expanders == ["Ticket creation diagnostics"]
    assert app.st.markdowns == [
        "**Error message:** `Sanitized GitHub failure.`"
    ]


def test_successful_ticket_creation_behavior_is_unchanged(monkeypatch):
    app = load_streamlit_app(monkeypatch)
    app.st.session_state.messages = []
    app.st.session_state.pending_interrupt = None

    app.show_result({
        "ticket_creation_status": "created",
        "answer": "GitHub issue #42 was created: https://example.test/issues/42",
        "ticket_result": {
            "status": "created",
            "success": True,
        },
    })

    assert app.st.session_state.messages == [{
        "role": "assistant",
        "content": (
            "GitHub issue #42 was created: https://example.test/issues/42"
        ),
    }]
    assert app.st.expanders == []
