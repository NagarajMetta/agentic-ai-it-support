"""Small, in-process tracing, metrics, and structured logging helpers."""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import wraps
from threading import RLock
from time import perf_counter
from typing import Any, ParamSpec, TypeVar
from uuid import uuid4

logger = logging.getLogger("smartdesk.observability")
_MAX_TRACES = 250
_SAFE_ATTRIBUTE_KEYS = {
    "approval_status",
    "category",
    "intent",
    "model",
    "request_status",
    "source_count",
}


@dataclass
class TraceSpan:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    kind: str
    thread_id: str | None
    started_at: str
    duration_ms: float | None = None
    status: str = "running"
    error_type: str | None = None
    attributes: dict[str, str | int | float | bool] = field(default_factory=dict)


@dataclass
class TraceRecord:
    trace_id: str
    thread_id: str | None
    started_at: str
    status: str = "running"
    duration_ms: float | None = None
    spans: list[TraceSpan] = field(default_factory=list)


@dataclass
class SpanHandle:
    trace_id: str
    span_id: str
    status: str = "running"
    error_type: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _TraceContext:
    observability: Observability
    trace_id: str
    thread_id: str | None
    span_id: str


_ACTIVE_TRACE: ContextVar[_TraceContext | None] = ContextVar(
    "smartdesk_active_trace",
    default=None,
)


class Observability:
    """Thread-safe, bounded in-memory traces and aggregate process metrics."""

    def __init__(self, max_traces: int = _MAX_TRACES) -> None:
        if max_traces <= 0:
            raise ValueError("max_traces must be greater than zero.")
        self._max_traces = max_traces
        self._traces: OrderedDict[str, TraceRecord] = OrderedDict()
        self._counters: dict[str, int] = {}
        self._durations: dict[str, dict[str, float | int]] = {}
        self._lock = RLock()

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

    @staticmethod
    def _safe_attributes(
        attributes: dict[str, Any] | None,
    ) -> dict[str, str | int | float | bool]:
        if not attributes:
            return {}
        return {
            key: value
            for key, value in attributes.items()
            if key in _SAFE_ATTRIBUTE_KEYS
            and isinstance(value, (str, int, float, bool))
        }

    def _log(
        self,
        event_name: str,
        *,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        thread_id: str | None = None,
        agent_name: str | None = None,
        duration_ms: float | None = None,
        status: str | None = None,
        error_type: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        event = {
            "event": event_name,
            "timestamp": self._timestamp(),
            "trace_id": trace_id,
            "span_id": span_id,
            "parent_span_id": parent_span_id,
            "thread_id": thread_id,
            "agent_name": agent_name,
            "duration_ms": (
                round(duration_ms, 3) if duration_ms is not None else None
            ),
            "status": status,
            "error_type": error_type,
            "attributes": self._safe_attributes(attributes),
        }
        level = logging.ERROR if status == "failed" else logging.INFO
        logger.log(
            level,
            json.dumps(event, sort_keys=True),
            extra={"event_name": event_name, "trace_id": trace_id},
        )

    def _create_trace(self, trace_id: str, thread_id: str | None) -> TraceRecord:
        trace = TraceRecord(
            trace_id=trace_id,
            thread_id=thread_id,
            started_at=self._timestamp(),
        )
        with self._lock:
            self._traces[trace_id] = trace
            while len(self._traces) > self._max_traces:
                self._traces.popitem(last=False)
        return trace

    @staticmethod
    def _duration_bucket() -> dict[str, float | int]:
        return {"count": 0, "total_ms": 0.0, "max_ms": 0.0}

    def _record_duration(self, name: str, duration_ms: float) -> None:
        values = self._durations.setdefault(name, self._duration_bucket())
        values["count"] = int(values["count"]) + 1
        values["total_ms"] = float(values["total_ms"]) + duration_ms
        values["max_ms"] = max(float(values["max_ms"]), duration_ms)

    def _record_metrics(self, kind: str, status: str, duration_ms: float) -> None:
        with self._lock:
            if kind == "workflow":
                self._counters["workflow_executions_total"] = (
                    self._counters.get("workflow_executions_total", 0) + 1
                )
                if status == "success":
                    key = "workflow_successful_total"
                elif status == "failed":
                    key = "workflow_failed_total"
                elif status == "cancelled":
                    key = "workflow_cancelled_total"
                else:
                    key = "workflow_paused_total"
                self._counters[key] = self._counters.get(key, 0) + 1
                self._record_duration("workflow_duration_ms", duration_ms)
            elif kind == "agent":
                self._counters["agent_executions_total"] = (
                    self._counters.get("agent_executions_total", 0) + 1
                )
                self._record_duration("agent_execution_duration_ms", duration_ms)
            elif kind == "tool":
                self._counters["tool_calls_total"] = (
                    self._counters.get("tool_calls_total", 0) + 1
                )
                if status == "failed":
                    self._counters["tool_call_failures_total"] = (
                        self._counters.get("tool_call_failures_total", 0) + 1
                    )
            elif kind == "llm":
                self._counters["llm_calls_total"] = (
                    self._counters.get("llm_calls_total", 0) + 1
                )
            elif kind == "retrieval":
                self._counters["rag_retrievals_total"] = (
                    self._counters.get("rag_retrievals_total", 0) + 1
                )

    @contextmanager
    def span(
        self,
        name: str,
        *,
        kind: str = "internal",
        thread_id: str | None = None,
        agent_name: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        parent_context = _ACTIVE_TRACE.get()
        if parent_context is not None and parent_context.observability is self:
            trace_id = parent_context.trace_id
            thread_id = thread_id or parent_context.thread_id
            parent_span_id = parent_context.span_id
            is_root = False
        else:
            trace_id = str(uuid4())
            parent_span_id = None
            is_root = True
            self._create_trace(trace_id, thread_id)

        span_id = str(uuid4())
        handle = SpanHandle(trace_id=trace_id, span_id=span_id)
        safe_attributes = self._safe_attributes(attributes)
        start_time = perf_counter()
        span_record = TraceSpan(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            name=name,
            kind=kind,
            thread_id=thread_id,
            started_at=self._timestamp(),
            attributes=safe_attributes,
        )
        event_prefix = {
            "workflow": "workflow",
            "agent": "agent",
            "router": "router",
            "retrieval": "rag.retrieval",
            "llm": "llm",
            "tool": "tool",
        }.get(kind, "span")
        self._log(
            f"{event_prefix}.started",
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            thread_id=thread_id,
            agent_name=agent_name,
            status="running",
            attributes=safe_attributes,
        )
        token = _ACTIVE_TRACE.set(
            _TraceContext(self, trace_id, thread_id, span_id)
        )
        try:
            yield handle
        except GeneratorExit:
            handle.status = "cancelled"
            raise
        except Exception as error:
            handle.status = "failed"
            handle.error_type = type(error).__name__
            raise
        finally:
            if handle.status == "running":
                handle.status = "success"
            duration_ms = (perf_counter() - start_time) * 1000
            span_record.duration_ms = round(duration_ms, 3)
            span_record.status = handle.status
            span_record.error_type = handle.error_type
            span_record.attributes = self._safe_attributes(handle.attributes)
            _ACTIVE_TRACE.reset(token)
            with self._lock:
                trace = self._traces.get(trace_id)
                if trace is not None:
                    trace.spans.append(span_record)
                    if is_root:
                        trace.status = handle.status
                        trace.duration_ms = round(duration_ms, 3)
            self._record_metrics(kind, handle.status, duration_ms)
            event_name = (
                f"{event_prefix}.failed"
                if handle.status == "failed"
                else (
                    "workflow.paused"
                    if kind == "workflow" and handle.status == "paused"
                    else f"{event_prefix}.completed"
                )
            )
            self._log(
                event_name,
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                thread_id=thread_id,
                agent_name=agent_name,
                duration_ms=duration_ms,
                status=handle.status,
                error_type=handle.error_type,
                attributes=span_record.attributes,
            )

    @contextmanager
    def bind(
        self,
        trace_id: str,
        thread_id: str | None,
        parent_span_id: str | None,
    ) -> Iterator[None]:
        """Bind a LangGraph worker node to its invocation trace."""
        token: Token[_TraceContext | None] = _ACTIVE_TRACE.set(
            _TraceContext(self, trace_id, thread_id, parent_span_id or trace_id)
        )
        try:
            yield
        finally:
            _ACTIVE_TRACE.reset(token)

    @staticmethod
    def thread_id_from_config(config: dict[str, Any] | None) -> str | None:
        configurable = config.get("configurable", {}) if config else {}
        thread_id = configurable.get("thread_id") if configurable else None
        return thread_id if isinstance(thread_id, str) else None

    @staticmethod
    def add_trace_metadata(
        config: dict[str, Any] | None,
        trace_id: str,
        root_span_id: str,
    ) -> dict[str, Any]:
        result = dict(config or {})
        metadata = dict(result.get("metadata") or {})
        metadata["smartdesk_trace_id"] = trace_id
        metadata["smartdesk_root_span_id"] = root_span_id
        result["metadata"] = metadata
        return result

    @contextmanager
    def bind_from_config(self, config: dict[str, Any] | None) -> Iterator[None]:
        metadata = config.get("metadata", {}) if config else {}
        trace_id = metadata.get("smartdesk_trace_id") if metadata else None
        root_span_id = metadata.get("smartdesk_root_span_id") if metadata else None
        if not isinstance(trace_id, str):
            yield
            return
        with self.bind(
            trace_id,
            self.thread_id_from_config(config),
            root_span_id if isinstance(root_span_id, str) else None,
        ):
            yield

    def emit_event(
        self,
        event_name: str,
        *,
        thread_id: str | None = None,
        status: str | None = None,
        attributes: dict[str, Any] | None = None,
        error_type: str | None = None,
        duration_ms: float | None = None,
    ) -> None:
        context = _ACTIVE_TRACE.get()
        self._log(
            event_name,
            trace_id=context.trace_id if context else None,
            span_id=context.span_id if context else None,
            thread_id=thread_id or (context.thread_id if context else None),
            status=status,
            error_type=error_type,
            duration_ms=duration_ms,
            attributes=attributes,
        )

    def trace_has_failures(self, trace_id: str) -> bool:
        with self._lock:
            trace = self._traces.get(trace_id)
            return bool(
                trace
                and any(span.status == "failed" for span in trace.spans)
            )

    def get_traces(self, thread_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            traces = [
                asdict(trace)
                for trace in self._traces.values()
                if thread_id is None or trace.thread_id == thread_id
            ]
        return traces

    def get_metrics(self) -> dict[str, Any]:
        with self._lock:
            metrics: dict[str, Any] = {
                name: self._counters.get(name, 0)
                for name in (
                    "workflow_executions_total",
                    "workflow_successful_total",
                    "workflow_failed_total",
                    "workflow_paused_total",
                    "workflow_cancelled_total",
                    "agent_executions_total",
                    "tool_calls_total",
                    "tool_call_failures_total",
                    "llm_calls_total",
                    "rag_retrievals_total",
                )
            }
            for name in (
                "workflow_duration_ms",
                "agent_execution_duration_ms",
            ):
                values = self._durations.get(name, self._duration_bucket())
                count = int(values["count"])
                total_ms = float(values["total_ms"])
                metrics[name] = {
                    "count": count,
                    "total_ms": round(total_ms, 3),
                    "average_ms": (
                        round(total_ms / count, 3) if count else 0.0
                    ),
                    "max_ms": round(float(values["max_ms"]), 3),
                }
            return metrics

    def clear(self) -> None:
        """Clear traces and metrics, primarily for isolated tests."""
        with self._lock:
            self._traces.clear()
            self._counters.clear()
            self._durations.clear()


class ObservedWorkflow:
    """Instrument synchronous graph execution while delegating graph APIs."""

    def __init__(self, workflow: Any, observability: Observability) -> None:
        self._workflow = workflow
        self._observability = observability

    def invoke(
        self,
        input: Any,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        thread_id = self._observability.thread_id_from_config(config)
        with self._observability.span(
            "workflow.execute",
            kind="workflow",
            thread_id=thread_id,
        ) as workflow_span:
            traced_config = self._observability.add_trace_metadata(
                config,
                workflow_span.trace_id,
                workflow_span.span_id,
            )
            result = self._workflow.invoke(
                input,
                config=traced_config,
                **kwargs,
            )
            if isinstance(result, dict) and result.get("__interrupt__"):
                workflow_span.status = "paused"
            elif self._observability.trace_has_failures(workflow_span.trace_id):
                workflow_span.status = "failed"
            elif (
                isinstance(result, dict)
                and result.get("ticket_creation_status")
                in {"failed", "uncertain"}
            ):
                workflow_span.status = "failed"
            return result

    def stream(
        self,
        input: Any,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        thread_id = self._observability.thread_id_from_config(config)
        with self._observability.span(
            "workflow.execute",
            kind="workflow",
            thread_id=thread_id,
        ) as workflow_span:
            traced_config = self._observability.add_trace_metadata(
                config,
                workflow_span.trace_id,
                workflow_span.span_id,
            )
            for item in self._workflow.stream(
                input,
                config=traced_config,
                **kwargs,
            ):
                if isinstance(item, dict) and item.get("__interrupt__"):
                    workflow_span.status = "paused"
                yield item
            if (
                workflow_span.status == "running"
                and self._observability.trace_has_failures(workflow_span.trace_id)
            ):
                workflow_span.status = "failed"

    def __getattr__(self, name: str) -> Any:
        return getattr(self._workflow, name)


P = ParamSpec("P")
R = TypeVar("R")


def traced_span(
    name: str,
    *,
    kind: str,
    agent_name: str,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorate a boundary without recording arguments or return values."""
    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            context = _ACTIVE_TRACE.get()
            observability = (
                context.observability if context else get_observability()
            )
            with observability.span(
                name,
                kind=kind,
                thread_id=context.thread_id if context else None,
                agent_name=agent_name,
            ):
                return function(*args, **kwargs)

        return wrapped

    return decorate


_DEFAULT_OBSERVABILITY = Observability()


def get_observability() -> Observability:
    return _DEFAULT_OBSERVABILITY
