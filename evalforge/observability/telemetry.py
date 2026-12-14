"""Observability: Prometheus metrics, OpenTelemetry tracer, and structured logging."""

from __future__ import annotations

import logging

import structlog
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

EVAL_JOBS_TOTAL = Counter(
    "evalforge_evaluation_jobs_total",
    "Total evaluation jobs submitted",
    ["execution_mode", "status"],
)
EVAL_TASKS_GRADED = Counter(
    "evalforge_tasks_graded_total",
    "Total individual tasks graded",
    ["environment_type", "passed"],
)
EVAL_TASK_LATENCY_MS = Histogram(
    "evalforge_task_latency_ms",
    "Task evaluation latency in milliseconds",
    buckets=(5, 15, 50, 100, 250, 500, 1000, 2500, 5000),
)
EVAL_REWARD_GAUGE = Gauge(
    "evalforge_latest_mean_reward",
    "Mean reward of latest evaluation job",
    ["model_id"],
)
WORKER_ACTIVE_GAUGE = Gauge(
    "evalforge_active_workers",
    "Number of active evaluation workers",
)


def configure_observability(service_name: str = "frontier-evalforge") -> trace.Tracer:
    """Initialize structured logging and OpenTelemetry tracing provider."""
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
    )
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    trace.set_tracer_provider(provider)
    return trace.get_tracer(service_name)


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Render Prometheus exposition format bytes and content type."""
    return generate_latest(), CONTENT_TYPE_LATEST
