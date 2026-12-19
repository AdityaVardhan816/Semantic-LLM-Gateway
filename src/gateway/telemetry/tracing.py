from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor


def configure_tracing(service_name: str, otlp_endpoint: str = "") -> trace.Tracer:
    """Configure OpenTelemetry TracerProvider once per process with optional OTLP export."""
    current = trace.get_tracer_provider()
    if not isinstance(current, TracerProvider):
        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)
        if otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
    return trace.get_tracer(service_name)


@dataclass
class RequestSpanCollector:
    """Collects OTel spans + per-stage millisecond durations for waterfall rendering."""

    tracer: trace.Tracer
    trace_id_hex: str = ""
    spans_ms: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str, attributes: dict[str, str | float | int | bool] | None = None) -> Iterator[None]:
        t0 = time.perf_counter()
        with self.tracer.start_as_current_span(name) as span:
            if not self.trace_id_hex:
                ctx = span.get_span_context()
                if ctx.trace_id:
                    self.trace_id_hex = f"{ctx.trace_id:032x}"
            if attributes:
                for k, v in attributes.items():
                    span.set_attribute(k, v)
            try:
                yield
            finally:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                span.set_attribute("duration_ms", elapsed_ms)
                self.spans_ms[name] = elapsed_ms
