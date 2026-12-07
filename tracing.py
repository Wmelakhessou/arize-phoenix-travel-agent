"""Phoenix tracing setup (OpenTelemetry + OpenInference).

Call `setup_tracing()` once, at startup, BEFORE the agent runs.

How it works:
1. `register()` creates an OpenTelemetry TracerProvider and an exporter that ships
   spans over HTTP (OTLP) to the Phoenix server.
2. `LangChainInstrumentor().instrument()` hooks into LangChain/LangGraph so every
   graph node, LLM call and tool call automatically becomes a span, tagged with
   OpenInference attributes (prompts, tool args, token counts, ...).
No changes to agent.py are needed: instrumentation is attached from the outside.
"""

import os

from openinference.instrumentation.langchain import LangChainInstrumentor
from phoenix.otel import register

DEFAULT_PHOENIX_URL = "http://localhost:6006"  # local Phoenix server
_initialized = False


def _http_traces_endpoint() -> str:
    """Phoenix base URL (PHOENIX_COLLECTOR_ENDPOINT or local default) -> its OTLP/HTTP traces endpoint."""
    base = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", DEFAULT_PHOENIX_URL).rstrip("/")
    return base if base.endswith("/v1/traces") else f"{base}/v1/traces"


def setup_tracing() -> None:
    global _initialized
    if _initialized:  # avoid double-instrumenting (e.g. with uvicorn --reload)
        return

    tracer_provider = register(
        # Groups traces in the Phoenix UI. Override with PHOENIX_PROJECT_NAME in .env.
        project_name=os.getenv("PHOENIX_PROJECT_NAME", "travel-agent"),
        # Always pass an explicit OTLP/HTTP endpoint. register()'s own default, and its handling of a
        # bare PHOENIX_COLLECTOR_ENDPOINT, is gRPC on localhost:4317, the standard OTel port, which any
        # other OTel backend (e.g. a local Jaeger) may own, silently swallowing our traces.
        endpoint=_http_traces_endpoint(),
        # Export spans in the background in batches instead of blocking each request.
        batch=True,
    )
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
    _initialized = True
