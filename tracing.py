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


def phoenix_base_url() -> str:
    """Phoenix server URL from PHOENIX_COLLECTOR_ENDPOINT (with or without /v1/traces) or the local default.

    Shared by the app (to send traces) and the scripts (to read spans and log annotations).
    """
    url = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", DEFAULT_PHOENIX_URL).rstrip("/")
    return url.removesuffix("/v1/traces")


def _http_traces_endpoint() -> str:
    """The Phoenix server's OTLP/HTTP traces endpoint."""
    return f"{phoenix_base_url()}/v1/traces"


def setup_tracing() -> None:
    global _initialized
    if _initialized:  # guard against calling setup_tracing() twice in the same process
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
