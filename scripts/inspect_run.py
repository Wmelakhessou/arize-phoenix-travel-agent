"""Poor man's tracing: run the agent once and print every message it produced.

This is what debugging looks like WITHOUT an observability tool. We call the
agent directly (bypassing the HTTP API) so we get the full message history back,
not just the final answer. Phoenix will replace this script with a UI.

Usage:
    poetry run python scripts/inspect_run.py "your question here"
"""

import sys
from pathlib import Path

# Make the project root importable so `from agent import ...` works from scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402

from tracing import setup_tracing  # noqa: E402

load_dotenv()
setup_tracing()  # this run will also show up in Phoenix

from agent import build_agent  # noqa: E402

question = sys.argv[1] if len(sys.argv) > 1 else "What are the top 3 attractions to visit in Lisbon this winter?"

# 1. Build the LangGraph agent (same function api.py uses).
agent = build_agent()

# 2. Run it. The state is a dict with a "messages" list; we seed it with the user's question.
result = agent.invoke({"messages": [HumanMessage(content=question)]})

# 3. The final state holds EVERY message from the run, in order. The API only returns the last one.
for i, msg in enumerate(result["messages"]):
    kind = type(msg).__name__  # HumanMessage, AIMessage, or ToolMessage

    if getattr(msg, "tool_calls", None):
        # An AIMessage with tool_calls = the LLM asking to run a tool instead of answering.
        calls = [(call["name"], call["args"]) for call in msg.tool_calls]
        print(f"{i} {kind}: wants tool -> {calls}")
    else:
        print(f"{i} {kind}: {msg.content[:200]!r}")

    # AIMessages carry token usage reported by OpenAI (this is what you pay for).
    usage = getattr(msg, "usage_metadata", None)
    if usage:
        print(f"   tokens: {usage['input_tokens']} in / {usage['output_tokens']} out")
