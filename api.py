from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from tracing import setup_tracing

load_dotenv()
setup_tracing()  # must run before the agent is built/invoked so LangChain is instrumented

from agent import build_agent  # noqa: E402

agent = build_agent()

app = FastAPI(
    title="Travel Agent API",
    description="A LangGraph travel assistant with web search and weather forecast tools, traced with Arize Phoenix",
    version="0.1.0",
)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Send a message to the agent and get a response."""
    result = agent.invoke({"messages": [HumanMessage(content=request.message)]})
    return ChatResponse(response=result["messages"][-1].content)


@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok"}
