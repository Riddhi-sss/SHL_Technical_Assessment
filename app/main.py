from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.agent import AssessmentAgent
from app.models import ChatRequest, ChatResponse, HealthResponse

agent: AssessmentAgent | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global agent
    agent = AssessmentAgent()
    yield


app = FastAPI(title="shl-recommender", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    if agent is None:
        raise RuntimeError("Agent not initialized")
    return agent.chat(request.messages)
