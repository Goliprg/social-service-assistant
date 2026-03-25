"""FastAPI server that connects the agent to a web frontend."""

import os
os.environ.pop("CLAUDECODE", None)  # Allow Agent SDK to run outside Claude Code

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from agent import run_agent_turn

app = FastAPI(title="Social Service Assistant")

# Allow frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str


class ChatResponse(BaseModel):
    session_id: str
    response: str
    is_final: bool


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Handle a chat turn — send user message, get agent response."""
    result = await run_agent_turn(req.session_id, req.message)
    return ChatResponse(
        session_id=result["session_id"],
        response=result["response"],
        is_final=result["is_final"],
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


# Serve frontend
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    return FileResponse("static/index.html")
