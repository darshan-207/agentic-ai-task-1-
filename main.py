"""Simple FastAPI backend serving the 5 Agentic Workflows + Augmented LLM and static HTML UI."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from llm import AugmentedLLM
from workflows import (
    run_augmented_llm,
    run_evaluator_optimizer,
    run_orchestrator_workers,
    run_parallelization,
    run_prompt_chaining,
    run_routing,
)

app = FastAPI(title="Agentic Workflows App")
llm = AugmentedLLM()
STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


class RunRequest(BaseModel):
    workflow: Literal[
        "prompt_chaining",
        "routing",
        "parallelization",
        "orchestrator_workers",
        "evaluator_optimizer",
        "augmented_llm",
    ]
    prompt: str = Field(min_length=1)
    session_id: str = "student-demo"


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.get("/api/info")
def info() -> dict:
    return {"status": "ok", "mode": llm.mode}


@app.post("/api/run")
async def run_workflow(req: RunRequest) -> dict:
    if req.workflow == "prompt_chaining":
        res = await run_prompt_chaining(req.prompt, llm)
    elif req.workflow == "routing":
        res = await run_routing(req.prompt, llm)
    elif req.workflow == "parallelization":
        res = await run_parallelization(req.prompt, llm)
    elif req.workflow == "orchestrator_workers":
        res = await run_orchestrator_workers(req.prompt, llm)
    elif req.workflow == "evaluator_optimizer":
        res = await run_evaluator_optimizer(req.prompt, llm)
    else:
        res = await run_augmented_llm(req.prompt, llm, session_id=req.session_id)

    return {
        "mode": llm.mode,
        "used_mock": llm.last_call_used_mock,
        "llm_error": llm.last_error,
        **res,
    }
