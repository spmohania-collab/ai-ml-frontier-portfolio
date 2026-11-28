from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from router_telemetry import check_ollama_status, init_telemetry_db, route_inference


app = FastAPI(
    title="MLOps Hybrid Model Router API",
    version="1.0.0",
    description="Production REST endpoint for Local Ollama + Cloud Gemini routing with SQLite telemetry.",
)


class InferRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="User prompt for inference")
    prefer_local: bool = Field(default=True, description="Prefer local Ollama ($0.00) when available")
    local_model: str = Field(default="qwen2.5:7b", description="Preferred local open-weight model")


@app.on_event("startup")
def on_startup() -> None:
    init_telemetry_db()


@app.get("/health")
def health() -> dict:
    ollama = check_ollama_status()
    return {
        "status": "ok",
        "service": "mlops-hybrid-router",
        "ollama_running": ollama["running"],
        "local_models": ollama["models"],
    }


@app.post("/v1/infer")
def infer(req: InferRequest) -> dict:
    return route_inference(
        prompt=req.prompt,
        prefer_local=req.prefer_local,
        local_model=req.local_model,
    )
