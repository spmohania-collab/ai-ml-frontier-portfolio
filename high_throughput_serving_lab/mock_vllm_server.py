"""Lightweight local FastAPI mock vLLM /v1/chat/completions endpoint for load testing."""
from __future__ import annotations

import asyncio
import random
import time

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Mock vLLM Serving Endpoint", version="1.0.0")


class ChatRequest(BaseModel):
    model: str = "unsloth/llama-3-8b-bnb-4bit"
    messages: list[dict[str, str]]
    max_tokens: int = 64


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest) -> dict:
    t0 = time.perf_counter()
    # Simulate realistic continuous-batching decode latency (15ms - 55ms)
    await asyncio.sleep(random.uniform(0.015, 0.055))
    prompt_tokens = sum(len(m.get("content", "").split()) for m in req.messages) + 4
    completion_tokens = min(req.max_tokens, random.randint(16, 48))
    return {
        "id": f"chatcmpl-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "PagedAttention + Continuous Batching response."},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "server_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
