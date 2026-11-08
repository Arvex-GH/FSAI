"""STRATA inference server — OpenAI-compatible API on localhost:1234.

Hermes (and any OpenAI-compatible client) connects to:
    http://localhost:1234/v1

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (streaming, text/event-stream)
  POST /v1/completions        (streaming)

Backed by the StratifiedEngine: real per-token STRATA inference with
micro-router difficulty classification, stratified weight residency,
confidence-gated early exit, speculative drafting, and tiered KV cache.

NOTE: This prototype uses a small randomly-initialized transformer (no
downloadable DeepSeek weights are bundled). The server and API are real and
Hermes-connectable; output quality is limited by the random-init model until
real quantized weights are wired in (see ROADMAP.md Phase 3).
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncGenerator, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .engine import StratifiedEngine, EngineConfig
from .models import TokenDifficulty

# --------------------------------------------------------------------------- app

app = FastAPI(title="STRATA Inference Server", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global engine instance (built on startup).
ENGINE: Optional[StratifiedEngine] = None
MODEL_ID = "strata-1"


# --------------------------------------------------------------------------- startup

@app.on_event("startup")
def _startup() -> None:
    global ENGINE
    cfg = EngineConfig(
        vocab_size=256,          # byte-level vocabulary
        dim=128,
        n_heads=8,
        n_layers=12,
        strata=("early", "mid", "late"),
        tile_rows=32,
        tile_cols=32,
        cache_budget_bytes=256 * 1024,
        router_hidden=64,
        draft_k=3,
        easy_share=0.60,
        medium_share=0.30,
        hard_share=0.10,
        bandwidth_gb_s=25.0,     # DDR4-3200 dual-channel usable (~25 GB/s)
    )
    eng = StratifiedEngine(cfg, seed=42, hardware_name="localhost:1234 server")
    eng.load_weights(dummy=True)
    ENGINE = eng
    print("[STRATA] server engine ready on localhost:1234", flush=True)


# --------------------------------------------------------------------------- request/response models

class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = MODEL_ID
    messages: List[Message]
    temperature: float = 0.8
    max_tokens: int = 128
    stream: bool = False
    top_p: float = 1.0
    n: int = 1
    top_k: int = 0
    repetition_penalty: float = 1.2


class CompletionRequest(BaseModel):
    model: Optional[str] = MODEL_ID
    prompt: str
    temperature: float = 0.8
    max_tokens: int = 128
    stream: bool = False
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.2


class ModelData(BaseModel):
    id: str
    object: str = "model"
    owned_by: str = "strata"


class ModelsList(BaseModel):
    object: str = "list"
    data: List[ModelData]


# --------------------------------------------------------------------------- helpers

def _prompt_to_ids(text: str, vocab_size: int) -> List[int]:
    """Encode text as byte-level ids (latin-1 -> 0..255)."""
    raw = text.encode("latin-1", errors="replace")
    return [b for b in raw][:512]


def _ids_to_text(ids: List[int]) -> str:
    try:
        return bytes(ids).decode("utf-8", errors="replace")
    except Exception:
        return "".join(chr(i) for i in ids if 0 <= i < 0x110000)


async def _stream_chat(
    request: ChatCompletionRequest,
) -> AsyncGenerator[bytes, None]:
    if ENGINE is None:
        yield b'data: {"error": "engine not ready"}\n\n'
        return

    # Compose the user prompt from messages.
    prompt = "\n".join(f"{m.role}: {m.content}" for m in request.messages)
    prompt += "\nassistant:"

    prompt_ids = _prompt_to_ids(prompt, ENGINE.cfg.vocab_size)
    max_new = max(1, min(int(request.max_tokens), 256))
    temperature = float(request.temperature) if request.temperature else 0.8
    top_k = int(getattr(request, "top_k", 0) or 0)
    repetition_penalty = float(getattr(request, "repetition_penalty", 1.2) or 1.2)

    created = int(time.time())

    # Prime the engine with the prompt (real forward pass through strata).
    x = ENGINE.embed[prompt_ids].copy() if len(prompt_ids) > 0 else \
        np.zeros((1, ENGINE.cfg.dim))
    now = 0.0
    x, _, _, _, _ = ENGINE._run_strata(x, TokenDifficulty.HARD, now=now)
    now += 0.01
    hidden = x

    # First chunk: role announcement.
    first = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion.chunk",
        "created": created,
        "model": request.model or MODEL_ID,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
    }
    yield f"data: {json.dumps(first)}\n\n".encode()
    await asyncio.sleep(0)

    finish_reason = None
    generated_ids: List[int] = []
    recent_ids: List[int] = list(prompt_ids[-32:]) if prompt_ids else []

    for step in range(max_new):
        next_id, hidden, trace = ENGINE.generate_token(
            hidden, TokenDifficulty.EASY, now=now,
            temperature=temperature, top_k=top_k,
            repetition_penalty=repetition_penalty, recent_ids=recent_ids,
        )
        now += 0.01
        generated_ids.append(next_id)
        recent_ids.append(next_id)
        if len(recent_ids) > 64:
            recent_ids = recent_ids[-64:]

        delta = {"content": _ids_to_text([next_id])}
        chunk = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion.chunk",
            "created": created,
            "model": request.model or MODEL_ID,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk)}\n\n".encode()
        await asyncio.sleep(0)

        if next_id == 0 or len(generated_ids) >= max_new:
            finish_reason = "stop" if next_id == 0 else "length"
            break

    # Final chunk with finish_reason + STRATA metadata.
    final = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion.chunk",
        "created": created,
        "model": request.model or MODEL_ID,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason,
                "strata": {
                    "difficulty": TokenDifficulty.name(trace.difficulty),
                    "strata_reached": trace.strata_reached,
                    "exited_early": trace.exited_early,
                    "draft_hit": trace.draft_hit,
                    "bytes_moved": trace.bytes_moved,
                    "latency_ms": trace.latency_ms,
                },
            }
        ],
    }
    yield f"data: {json.dumps(final)}\n\n".encode()
    yield b"data: [DONE]\n\n"


def _build_chat_response(
    request: ChatCompletionRequest, generated_text: str
) -> dict:
    created = int(time.time())
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": created,
        "model": request.model or MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": generated_text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": len(generated_text),
            "total_tokens": len(generated_text),
        },
    }


# --------------------------------------------------------------------------- routes

@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "engine_ready": ENGINE is not None,
        "model": MODEL_ID,
        "architecture": "STRATA",
    }


@app.get("/v1/models", response_model=ModelsList)
def list_models() -> ModelsList:
    return ModelsList(data=[ModelData(id=MODEL_ID)])


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest) -> Any:
    if ENGINE is None:
        raise HTTPException(status_code=503, detail="engine not ready")

    if request.stream:
        return StreamingResponse(
            _stream_chat(request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    # Non-streaming: generate fully then return.
    prompt = "\n".join(f"{m.role}: {m.content}" for m in request.messages)
    prompt += "\nassistant:"
    prompt_ids = _prompt_to_ids(prompt, ENGINE.cfg.vocab_size)

    temperature = float(request.temperature) if request.temperature else 0.8
    top_k = int(request.top_k or 0)
    repetition_penalty = float(request.repetition_penalty or 1.2)

    x = ENGINE.embed[prompt_ids].copy() if len(prompt_ids) > 0 else \
        np.zeros((1, ENGINE.cfg.dim))
    now = 0.0
    x, _, _, _, _ = ENGINE._run_strata(x, TokenDifficulty.HARD, now=now)
    now += 0.01
    hidden = x

    generated_ids: List[int] = []
    recent_ids: List[int] = list(prompt_ids[-32:]) if prompt_ids else []
    for _ in range(max(1, min(int(request.max_tokens), 256))):
        next_id, hidden, _ = ENGINE.generate_token(
            hidden, TokenDifficulty.EASY, now=now,
            temperature=temperature, top_k=top_k,
            repetition_penalty=repetition_penalty, recent_ids=recent_ids,
        )
        now += 0.01
        generated_ids.append(next_id)
        recent_ids.append(next_id)
        if len(recent_ids) > 64:
            recent_ids = recent_ids[-64:]
        if next_id == 0:
            break

    text = _ids_to_text(generated_ids)
    return _build_chat_response(request, text)


@app.post("/v1/completions")
async def completions(request: CompletionRequest) -> Any:
    """Minimal completions endpoint for compatibility."""
    prompt = request.prompt if isinstance(request.prompt, str) else ""
    prompt_ids = _prompt_to_ids(prompt, ENGINE.cfg.vocab_size if ENGINE else 256)

    x = ENGINE.embed[prompt_ids].copy() if len(prompt_ids) > 0 else \
        np.zeros((1, ENGINE.cfg.dim))
    now = 0.0
    x, _, _, _, _ = ENGINE._run_strata(x, TokenDifficulty.HARD, now=now)
    now += 0.01
    hidden = x

    generated_ids: List[int] = []
    temperature = float(request.temperature) if request.temperature else 0.8
    top_k = int(request.top_k or 0)
    repetition_penalty = float(request.repetition_penalty or 1.2)
    recent_ids: List[int] = list(prompt_ids[-32:]) if prompt_ids else []
    for _ in range(max(1, min(int(request.max_tokens), 256))):
        next_id, hidden, _ = ENGINE.generate_token(
            hidden, TokenDifficulty.EASY, now=now,
            temperature=temperature, top_k=top_k,
            repetition_penalty=repetition_penalty, recent_ids=recent_ids,
        )
        now += 0.01
        generated_ids.append(next_id)
        recent_ids.append(next_id)
        if len(recent_ids) > 64:
            recent_ids = recent_ids[-64:]
        if next_id == 0:
            break

    text = _ids_to_text(generated_ids)
    created = int(time.time())
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
        "object": "text_completion",
        "created": created,
        "model": request.model or MODEL_ID,
        "choices": [
            {"index": 0, "text": text, "finish_reason": "stop"}
        ],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(generated_ids),
            "total_tokens": len(prompt_ids) + len(generated_ids),
        },
    }


# --------------------------------------------------------------------------- dev entrypoint

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=1234, log_level="info")
