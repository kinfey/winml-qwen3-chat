"""OpenAI-compatible FastAPI server for Qwen3-0.6B on Windows ML (NPU).

Endpoints:
  GET  /v1/health              -> readiness + execution provider
  GET  /v1/models              -> OpenAI-style model list
  POST /v1/chat/completions    -> chat completion (stream=true => SSE)

The model is loaded once at startup in a background thread (the first build can
take ~20-40 min). Until it is ready, chat requests return HTTP 503.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from qwen_engine import MODEL_ID, GenerationSettings, QwenEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

engine = QwenEngine(device="npu")
_load_error: str | None = None
_loading = False


def _load_model() -> None:
    global _load_error, _loading
    _loading = True
    try:
        engine.load()
    except Exception as exc:  # noqa: BLE001 - surface any load failure via /v1/health
        _load_error = f"{type(exc).__name__}: {exc}"
    finally:
        _loading = False


app = FastAPI(title="WinML Qwen3 Chat API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_load_model, daemon=True).start()


# --------------------------------------------------------------------------- #
# Schemas (subset of the OpenAI chat completions API)
# --------------------------------------------------------------------------- #


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[ChatMessage]
    stream: bool = False
    max_tokens: int = 256
    temperature: float = 0.3
    top_p: float = 0.8
    # top_k: int = 20
    repetition_penalty: float = 1.1
    enable_thinking: bool = False


# --------------------------------------------------------------------------- #
# Meta endpoints
# --------------------------------------------------------------------------- #


@app.get("/v1/health")
def health() -> dict:
    status = "ready" if engine.ready else ("error" if _load_error else "loading")
    return {
        "status": status,
        "model": MODEL_ID,
        "device": engine.device,
        "execution_provider": engine.ep_name,
        "cpu_fallback_ready": engine.cpu_ready,
        "error": _load_error,
    }


@app.get("/v1/models")
def list_models() -> dict:
    return {
        "object": "list",
        "data": [{"id": MODEL_ID, "object": "model", "owned_by": "winml"}],
    }


# --------------------------------------------------------------------------- #
# Chat completions
# --------------------------------------------------------------------------- #


def _require_ready() -> None:
    if _load_error:
        raise HTTPException(status_code=500, detail=f"Model failed to load: {_load_error}")
    if not engine.ready:
        raise HTTPException(status_code=503, detail="Model is still loading. Try again shortly.")


def _settings(req: ChatCompletionRequest) -> GenerationSettings:
    return GenerationSettings(
        max_new_tokens=req.max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        # top_k=req.top_k,
        repetition_penalty=req.repetition_penalty,
        enable_thinking=req.enable_thinking,
    )


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    _require_ready()
    messages = [m.model_dump() for m in req.messages]
    settings = _settings(req)
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if req.stream:

        def event_stream():
            # Initial role delta
            yield _sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                    ],
                }
            )
            try:
                for piece in engine.stream(messages, settings):
                    yield _sse(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [
                                {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                            ],
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                yield _sse({"error": {"message": f"{type(exc).__name__}: {exc}"}})
            yield _sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            )
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    text = engine.generate(messages, settings)
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
