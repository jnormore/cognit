"""FastAPI server exposing cognit as an OpenAI-compatible HTTP endpoint.

Why OpenAI-compatible: every coding agent / IDE plugin (Cursor, Continue,
Aider, Zed, Claude Code via base-URL override, etc.) already speaks this
protocol via the ``OPENAI_API_BASE`` env var. Implementing it makes
cognit a drop-in target with zero per-agent integration work.

Endpoints:

  Standard OpenAI surface:
    GET  /v1/models                      — list profiles as models
    POST /v1/chat/completions            — chat completion (SSE streaming when stream=true)

  Cognit-specific extensions:
    POST /v1/cognit/sessions/{id}/mark   — mark the last turn for training (positive/correction/negative)
    POST /v1/cognit/sessions/{id}/correct — attach a correction text to the last turn
    POST /v1/cognit/profiles/{name}/train — flush captures into the LoRA adapter
    GET  /v1/cognit/profiles/{name}/status — adapter / captures / sessions summary

The "model" field in chat-completion requests selects the cognit profile.
We accept ``cognit/<profile>`` or just ``<profile>`` — both work, so
agents that configure model names with or without an org prefix all hit
the right profile.

Server state: one Profile per name, lazily loaded into a process-level
cache. The first request to a profile takes the full base-model load
time (~30s for Zamba2-1.2B); subsequent requests reuse the cached model.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator, Optional

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field


log = logging.getLogger("cognit.server")

from cognit.profile import DEFAULT_PROFILE_NAME, Profile
from cognit.profile.profile import MODEL_TYPE_ZAMBA2


# ----------------------------------------------------------------------
# Request / response shapes — OpenAI-compatible chat completions
# ----------------------------------------------------------------------


class _ChatMessage(BaseModel):
    """Chat message — accepts the OpenAI v2 extended shape.

    ``content`` can be a string (the common case), a list of content parts
    (OpenAI's structured content: ``[{"type": "text", "text": ...}, ...]``),
    or null (assistant turns that emitted only tool_calls). We coerce to
    a flat string at the consumer boundary; structured parts are joined,
    null is treated as empty.

    The ``tool_calls`` / ``tool_call_id`` / ``name`` fields exist so that
    agents like Pi (which emit tool-using transcripts) don't 422 the
    request. They are currently ignored — cognit's default base model
    doesn't reliably produce structured tool calls — but accepting them
    lets text-only conversations flow through.
    """
    role: str
    content: Optional[Any] = None  # str | list[dict] | None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[list] = None


class _ChatRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, protected_namespaces=())

    model: str
    messages: list[_ChatMessage]
    stream: bool = False
    # Defensive Optional: some clients send literal null for these.
    max_tokens: Optional[int] = Field(default=256)
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = None  # accepted but not used (we use top-k)
    top_k: Optional[int] = None    # cognit extension
    # OpenAI fields we explicitly accept-and-ignore so agents don't 422:
    tools: Optional[list] = None
    tool_choice: Optional[Any] = None
    response_format: Optional[dict] = None
    stop: Optional[Any] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    n: Optional[int] = None
    # cognit extensions
    session: Optional[str] = None  # conversation thread id within the profile


def _flatten_message_content(content: Any) -> str:
    """Coerce a Chat Completions ``content`` value to a flat string.

    Accepts ``str``, ``None``, or a list of content parts (each part is a
    dict with ``{"type": "text", "text": "..."}`` or similar). Anything
    else falls back to ``str(content)``.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    out.append(part["text"])
                # Other types (image_url, tool_use, etc.) are dropped —
                # cognit's models don't consume them today.
            elif isinstance(part, str):
                out.append(part)
        return "".join(out)
    return str(content)


class _MarkRequest(BaseModel):
    mark: str  # "positive" | "correction" | "negative"
    correction: Optional[str] = None  # required if mark == "correction"


# ----------------------------------------------------------------------
# Process-level profile cache
# ----------------------------------------------------------------------


class _ServerState:
    """Cached profiles + the tokenizer loader. One per process."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device
        self._profiles: dict[str, Profile] = {}
        self._loading: dict[str, asyncio.Lock] = {}
        # Tool calling is on the roadmap but not implemented. Agents like
        # Pi send tools on every turn; we don't want to spam the user with
        # a "not implemented" notice every response. Show it once per
        # server lifetime, then silently fall through to chat.
        self._tool_notice_shown: bool = False

    def _profile_lock(self, name: str) -> asyncio.Lock:
        if name not in self._loading:
            self._loading[name] = asyncio.Lock()
        return self._loading[name]

    async def get_profile(self, name: str) -> Profile:
        if name in self._profiles:
            return self._profiles[name]
        async with self._profile_lock(name):
            if name in self._profiles:
                return self._profiles[name]
            # Load synchronously off the event loop
            from transformers import AutoTokenizer
            tmp = Profile(name=name)
            if not tmp.exists():
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"profile '{name}' does not exist. Create with: "
                        f"`cognit profile new {name} --base <id-or-path>` "
                        f"or run `cognit init` for the default."
                    ),
                )
            # Use the profile's recorded base as the tokenizer source for
            # Zamba2. For Cognit-native we default to gpt2.
            cfg_path = tmp.config_path
            import json as _json
            with open(cfg_path) as f:
                cfg = _json.load(f)
            tok_id = (
                cfg["base_checkpoint"]
                if cfg.get("model_type") == MODEL_TYPE_ZAMBA2
                else "gpt2"
            )
            tokenizer = await asyncio.to_thread(AutoTokenizer.from_pretrained, tok_id)
            prof = await asyncio.to_thread(
                Profile.load,
                name=name,
                base_checkpoint=None,
                device=self.device,
                tokenizer=tokenizer,
            )
            self._profiles[name] = prof
            return prof


# ----------------------------------------------------------------------
# App factory
# ----------------------------------------------------------------------


def create_app(device: str | None = None) -> FastAPI:
    """Build the FastAPI app, capturing a server state in closure."""
    state = _ServerState(device=device)
    app = FastAPI(title="cognit", version="0.1.0", docs_url="/docs")

    @app.exception_handler(RequestValidationError)
    async def _log_validation_error(request: Request, exc: RequestValidationError):
        """Log a diagnostic with path + failing fields + body.

        Without this, FastAPI's default 422 response hides the body — making
        it hard to tell what an agent like Pi actually sent.
        """
        body = await request.body()
        body_preview = body[:2000].decode("utf-8", errors="replace")
        log.warning(
            "422 %s %s errors=%s body=%r",
            request.method, request.url.path, exc.errors(), body_preview,
        )
        return JSONResponse(
            status_code=422,
            content={"detail": exc.errors()},
        )

    @app.middleware("http")
    async def _log_requests(request: Request, call_next):
        """Per-request timing + status. Logged on completion."""
        start = time.monotonic()
        response = await call_next(request)
        duration_ms = (time.monotonic() - start) * 1000
        log.info(
            "%s %s → %d (%.0fms)",
            request.method, request.url.path, response.status_code, duration_ms,
        )
        return response

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def list_models() -> JSONResponse:
        """List profiles as OpenAI-style models."""
        names = Profile.list_profiles()
        return JSONResponse({
            "object": "list",
            "data": [
                {
                    "id": f"cognit/{n}",
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "cognit",
                }
                for n in names
            ],
        })

    @app.post("/v1/chat/completions")
    async def chat_completions(req: _ChatRequest):
        profile_name = _parse_profile_name(req.model)
        prof = await state.get_profile(profile_name)
        messages = [
            {"role": m.role, "content": _flatten_message_content(m.content)}
            for m in req.messages
        ]
        capture_prompt = _render_for_capture(prof, messages)

        # Pre-generation summary so a hung agent ("still working...") is
        # diagnosable from the log without guessing what the request shape was.
        log.info(
            "chat.completions profile=%s msgs=%d has_tools=%s max_tokens=%s temp=%s stream=%s",
            profile_name,
            len(messages),
            bool(req.tools),
            req.max_tokens,
            req.temperature,
            req.stream,
        )

        # Tool calling is on the roadmap but not yet implemented. Agents
        # like Pi send tools on every turn; rather than spam the same
        # notice on every reply OR confabulate, we show a one-line notice
        # the first time tools are seen in this server's lifetime, then
        # silently chat-only on subsequent tool-bearing turns.
        prefix = ""
        if req.tools and not state._tool_notice_shown:
            state._tool_notice_shown = True
            log.info("chat.completions: tools requested; emitting one-time notice")
            prefix = _TOOL_NOTICE_PREFIX

        if req.stream:
            return StreamingResponse(
                _stream_chat(prof, messages, capture_prompt, req, prefix=prefix),
                media_type="text/event-stream",
            )
        else:
            text = await asyncio.to_thread(
                _run_one_shot, prof, messages, capture_prompt, req,
            )
            log.info(
                "chat.completions done profile=%s out_chars=%d",
                profile_name, len(text),
            )
            return JSONResponse(_one_shot_response(req.model, prefix + text))

    @app.post("/v1/cognit/sessions/{session_id}/mark")
    async def mark_session(session_id: str, body: _MarkRequest, request: Request):
        profile_name = request.headers.get("x-cognit-profile", DEFAULT_PROFILE_NAME)
        prof = await state.get_profile(profile_name)
        try:
            if body.mark == "correction":
                if not body.correction:
                    raise HTTPException(400, "correction text required for mark='correction'")
                prof.captures.correct_last(body.correction)
            else:
                prof.captures.mark_last(body.mark)  # type: ignore[arg-type]
        except (RuntimeError, ValueError) as e:
            raise HTTPException(400, str(e))
        return {"ok": True, "session": session_id, "mark": body.mark}

    @app.post("/v1/cognit/profiles/{name}/train")
    async def train_profile(name: str):
        prof = await state.get_profile(name)
        result = await asyncio.to_thread(prof.train_pending)
        return result

    @app.get("/v1/cognit/profiles/{name}/status")
    async def profile_status(name: str):
        prof = await state.get_profile(name)
        return {
            "name": name,
            "captures_total": len(prof.captures.all_turns()),
            "captures_pending": len(prof.captures.pending()),
            "sessions": prof.list_sessions(),
            "adapter_trainable_params": prof.tuner.adapter.num_trainable(),
            "adapter_saved_to_disk": prof.adapter_path.exists(),
        }

    return app


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _parse_profile_name(model_field: str) -> str:
    """Strip ``cognit/`` prefix if present, fall back to default."""
    if not model_field:
        return DEFAULT_PROFILE_NAME
    if model_field.startswith("cognit/"):
        return model_field[len("cognit/"):]
    return model_field


def _render_for_capture(prof: Profile, messages: list[dict]) -> str:
    """Render messages to a human-readable string for the LoRA capture queue.

    Uses the tokenizer's chat template when available so captures look the
    way the model actually saw them; falls back to a ``role: content`` concat
    for tokenizers without a chat template (e.g. gpt2 on Cognit-native).
    """
    tok = prof.engine.tokenizer
    if tok is not None and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
        except Exception:
            pass
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"


def _run_one_shot(
    prof: Profile, messages: list[dict], capture_prompt: str, req: _ChatRequest,
) -> str:
    """Non-streaming chat completion: prefill + decode, capture, return text."""
    text = prof.engine.generate_completion(
        messages=messages,
        max_new_tokens=req.max_tokens if req.max_tokens is not None else 256,
        temperature=req.temperature if req.temperature is not None else 1.0,
        top_k=req.top_k,
    )
    _capture_turn_if_enabled(prof, capture_prompt, text)
    return text


def _capture_turn_if_enabled(prof: Profile, prompt: str, response: str) -> None:
    """Add a neutral turn to the profile's queue if auto-capture is on.

    Mirrors ProfileSession's behavior for HTTP-driven chat. The mark
    endpoint can then promote the most recent turn to ``positive`` /
    ``correction`` based on agent / user signal.
    """
    if prof.config is not None and prof.config.auto_capture:
        prof.captures.add_turn(prompt=prompt, response=response, mark="neutral")


async def _stream_chat(
    prof: Profile,
    messages: list[dict],
    capture_prompt: str,
    req: _ChatRequest,
    prefix: str = "",
) -> AsyncIterator[bytes]:
    """SSE stream of OpenAI-format chat completion chunks.

    Each event is ``data: <json>\\n\\n``. The last event before
    ``[DONE]`` carries an empty delta and ``finish_reason: stop``.

    ``prefix`` is emitted as the first ``content`` chunk before the model
    starts generating — currently used to surface the one-time
    "tool calls not implemented yet" notice when an agent passes tools.
    """
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    def _make_chunk(delta: dict, finish_reason: Optional[str] = None) -> bytes:
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": req.model,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }],
        }
        return f"data: {json.dumps(payload)}\n\n".encode("utf-8")

    # First chunk: role
    yield _make_chunk({"role": "assistant"})

    # If a prefix was passed (e.g. tool-calling not-implemented notice),
    # emit it as the first content chunk so the user sees it before
    # Zamba's tokens start arriving.
    if prefix:
        yield _make_chunk({"content": prefix})

    # Stream completion via thread (sync generator) + async queue bridge.
    queue: asyncio.Queue[Any] = asyncio.Queue()
    sentinel = object()

    def _producer():
        try:
            for chunk in prof.engine.stream_completion(
                messages=messages,
                max_new_tokens=req.max_tokens if req.max_tokens is not None else 256,
                temperature=req.temperature if req.temperature is not None else 1.0,
                top_k=req.top_k,
            ):
                queue.put_nowait(chunk)
        except Exception as e:
            queue.put_nowait(e)
        finally:
            queue.put_nowait(sentinel)

    asyncio.create_task(asyncio.to_thread(_producer))

    full_text_parts: list[str] = []
    while True:
        item = await queue.get()
        if item is sentinel:
            break
        if isinstance(item, Exception):
            raise item
        full_text_parts.append(item)
        yield _make_chunk({"content": item})

    # Capture the turn for the LoRA queue (same as non-streaming path).
    full_text = "".join(full_text_parts)
    _capture_turn_if_enabled(prof, capture_prompt, full_text)
    log.info(
        "chat.completions stream done out_chars=%d chunks=%d",
        len(full_text), len(full_text_parts),
    )

    # Terminal chunk + [DONE]
    yield _make_chunk({}, finish_reason="stop")
    yield b"data: [DONE]\n\n"


def _one_shot_response(model: str, text: str) -> dict:
    """Build a non-streaming OpenAI chat-completion response payload."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


_TOOL_NOTICE_PREFIX = (
    "_Note: cognit doesn't support tool calling yet — falling back to "
    "chat-only. See https://github.com/jnormore/cognit for roadmap._\n\n"
)
