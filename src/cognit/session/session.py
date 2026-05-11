"""Session: persistent inference state keyed by namespace.

Usage::

    engine = InferenceEngine(model, max_context_len=4096)
    store = SessionStore("./sessions")

    with Session(engine, store, namespace="my-project") as s:
        out = s.generate(prompt_ids, max_new_tokens=20)
    # On exit: SSM state checkpointed to disk under "my-project"

    # Later, in another process:
    with Session(engine, store, namespace="my-project") as s:
        # Mamba state from prior session is loaded; generation continues
        out = s.generate(more_prompt_ids, max_new_tokens=20)
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from cognit.inference.engine import InferenceEngine
from cognit.inference.state import Cache
from cognit.session.store import SessionStore

if TYPE_CHECKING:
    from cognit.model.zamba2 import Zamba2Cache


class Session:
    """Stateful inference session backed by a SessionStore namespace.

    On enter: allocate fresh cache and load any persisted Mamba state.
    On exit: persist the cache's Mamba state back to the store.

    KV caches are NOT persisted — they reset between sessions. SSM state
    persists, which is the load-bearing "cognition across sessions" property.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        store: SessionStore,
        namespace: str,
    ):
        self.engine = engine
        self.store = store
        self.namespace = namespace
        self.cache: Optional[Cache | Zamba2Cache] = None

    def __enter__(self) -> "Session":
        self.cache = self.engine.create_cache()
        # Pass the model along so Zamba2-style caches (which need a
        # warm-up forward to materialize their per-layer storage) can
        # use it. Native MambaCache load ignores this argument.
        self.store.load(self.namespace, self.cache, model=self.engine.model)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.cache is not None:
            # Persist on normal exit. On exception, still persist so we
            # don't lose the work (could change this if undesirable).
            self.store.save(self.namespace, self.cache, model=self.engine.model)
        self.cache = None

    def checkpoint(self) -> None:
        """Persist current Mamba state without closing the session."""
        if self.cache is None:
            raise RuntimeError("cannot checkpoint: session not active")
        self.store.save(self.namespace, self.cache, model=self.engine.model)

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        eos_token_id: Optional[int] = None,
    ) -> list[int]:
        """Run generation continuing from the session's cache."""
        if self.cache is None:
            raise RuntimeError("cannot generate: session not active")
        return self.engine.generate(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_token_id=eos_token_id,
            cache=self.cache,
        )

    def prompt(
        self,
        text: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> str:
        """Process a text prompt; return only the newly generated text.

        Requires the engine to have a tokenizer attached.
        """
        if self.cache is None:
            raise RuntimeError("cannot prompt: session not active")
        return self.engine.generate_completion(
            prompt=text,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            cache=self.cache,
        )
