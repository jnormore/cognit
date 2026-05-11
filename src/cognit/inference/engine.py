"""Inference engine: prefill / step / sample / generate.

Wraps a Cognit model with the inference-time machinery needed to run it
in production: prefill an initial context, then decode tokens one-at-a-time
with proper cache management.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Iterator, Optional

import torch
from torch.nn import functional as F

from cognit.inference.state import Cache
from cognit.model.hybrid import Cognit

if TYPE_CHECKING:
    from cognit.model.zamba2 import Zamba2Adapter, Zamba2Cache


class InferenceEngine:
    """Inference engine wrapping a Cognit model.

    Manages per-session caches and exposes prefill / step / sample APIs
    that real inference deployments need.
    """

    def __init__(
        self,
        model: Cognit | Zamba2Adapter,
        max_context_len: int,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        tokenizer=None,
    ):
        self.model = model.eval()
        self.max_context_len = max_context_len
        if device is None:
            device = next(model.parameters()).device
        if dtype is None:
            dtype = next(model.parameters()).dtype
        self.device = device
        self.dtype = dtype
        self.tokenizer = tokenizer

    def create_cache(self) -> Cache | Zamba2Cache:
        """Allocate a fresh per-session cache sized for max_context_len."""
        return self.model.create_cache(
            max_len=self.max_context_len,
            device=self.device,
            dtype=self.dtype,
        )

    @torch.no_grad()
    def prefill(self, token_ids: list[int], cache: Cache | Zamba2Cache) -> torch.Tensor:
        """Process initial context tokens; populate cache. Returns logits for the last position."""
        if not token_ids:
            raise ValueError("prefill requires at least one token")
        tokens = torch.tensor([token_ids], device=self.device, dtype=torch.long)
        logits = self.model(tokens, caches=cache)
        return logits[0, -1, :]

    @torch.no_grad()
    def step(self, token_id: int, cache: Cache | Zamba2Cache) -> torch.Tensor:
        """Process one new token using the cache. Returns next-position logits."""
        tokens = torch.tensor([[token_id]], device=self.device, dtype=torch.long)
        logits = self.model(tokens, caches=cache)
        return logits[0, -1, :]

    def sample(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> int:
        """Sample one token from logits (1D tensor of shape [vocab_size])."""
        if temperature == 0.0:
            return int(logits.argmax(dim=-1).item())
        scaled = logits / max(temperature, 1e-8)
        if top_k is not None:
            top_vals, _ = scaled.topk(top_k, dim=-1)
            cutoff = top_vals[-1]
            scaled = torch.where(scaled < cutoff, torch.tensor(float("-inf"), device=scaled.device), scaled)
        probs = F.softmax(scaled, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        stop_token_ids: Optional[Iterable[int]] = None,
        cache: Optional[Cache | Zamba2Cache] = None,
    ) -> list[int]:
        """Greedy or sampled generation. Returns prompt + newly generated tokens.

        ``eos_token_id`` and ``stop_token_ids`` are merged — generation halts on
        any of them. Instruct-tuned models often emit a turn-end token distinct
        from the base EOS, so callers should pass both.

        If ``cache`` is provided, generation continues from its existing state
        (the prompt is treated as additional context appended to whatever the
        cache already holds). If ``cache`` is None, a fresh cache is created.
        """
        if cache is None:
            cache = self.create_cache()

        stop: set[int] = set()
        if eos_token_id is not None:
            stop.add(int(eos_token_id))
        if stop_token_ids is not None:
            stop.update(int(x) for x in stop_token_ids)

        out = list(prompt_ids)
        logits = self.prefill(prompt_ids, cache=cache)

        for _ in range(max_new_tokens):
            next_token = self.sample(logits, temperature=temperature, top_k=top_k)
            out.append(next_token)
            if next_token in stop:
                break
            logits = self.step(next_token, cache=cache)

        return out

    def _resolve_stop_token_ids(self) -> set[int]:
        """Collect all plausible stop-of-turn token IDs from the tokenizer.

        Instruct models commonly stop on a turn-end token (``<|im_end|>``,
        ``<|eot_id|>``, etc.) that is NOT the base ``eos_token_id``. We
        opportunistically include any of these that exist in the vocab.
        """
        ids: set[int] = set()
        tok = self.tokenizer
        if tok is None:
            return ids
        eos = getattr(tok, "eos_token_id", None)
        if isinstance(eos, (list, tuple)):
            ids.update(int(x) for x in eos if x is not None)
        elif eos is not None:
            ids.add(int(eos))
        convert = getattr(tok, "convert_tokens_to_ids", None)
        if convert is None:
            return ids
        unk = getattr(tok, "unk_token_id", None)
        for s in ("<|im_end|>", "<|end_of_turn|>", "<|eot_id|>", "<|endoftext|>"):
            tid = convert(s)
            if tid is None or tid < 0 or tid == unk:
                continue
            ids.add(int(tid))
        return ids

    def _encode_prompt(self, prompt: str, chat: bool) -> list[int]:
        """Encode a user prompt, optionally wrapping it with the model's chat template.

        With ``chat=True`` and a tokenizer that defines ``chat_template``, we
        produce the full instruct-formatted prompt (BOS + role markers + the
        assistant-generation prefix). Otherwise we encode the raw text — the
        right behavior for base models or continued-pretrain use.
        """
        tok = self.tokenizer
        if tok is None:
            raise ValueError("engine has no tokenizer; pass tokenizer= to InferenceEngine()")
        if chat and getattr(tok, "chat_template", None):
            return self._encode_messages([{"role": "user", "content": prompt}])
        return tok.encode(prompt, add_special_tokens=False)

    def _encode_messages(self, messages: list[dict]) -> list[int]:
        """Encode a multi-turn conversation via the tokenizer's chat template.

        Falls back to a role-prefixed concatenation if the tokenizer has no
        chat template (e.g. gpt2 with the Cognit-native profile).
        """
        tok = self.tokenizer
        if tok is None:
            raise ValueError("engine has no tokenizer; pass tokenizer= to InferenceEngine()")
        if getattr(tok, "chat_template", None):
            return list(tok.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
                return_tensors=None,
            ))
        rendered = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        return tok.encode(rendered, add_special_tokens=False)

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        cache: Optional[Cache | Zamba2Cache] = None,
        chat: bool = True,
    ) -> str:
        """Convenience wrapper: encode prompt, generate, decode result.

        With ``chat=True`` (default), wraps ``prompt`` in the tokenizer's chat
        template before encoding and stops on any instruct turn-end token.
        Returns the user prompt followed by the assistant reply. Pass
        ``chat=False`` for raw text completion (base models, continued
        pretrain).

        Requires a tokenizer to be set (constructor arg or attribute).
        """
        if self.tokenizer is None:
            raise ValueError("engine has no tokenizer; pass tokenizer= to InferenceEngine()")
        prompt_ids = self._encode_prompt(prompt, chat=chat)
        out_ids = self.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            stop_token_ids=self._resolve_stop_token_ids(),
            cache=cache,
        )
        if chat and getattr(self.tokenizer, "chat_template", None):
            new_ids = out_ids[len(prompt_ids):]
            reply = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            return f"{prompt}{reply}" if prompt.endswith(("\n", " ")) else f"{prompt}\n{reply}"
        return self.tokenizer.decode(out_ids)

    def generate_completion(
        self,
        prompt: Optional[str] = None,
        max_new_tokens: int = 100,
        messages: Optional[list[dict]] = None,
        chat: bool = False,
        **kwargs,
    ) -> str:
        """Like ``generate_text`` but returns only the newly generated text.

        Provide exactly one of ``prompt`` (string) or ``messages`` (OpenAI-style
        role/content list). When ``messages`` is given, the tokenizer's chat
        template is applied — the right path for instruct models.

        With ``prompt``, defaults to ``chat=False`` (raw encode) because callers
        that use the string interface (chat REPL, legacy code) pre-render their
        own prompts and rely on cache continuity across turns.
        """
        if self.tokenizer is None:
            raise ValueError("engine has no tokenizer; pass tokenizer= to InferenceEngine()")
        if (prompt is None) == (messages is None):
            raise ValueError("provide exactly one of prompt= or messages=")
        if messages is not None:
            prompt_ids = self._encode_messages(messages)
            instruct = True
        else:
            assert prompt is not None
            prompt_ids = self._encode_prompt(prompt, chat=chat)
            instruct = chat
        out_ids = self.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            stop_token_ids=self._resolve_stop_token_ids(),
            **kwargs,
        )
        new_ids = out_ids[len(prompt_ids):]
        if instruct:
            return self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return self.tokenizer.decode(new_ids)

    def stream_completion(
        self,
        prompt: Optional[str] = None,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        cache: Optional[Cache | Zamba2Cache] = None,
        chat: bool = False,
        messages: Optional[list[dict]] = None,
    ) -> Iterator[str]:
        """Stream the newly generated text as it's produced, token by token.

        Provide exactly one of ``prompt`` (string) or ``messages`` (OpenAI-style
        list). When ``messages`` is given, the tokenizer's chat template is
        applied.

        Yields text deltas — strings that, concatenated, equal the full
        completion. Used by the HTTP server's SSE streaming and by any
        interactive UI that wants to show tokens as they arrive.

        Decoding gotcha: BPE/SentencePiece tokenizers can emit incomplete
        multi-byte characters for a single token ID. We handle this by
        decoding the *accumulated* sequence each step and yielding only
        the diff — guarantees no malformed character ever escapes.

        On a stop token or after ``max_new_tokens``, the iterator terminates.
        """
        if self.tokenizer is None:
            raise ValueError("engine has no tokenizer; pass tokenizer= to InferenceEngine()")
        if (prompt is None) == (messages is None):
            raise ValueError("provide exactly one of prompt= or messages=")
        if cache is None:
            cache = self.create_cache()

        if messages is not None:
            prompt_ids = self._encode_messages(messages)
        else:
            assert prompt is not None
            prompt_ids = self._encode_prompt(prompt, chat=chat)
        if not prompt_ids:
            raise ValueError("prompt encodes to zero tokens")

        stop = self._resolve_stop_token_ids()
        logits = self.prefill(prompt_ids, cache=cache)

        # Accumulator for the completion tokens only (not the prompt).
        # We decode the accumulator after each new token and yield the
        # text-level delta from the previous decode.
        completion_ids: list[int] = []
        prev_text = ""

        for _ in range(max_new_tokens):
            next_token = self.sample(logits, temperature=temperature, top_k=top_k)
            if next_token in stop:
                break
            completion_ids.append(next_token)

            cur_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
            if len(cur_text) > len(prev_text):
                delta = cur_text[len(prev_text):]
                yield delta
                prev_text = cur_text
            # else: token decoded to nothing yet (e.g., partial multi-byte
            # char). Wait for the next token to flush it.

            logits = self.step(next_token, cache=cache)
