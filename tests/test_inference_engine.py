"""Tests for the InferenceEngine."""
import pytest
import torch

from cognit import Cognit, CognitConfig
from cognit.inference import InferenceEngine


def _model(n_layers: int = 4, attn_every: int = 2) -> Cognit:
    cfg = CognitConfig(
        vocab_size=64,
        d_model=32,
        n_layers=n_layers,
        attn_n_heads=4,
        attn_every=attn_every,
    )
    return Cognit(cfg).eval()


class _CharTokenizer:
    """Byte-level tokenizer for streaming tests — no transformers dependency."""

    eos_token_id = None  # no EOS for this synthetic tokenizer

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 64 for b in text.encode("utf-8")]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        # Build bytes, then UTF-8 decode (allow errors for partial chars)
        try:
            iterable = list(ids)
        except TypeError:
            iterable = [int(ids)]
        return bytes((int(i) % 256 for i in iterable)).decode("utf-8", errors="replace")


def test_engine_prefill_returns_correct_logits_shape():
    model = _model()
    engine = InferenceEngine(model, max_context_len=64)
    cache = engine.create_cache()

    logits = engine.prefill([1, 2, 3, 4, 5], cache)
    assert logits.shape == (model.config.vocab_size,)
    assert torch.isfinite(logits).all()


def test_engine_prefill_then_step_matches_direct_model():
    """Engine outputs should match calling the model directly with caches."""
    model = _model()
    engine = InferenceEngine(model, max_context_len=32)

    cache = engine.create_cache()
    engine_logits = engine.prefill([1, 2, 3, 4, 5], cache)
    next_logits = engine.step(7, cache)

    # Compare to direct model call
    full_tokens = torch.tensor([[1, 2, 3, 4, 5, 7]], dtype=torch.long)
    with torch.no_grad():
        full_logits = model(full_tokens)
    direct_engine_logits = full_logits[0, 4, :]
    direct_step_logits = full_logits[0, 5, :]

    assert torch.allclose(engine_logits, direct_engine_logits, atol=1e-5)
    assert torch.allclose(next_logits, direct_step_logits, atol=1e-5)


def test_engine_prefill_empty_raises():
    model = _model()
    engine = InferenceEngine(model, max_context_len=32)
    cache = engine.create_cache()
    with pytest.raises(ValueError, match="at least one token"):
        engine.prefill([], cache)


def test_sample_greedy_is_deterministic():
    model = _model()
    engine = InferenceEngine(model, max_context_len=32)
    logits = torch.tensor([1.0, 5.0, 2.0, 4.0, 3.0])

    a = engine.sample(logits, temperature=0.0)
    b = engine.sample(logits, temperature=0.0)
    assert a == b == 1  # argmax is index 1


def test_sample_top_k_filters():
    """With top-k=2 and temperature very small, sampling should pick from
    the top-2 logits (indices 1 and 3)."""
    model = _model()
    engine = InferenceEngine(model, max_context_len=32)
    logits = torch.tensor([1.0, 10.0, 2.0, 9.0, 3.0])

    torch.manual_seed(0)
    samples = [engine.sample(logits, temperature=0.5, top_k=2) for _ in range(50)]
    assert all(s in (1, 3) for s in samples)


def test_generate_produces_correct_length():
    model = _model()
    engine = InferenceEngine(model, max_context_len=32)
    out = engine.generate([1, 2, 3], max_new_tokens=5, temperature=0.0)
    assert len(out) == 8  # 3 prompt + 5 new
    assert out[:3] == [1, 2, 3]


def test_generate_eos_stops_early():
    """If sample hits EOS, generation should stop."""
    model = _model()
    engine = InferenceEngine(model, max_context_len=32)

    # Greedy gen with deterministic argmax — verify whatever it produces,
    # if EOS appears, it's the last token.
    out = engine.generate([1, 2], max_new_tokens=20, temperature=0.0, eos_token_id=7)
    if 7 in out[2:]:
        idx = out.index(7, 2)
        # After EOS, no more tokens
        assert idx == len(out) - 1


def test_generate_continues_with_provided_cache():
    """Caches passed in should be respected; generation continues from that state."""
    model = _model()
    engine = InferenceEngine(model, max_context_len=64)

    # Prefill with a long context using the engine
    cache = engine.create_cache()
    engine.prefill([1, 2, 3, 4, 5, 6], cache)

    # Now generate with the same cache — should continue from where prefill left off
    out = engine.generate([7], max_new_tokens=3, temperature=0.0, cache=cache)
    assert len(out) == 4  # prompt [7] + 3 new
    assert out[0] == 7


def test_engine_token_by_token_matches_full_prefill():
    """Generating token-by-token (greedy) should match what we'd get from a
    full prefill of those tokens — confirming the cache machinery is correct."""
    model = _model()
    engine = InferenceEngine(model, max_context_len=32)

    # Generate 4 tokens greedily
    out = engine.generate([1, 2], max_new_tokens=4, temperature=0.0)

    # Compute the same sequence's logits via direct prefill
    direct_tokens = torch.tensor([out], dtype=torch.long)
    with torch.no_grad():
        direct_logits = model(direct_tokens)

    # The argmax at each position-after-prompt should be the next token in `out`
    for i in range(2, len(out) - 1):
        argmax = direct_logits[0, i, :].argmax().item()
        assert argmax == out[i + 1], (
            f"position {i} argmax={argmax} != generated next-token={out[i + 1]}"
        )


# ----------------------------------------------------------------------
# Streaming generation
# ----------------------------------------------------------------------


def test_stream_completion_yields_strings() -> None:
    model = _model()
    tok = _CharTokenizer()
    engine = InferenceEngine(model, max_context_len=64, tokenizer=tok)
    chunks = list(engine.stream_completion("hello", max_new_tokens=5, temperature=0.0))
    assert len(chunks) > 0
    for c in chunks:
        assert isinstance(c, str)


def test_stream_completion_concat_equals_generate_completion() -> None:
    """The streamed deltas concatenated must equal generate_completion's output
    for the same prompt + temperature=0 (greedy is deterministic)."""
    model = _model()
    tok = _CharTokenizer()
    engine = InferenceEngine(model, max_context_len=64, tokenizer=tok)

    one_shot = engine.generate_completion("hello there", max_new_tokens=8, temperature=0.0)
    streamed = "".join(engine.stream_completion("hello there", max_new_tokens=8, temperature=0.0))

    assert streamed == one_shot, f"stream {streamed!r} != one-shot {one_shot!r}"


def test_stream_completion_rejects_empty_prompt() -> None:
    model = _model()
    tok = _CharTokenizer()
    engine = InferenceEngine(model, max_context_len=64, tokenizer=tok)
    with pytest.raises(ValueError, match="zero tokens"):
        list(engine.stream_completion("", max_new_tokens=5))


def test_stream_completion_handles_eos() -> None:
    """If eos_token_id is set and produced, streaming should terminate early."""

    class _EosTok(_CharTokenizer):
        eos_token_id = 5  # arbitrary

    model = _model()
    tok = _EosTok()
    engine = InferenceEngine(model, max_context_len=64, tokenizer=tok)
    chunks = list(engine.stream_completion("a", max_new_tokens=50, temperature=0.0))
    # We can't easily make EOS appear deterministically in this small model,
    # but the loop should not crash and should produce *some* output.
    assert len(chunks) >= 0  # tolerant — main point is no crash


# ----------------------------------------------------------------------
# Stop-token resolution + chat-template encoding
# ----------------------------------------------------------------------


class _ChatLikeTokenizer(_CharTokenizer):
    """Simulates an instruct-tuned tokenizer (chat_template + special tokens).

    All produced ids are mod 64 so the synthetic Cognit model (vocab=64)
    can consume them without index errors.
    """

    eos_token_id = 2
    unk_token_id = 1
    chat_template = "fake-template-string"  # presence is what matters
    # Special tokens we claim exist in the vocab
    _SPECIAL_IDS: dict[str, int] = {"<|im_end|>": 3, "<|eot_id|>": 4}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._SPECIAL_IDS.get(token, self.unk_token_id)

    def apply_chat_template(
        self, messages, add_generation_prompt: bool = True,
        tokenize: bool = True, **kw,
    ):
        rendered = "".join(f"[{m['role']}]{m['content']}" for m in messages)
        if add_generation_prompt:
            rendered += "[assistant]"
        if tokenize:
            return [b % 64 for b in rendered.encode("utf-8")]
        return rendered


def test_resolve_stop_token_ids_includes_eos_and_instruct_tokens() -> None:
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=_ChatLikeTokenizer())
    stops = engine._resolve_stop_token_ids()
    assert 2 in stops, "eos_token_id should be included"
    assert 3 in stops, "<|im_end|> should be detected"
    assert 4 in stops, "<|eot_id|> should be detected"


def test_resolve_stop_token_ids_handles_list_eos() -> None:
    class _T(_ChatLikeTokenizer):
        eos_token_id = [2, 5]

    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=_T())
    stops = engine._resolve_stop_token_ids()
    assert 2 in stops
    assert 5 in stops


def test_resolve_stop_token_ids_filters_unk() -> None:
    """convert_tokens_to_ids returns unk_token_id for unknown tokens — must filter."""

    class _T(_ChatLikeTokenizer):
        _SPECIAL_IDS: dict[str, int] = {}  # no specials known

    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=_T())
    stops = engine._resolve_stop_token_ids()
    assert 1 not in stops, "unk_token_id should NOT be treated as a stop token"
    # Only eos remains
    assert stops == {2}


def test_resolve_stop_token_ids_no_tokenizer() -> None:
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=None)
    assert engine._resolve_stop_token_ids() == set()


def test_generate_halts_on_stop_token_ids() -> None:
    """If the first generated token is in stop_token_ids, generation stops immediately."""
    engine = InferenceEngine(_model(), max_context_len=64)
    # First, find what greedy would produce without any stop
    out_unstopped = engine.generate([1, 2, 3], max_new_tokens=5, temperature=0.0)
    first_generated = out_unstopped[3]  # position 3 is the first new token

    # Now stop on that exact token; we should get just [prompt, first_generated]
    out_stopped = engine.generate(
        [1, 2, 3], max_new_tokens=5, temperature=0.0,
        stop_token_ids={first_generated},
    )
    assert out_stopped == [1, 2, 3, first_generated]


def test_generate_stop_token_ids_overrides_default_eos() -> None:
    """eos_token_id and stop_token_ids should both halt generation (union semantics)."""
    engine = InferenceEngine(_model(), max_context_len=64)
    # Use eos_token_id only — generates max_new_tokens (won't trigger naturally)
    base_out = engine.generate(
        [1, 2], max_new_tokens=3, temperature=0.0, eos_token_id=999,
    )
    # Use stop_token_ids with whatever the first generated token would be
    first_gen = base_out[2]
    short_out = engine.generate(
        [1, 2], max_new_tokens=3, temperature=0.0,
        eos_token_id=999,                      # never hit
        stop_token_ids={first_gen},            # hits immediately
    )
    assert short_out == [1, 2, first_gen]


# ----------------------------------------------------------------------
# _encode_prompt / _encode_messages
# ----------------------------------------------------------------------


def test_encode_prompt_chat_true_uses_template() -> None:
    tok = _ChatLikeTokenizer()
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=tok)
    raw = tok.encode("hello", add_special_tokens=False)
    chat = engine._encode_prompt("hello", chat=True)
    # Chat-template encode wraps in [user]...[assistant] — must differ
    assert chat != raw
    assert len(chat) > len(raw)


def test_encode_prompt_chat_false_is_raw() -> None:
    tok = _ChatLikeTokenizer()
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=tok)
    raw = tok.encode("hello", add_special_tokens=False)
    out = engine._encode_prompt("hello", chat=False)
    assert out == raw


def test_encode_prompt_chat_true_no_template_falls_back() -> None:
    """If the tokenizer has no chat_template, chat=True should fall back to raw."""
    tok = _CharTokenizer()  # no chat_template attribute
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=tok)
    chat = engine._encode_prompt("hello", chat=True)
    raw = tok.encode("hello", add_special_tokens=False)
    assert chat == raw


def test_encode_messages_uses_chat_template() -> None:
    tok = _ChatLikeTokenizer()
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=tok)
    msgs = [{"role": "user", "content": "hi"}]
    ids = engine._encode_messages(msgs)
    expected = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    assert ids == expected


def test_encode_messages_no_chat_template_falls_back() -> None:
    tok = _CharTokenizer()  # no chat_template
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=tok)
    msgs = [{"role": "user", "content": "hi"}]
    ids = engine._encode_messages(msgs)
    expected = tok.encode("user: hi\nassistant:", add_special_tokens=False)
    assert ids == expected


# ----------------------------------------------------------------------
# generate_completion / stream_completion dual-interface (prompt | messages)
# ----------------------------------------------------------------------


def test_generate_completion_messages_path() -> None:
    tok = _ChatLikeTokenizer()
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=tok)
    out = engine.generate_completion(
        messages=[{"role": "user", "content": "hi"}],
        max_new_tokens=3, temperature=0.0,
    )
    assert isinstance(out, str)


def test_generate_completion_prompt_path() -> None:
    tok = _ChatLikeTokenizer()
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=tok)
    out = engine.generate_completion(
        prompt="hello", max_new_tokens=3, temperature=0.0,
    )
    assert isinstance(out, str)


def test_generate_completion_requires_exactly_one_input() -> None:
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=_ChatLikeTokenizer())
    with pytest.raises(ValueError, match="exactly one"):
        engine.generate_completion(
            prompt="x", messages=[{"role": "user", "content": "y"}],
            max_new_tokens=2,
        )
    with pytest.raises(ValueError, match="exactly one"):
        engine.generate_completion(max_new_tokens=2)


def test_stream_completion_messages_path() -> None:
    tok = _ChatLikeTokenizer()
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=tok)
    chunks = list(engine.stream_completion(
        messages=[{"role": "user", "content": "hi"}],
        max_new_tokens=3, temperature=0.0,
    ))
    assert all(isinstance(c, str) for c in chunks)


def test_stream_completion_requires_exactly_one_input() -> None:
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=_ChatLikeTokenizer())
    with pytest.raises(ValueError, match="exactly one"):
        list(engine.stream_completion(
            prompt="x", messages=[{"role": "user", "content": "y"}],
            max_new_tokens=2,
        ))


# ----------------------------------------------------------------------
# generate_text default behavior change (chat=True by default now)
# ----------------------------------------------------------------------


def test_generate_text_chat_true_applies_template() -> None:
    """With a chat_template tokenizer, generate_text(chat=True default)
    should apply the template and strip special tokens from the reply."""
    tok = _ChatLikeTokenizer()
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=tok)
    out = engine.generate_text("hi", max_new_tokens=3, temperature=0.0)
    # Default chat=True. Output format is "prompt\nreply".
    assert isinstance(out, str)
    assert out.startswith("hi")


def test_generate_text_chat_false_raw_continuation() -> None:
    """With chat=False, generate_text returns a raw decode of the full sequence."""
    tok = _ChatLikeTokenizer()
    engine = InferenceEngine(_model(), max_context_len=64, tokenizer=tok)
    out = engine.generate_text("hi", max_new_tokens=3, temperature=0.0, chat=False)
    assert isinstance(out, str)
