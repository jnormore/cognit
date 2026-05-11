"""Tests for session persistence."""
import pytest
import torch

from cognit import Cognit, CognitConfig
from cognit.inference import InferenceEngine
from cognit.session import Session, SessionStore


def _engine(tmp_path) -> tuple[Cognit, InferenceEngine, SessionStore]:
    cfg = CognitConfig(vocab_size=64, d_model=32, n_layers=4, attn_n_heads=4, attn_every=2)
    model = Cognit(cfg).eval()
    engine = InferenceEngine(model, max_context_len=64)
    store = SessionStore(tmp_path / "sessions")
    return model, engine, store


def test_store_save_creates_file(tmp_path):
    _, engine, store = _engine(tmp_path)
    cache = engine.create_cache()
    path = store.save("my-ns", cache)
    assert path.exists()
    assert store.has("my-ns")


def test_store_load_returns_false_for_missing(tmp_path):
    _, engine, store = _engine(tmp_path)
    cache = engine.create_cache()
    loaded = store.load("nonexistent", cache)
    assert loaded is False


def test_store_save_then_load_roundtrips_mamba_state(tmp_path):
    _, engine, store = _engine(tmp_path)
    cache = engine.create_cache()

    # Run prefill so Mamba state is non-trivial
    engine.prefill([1, 2, 3, 4, 5], cache)

    # Snapshot the SSM states
    from cognit.inference.state import MambaCache
    snapshots = []
    for lc in cache.layers:
        if isinstance(lc, MambaCache):
            snapshots.append((lc.ssm_state.clone(), lc.conv_buf.clone()))

    # Save then load into a fresh cache
    store.save("test-ns", cache)
    fresh = engine.create_cache()
    assert store.load("test-ns", fresh) is True

    # Compare: fresh cache's Mamba states should match snapshots
    snap_idx = 0
    for lc in fresh.layers:
        if isinstance(lc, MambaCache):
            ssm, conv = snapshots[snap_idx]
            assert torch.equal(lc.ssm_state, ssm)
            assert torch.equal(lc.conv_buf, conv)
            snap_idx += 1


def test_store_kvcache_not_persisted(tmp_path):
    """KV caches are intentionally not persisted (regenerable from context)."""
    _, engine, store = _engine(tmp_path)
    cache = engine.create_cache()

    # Populate KV caches
    engine.prefill([1, 2, 3, 4, 5], cache)
    from cognit.inference.state import KVCache
    populated_kv_lens = [lc.length for lc in cache.layers if isinstance(lc, KVCache)]
    assert all(L > 0 for L in populated_kv_lens), "KV caches should be populated"

    # Save and load into fresh cache
    store.save("test-ns", cache)
    fresh = engine.create_cache()
    store.load("test-ns", fresh)

    # KV caches in fresh should still be empty (length 0)
    fresh_kv_lens = [lc.length for lc in fresh.layers if isinstance(lc, KVCache)]
    assert all(L == 0 for L in fresh_kv_lens), "KV caches should not be loaded"


def test_store_invalid_namespace_raises(tmp_path):
    _, engine, store = _engine(tmp_path)
    cache = engine.create_cache()
    with pytest.raises(ValueError):
        store.save("", cache)
    with pytest.raises(ValueError):
        store.save("bad/namespace", cache)


def test_store_delete_removes_file(tmp_path):
    _, engine, store = _engine(tmp_path)
    cache = engine.create_cache()
    store.save("doomed", cache)
    assert store.has("doomed")

    deleted = store.delete("doomed")
    assert deleted is True
    assert not store.has("doomed")

    # Delete on missing returns False
    assert store.delete("doomed") is False


def test_store_list_namespaces(tmp_path):
    _, engine, store = _engine(tmp_path)
    cache = engine.create_cache()
    store.save("alpha", cache)
    store.save("beta", cache)
    store.save("gamma", cache)
    assert store.list_namespaces() == ["alpha", "beta", "gamma"]


def test_session_lifecycle(tmp_path):
    """Open a session, do work, close it. State should persist."""
    _, engine, store = _engine(tmp_path)

    with Session(engine, store, namespace="lifecycle") as s:
        out = s.generate([1, 2, 3], max_new_tokens=4, temperature=0.0)
    assert len(out) == 7  # 3 prompt + 4 generated
    assert store.has("lifecycle")


def test_session_state_persists_across_open_close(tmp_path):
    """The defining test: SSM state from session 1 influences session 2.

    Compares the LOGITS produced by ``engine.prefill([7], ...)`` between:
    - A session that previously processed [1..6] (state loaded from disk)
    - A fresh session with no prior state

    The logits MUST differ — if they match, the cache isn't being persisted
    or loaded. (We compare logits, not argmax tokens, because at random init
    a tiny model often saturates to the same argmax regardless of context.)
    """
    _, engine, store = _engine(tmp_path)

    # Session 1: prefill context, save on exit
    with Session(engine, store, namespace="persist-test") as s:
        engine.prefill([1, 2, 3, 4, 5, 6], s.cache)
    assert store.has("persist-test")

    # Session 2: open same namespace; logits for token 7 should reflect priors
    with Session(engine, store, namespace="persist-test") as s2:
        logits_continued = engine.prefill([7], s2.cache)

    # Fresh namespace: same prefill but no prior state
    with Session(engine, store, namespace="fresh-no-prior") as s_fresh:
        logits_fresh = engine.prefill([7], s_fresh.cache)

    diff = (logits_continued - logits_fresh).abs().max().item()
    assert diff > 1e-4, (
        f"logits should differ between sessions with/without prior state; "
        f"max diff: {diff}. If 0, SSM state isn't being persisted/loaded."
    )


def test_session_checkpoint_without_closing(tmp_path):
    _, engine, store = _engine(tmp_path)
    with Session(engine, store, namespace="ckpt-test") as s:
        s.generate([1, 2, 3], max_new_tokens=0, temperature=0.0)
        s.checkpoint()
        # Saved state should be on disk now
        assert store.has("ckpt-test")
        # Continue using session
        s.generate([4, 5], max_new_tokens=0, temperature=0.0)


def test_session_generate_outside_context_raises(tmp_path):
    _, engine, store = _engine(tmp_path)
    s = Session(engine, store, namespace="never-opened")
    with pytest.raises(RuntimeError, match="not active"):
        s.generate([1, 2], max_new_tokens=1)
