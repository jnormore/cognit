"""Tests for cognit.ingestion.corpus.QmdCorpusIngester.

These tests shell out to the real ``qmd`` binary. They're skipped if qmd
isn't installed. Each test creates a uniquely-named qmd collection and
cleans it up in a teardown so we don't pollute the user's qmd state.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import pytest
import torch

from cognit.ingestion import (
    QmdCollectionMissing,
    QmdCorpusIngester,
    QmdNotInstalled,
    SimpleChunker,
)
from cognit.model.hybrid import Cognit, CognitConfig
from cognit.training import FineTuneConfig, OnlineFineTuner


_QMD_PRESENT = shutil.which("qmd") is not None
needs_qmd = pytest.mark.skipif(not _QMD_PRESENT, reason="qmd CLI not installed")


def _tiny_model() -> Cognit:
    cfg = CognitConfig(
        vocab_size=64, d_model=32, n_layers=4, attn_every=4,
        mamba_d_state=8, mamba_d_conv=3, mamba_expand=2,
        attn_n_heads=4, attn_mlp_ratio=2.0,
    )
    torch.manual_seed(0)
    return Cognit(cfg)


class _CharTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 64 for b in text.encode("utf-8")]

    def decode(self, ids) -> str:
        return "".join(chr(int(i)) for i in ids)


@pytest.fixture
def qmd_collection():
    """Create a uniquely-named qmd collection over a temp dir; clean it up.

    Yields (collection_name, source_path, state_path).
    """
    if not _QMD_PRESENT:
        pytest.skip("qmd not installed")
    name = f"cognit_test_{uuid.uuid4().hex[:8]}"
    src = Path(tempfile.mkdtemp(prefix=f"cognit-corpus-{name}-"))
    state_dir = Path(tempfile.mkdtemp(prefix=f"cognit-state-{name}-"))
    state_path = state_dir / "ingest_state.json"
    try:
        yield name, src, state_path
    finally:
        subprocess.run(["qmd", "collection", "remove", name],
                       capture_output=True, text=True)
        shutil.rmtree(src, ignore_errors=True)
        shutil.rmtree(state_dir, ignore_errors=True)


# ----------------------------------------------------------------------
# SimpleChunker — no qmd needed
# ----------------------------------------------------------------------


def test_chunker_overlaps() -> None:
    tok = _CharTokenizer()
    c = SimpleChunker(tok, chunk_size_tokens=20, overlap_tokens=5)
    text = "a" * 200  # ~200 tokens
    chunks = c.chunk("qmd://test/x.md", text)
    assert len(chunks) > 1
    # Each chunk should be at most chunk_size in decoded length
    for ch in chunks:
        assert len(ch.text) <= 20


def test_chunker_handles_short_text() -> None:
    tok = _CharTokenizer()
    c = SimpleChunker(tok, chunk_size_tokens=512, overlap_tokens=64)
    assert c.chunk("qmd://t/x.md", "") == []
    assert c.chunk("qmd://t/x.md", "x") == []


def test_chunker_rejects_invalid_overlap() -> None:
    tok = _CharTokenizer()
    with pytest.raises(ValueError, match="overlap_tokens"):
        SimpleChunker(tok, chunk_size_tokens=64, overlap_tokens=64)


# ----------------------------------------------------------------------
# qmd-less error paths
# ----------------------------------------------------------------------


def test_ingester_raises_when_qmd_missing() -> None:
    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok)
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(QmdNotInstalled):
            QmdCorpusIngester(
                collection="anything",
                tuner=tuner,
                state_path=Path(td) / "state.json",
                qmd_bin="definitely-not-a-real-binary-zzz",
            )


@needs_qmd
def test_ingester_raises_for_missing_collection() -> None:
    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok)
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(QmdCollectionMissing):
            QmdCorpusIngester(
                collection=f"definitely-missing-{uuid.uuid4().hex[:6]}",
                tuner=tuner,
                state_path=Path(td) / "state.json",
            )


# ----------------------------------------------------------------------
# End-to-end with real qmd
# ----------------------------------------------------------------------


@needs_qmd
def test_list_and_get(qmd_collection) -> None:
    name, src, state_path = qmd_collection
    (src / "a.md").write_text("# Document A\n\nThe first note.")
    (src / "b.md").write_text("# Document B\n\nThe second note.")
    QmdCorpusIngester.ensure_collection(name, src)

    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok)
    ing = QmdCorpusIngester(name, tuner, state_path)

    uris = ing.list_uris()
    assert len(uris) == 2
    assert all(u.startswith(f"qmd://{name}/") for u in uris)

    for uri in uris:
        content = ing.get_content(uri)
        assert "Document" in content


@needs_qmd
def test_ingest_once_trains_and_records_hashes(qmd_collection) -> None:
    name, src, state_path = qmd_collection
    (src / "note1.md").write_text(
        "# Glorpfish\n\nThe Glorpfish lives in the purple caves of Mooncliff."
    )
    (src / "note2.md").write_text(
        "# Mantleland\n\nMantleland is a small country. Its capital is Caldwell."
    )
    QmdCorpusIngester.ensure_collection(name, src)

    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(
        model, tok,
        FineTuneConfig(learning_rate=1e-2, max_seq_len=256,
                       lora=None),
    )
    ing = QmdCorpusIngester(
        name, tuner, state_path,
        chunker=SimpleChunker(tok, chunk_size_tokens=64, overlap_tokens=8),
    )

    # Snapshot adapter params before ingestion
    before = [p.detach().clone() for p in tuner.adapter.parameters()]

    result = ing.ingest_once(n_steps_per_chunk=1)
    assert result["chunks"] > 0
    assert result["loss_first"] > 0

    # Adapter params should have changed
    after = [p.detach().clone() for p in tuner.adapter.parameters()]
    any_changed = any((a - b).abs().max().item() > 0 for a, b in zip(before, after))
    assert any_changed, "no adapter param changed after ingest_once"

    # Both docs should be recorded
    assert len(ing.state.files) == 2
    # State persisted to disk
    assert state_path.exists()


@needs_qmd
def test_reingest_unchanged_corpus_is_noop(qmd_collection) -> None:
    name, src, state_path = qmd_collection
    (src / "note.md").write_text("# X\n\nSome content here.")
    QmdCorpusIngester.ensure_collection(name, src)

    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok)
    ing = QmdCorpusIngester(
        name, tuner, state_path,
        chunker=SimpleChunker(tok, chunk_size_tokens=32, overlap_tokens=4),
    )

    first = ing.ingest_once()
    assert first["chunks"] > 0

    # Second call: nothing changed → no training
    second = ing.ingest_once()
    assert second["chunks"] == 0
    assert second["docs"] == 0


@needs_qmd
def test_changed_doc_reingests(qmd_collection) -> None:
    name, src, state_path = qmd_collection
    target = src / "evolving.md"
    target.write_text("# V1\n\nOriginal content.")
    QmdCorpusIngester.ensure_collection(name, src)

    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok)
    ing = QmdCorpusIngester(
        name, tuner, state_path,
        chunker=SimpleChunker(tok, chunk_size_tokens=32, overlap_tokens=4),
    )

    ing.ingest_once()
    n_after_first = ing.state.files[f"qmd://{name}/evolving.md"]

    # Edit the file, re-index qmd's collection, ingest again
    time.sleep(0.01)  # ensure mtime tick
    target.write_text("# V2\n\nDIFFERENT content entirely now.")
    QmdCorpusIngester.ensure_collection(name, src)

    second = ing.ingest_once()
    assert second["chunks"] > 0, "expected re-ingestion after content change"
    n_after_second = ing.state.files[f"qmd://{name}/evolving.md"]
    assert n_after_first != n_after_second, "hash should differ after content change"


@needs_qmd
def test_max_chunks_budget_caps_work(qmd_collection) -> None:
    """When max_chunks is reached, the in-progress doc is NOT marked complete."""
    name, src, state_path = qmd_collection
    # Long doc so multiple chunks
    long_text = "# Long\n\n" + ("paragraph paragraph paragraph paragraph. " * 200)
    (src / "long.md").write_text(long_text)
    (src / "short.md").write_text("# Short\n\nbrief.")
    QmdCorpusIngester.ensure_collection(name, src)

    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok)
    ing = QmdCorpusIngester(
        name, tuner, state_path,
        chunker=SimpleChunker(tok, chunk_size_tokens=32, overlap_tokens=4),
    )

    result = ing.ingest_once(max_chunks=2)
    assert result["chunks"] == 2
    # The aborted doc should NOT be in state (will be retried)
    assert len(ing.state.files) < 2  # at most one doc fully done

    # Run again with no cap — should still have work to do
    result2 = ing.ingest_once()
    assert result2["chunks"] > 0
    assert len(ing.state.files) == 2  # now both done


@needs_qmd
def test_reset_clears_state(qmd_collection) -> None:
    name, src, state_path = qmd_collection
    (src / "x.md").write_text("# X\n\ncontent")
    QmdCorpusIngester.ensure_collection(name, src)

    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok)
    ing = QmdCorpusIngester(name, tuner, state_path)

    ing.ingest_once()
    assert len(ing.state.files) > 0
    assert state_path.exists()

    ing.reset()
    assert ing.state.files == {}
    assert not state_path.exists()
