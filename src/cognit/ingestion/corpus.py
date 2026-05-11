"""Corpus ingestion via qmd.

The static-corpus counterpart to ``conversation.py``. Where conversation
capture pulls training data from live sessions, ``QmdCorpusIngester``
pulls it from a qmd-managed collection of documents — typically a notes
directory, a personal wiki, a docs tree.

We delegate discovery and content fetching to the ``qmd`` CLI:

- ``qmd collection add <path> --name <n>``: index the directory.
- ``qmd ls <name>``: enumerate indexed documents.
- ``qmd get <uri>``: fetch a document's content.

Why qmd as the backend rather than a hand-rolled file walker:

- qmd is a real piece of software, not a toy. It handles markdown
  edge cases (frontmatter, code fences) and gives us a stable URI
  scheme (``qmd://collection/path``) we can index against.
- Reusing qmd's collection state means cognit's ingestion is
  consistent with whatever the user's agentic tooling already does
  with qmd (search, retrieval, MCP).
- The same data, indexed once, is available for both "engrain via
  LoRA training" and "retrieve at prompt time" — two complementary
  uses of a single source of truth.

qmd is markdown-focused (``**/*.md`` by default). That's the right scope
for the "personal knowledge base" use case. Code-aware ingestion would
need a different backend; not a goal of this module.

State tracking: SHA-256 of fetched content per URI, persisted to a JSON
file. ``ingest_once`` skips documents whose content hash hasn't changed
since last ingestion — so re-running over a stable corpus is a no-op.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


# ----------------------------------------------------------------------
# Chunking
# ----------------------------------------------------------------------


@dataclass
class Chunk:
    """One trainable chunk extracted from a qmd document."""

    uri: str          # e.g. "qmd://notes/glorpfish.md"
    chunk_idx: int    # 0-based index within the source document
    text: str


class Chunker(Protocol):
    def chunk(self, uri: str, text: str) -> list[Chunk]: ...


class SimpleChunker:
    """Token-window chunker with overlap.

    Tokenizes once per document, then slides a window of
    ``chunk_size_tokens`` forward by ``chunk_size_tokens - overlap_tokens``
    per step, decoding each window back to text.
    """

    def __init__(self, tokenizer, chunk_size_tokens: int = 512, overlap_tokens: int = 64):
        if chunk_size_tokens <= overlap_tokens:
            raise ValueError(
                f"chunk_size_tokens ({chunk_size_tokens}) must be greater than "
                f"overlap_tokens ({overlap_tokens})"
            )
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size_tokens
        self.overlap = overlap_tokens

    def chunk(self, uri: str, text: str) -> list[Chunk]:
        if not text.strip():
            return []
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 2:
            return []

        step = self.chunk_size - self.overlap
        chunks: list[Chunk] = []
        idx = 0
        chunk_i = 0
        while idx < len(ids):
            window = ids[idx : idx + self.chunk_size]
            if len(window) < 2:
                break
            decoded = self.tokenizer.decode(window)
            chunks.append(Chunk(uri=uri, chunk_idx=chunk_i, text=decoded))
            chunk_i += 1
            if idx + self.chunk_size >= len(ids):
                break
            idx += step
        return chunks


# ----------------------------------------------------------------------
# State persistence
# ----------------------------------------------------------------------


@dataclass
class IngestState:
    """URI → content-sha256 mapping. Used to skip unchanged docs."""

    files: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "IngestState":
        if not path.exists():
            return cls()
        with open(path) as f:
            data = json.load(f)
        return cls(files=dict(data.get("files", {})))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w") as f:
            json.dump({"files": self.files}, f, indent=2)
        tmp.replace(path)


# ----------------------------------------------------------------------
# qmd-backed ingester
# ----------------------------------------------------------------------


# qmd ls output line: "<size>  <date>  qmd://<collection>/<path>"
_QMD_URI_RE = re.compile(r"qmd://[^/\s]+/\S+")


class QmdNotInstalled(RuntimeError):
    """``qmd`` binary not found on PATH."""


class QmdCollectionMissing(RuntimeError):
    """A qmd collection with the given name does not exist."""


class QmdCorpusIngester:
    """Ingest a qmd collection into an ``OnlineFineTuner``.

    Workflow:

    1. Construct with a collection name and a tuner.
    2. ``ingest_once()`` enumerates all docs in the collection, fetches
       each via ``qmd get``, chunks, and trains.
    3. Unchanged docs (by content hash) are skipped on subsequent calls.

    The qmd collection must already exist. Use ``ensure_collection``
    (classmethod) for a one-shot setup helper if you don't want to call
    ``qmd collection add`` yourself.
    """

    def __init__(
        self,
        collection: str,
        tuner,
        state_path: str | Path,
        chunker: Chunker | None = None,
        qmd_bin: str = "qmd",
    ):
        self.collection = collection
        self.tuner = tuner
        self.state_path = Path(state_path)
        self.state = IngestState.load(self.state_path)
        self.chunker = chunker or SimpleChunker(self.tuner.tokenizer)
        self.qmd_bin = qmd_bin
        self._check_qmd()
        self._check_collection()

    # ------------------------------------------------------------------
    # qmd CLI integration
    # ------------------------------------------------------------------

    def _check_qmd(self) -> None:
        if shutil.which(self.qmd_bin) is None:
            raise QmdNotInstalled(
                f"`{self.qmd_bin}` not found on PATH — install with "
                f"`bun install -g @tobilu/qmd` or `npm install -g @tobilu/qmd`"
            )

    def _check_collection(self) -> None:
        proc = subprocess.run(
            [self.qmd_bin, "ls", self.collection],
            capture_output=True, text=True,
        )
        # qmd uses exit 0 even on error; sniff stderr / stdout for the marker.
        combined = (proc.stdout + proc.stderr)
        if "Collection not found" in combined:
            raise QmdCollectionMissing(
                f"qmd collection {self.collection!r} not found; create it with "
                f"`qmd collection add <path> --name {self.collection}`"
            )

    @classmethod
    def ensure_collection(
        cls,
        collection: str,
        source_path: str | Path,
        qmd_bin: str = "qmd",
    ) -> None:
        """Create the collection if it doesn't exist; otherwise re-index it.

        Idempotent. ``qmd collection add`` errors if the collection
        already exists, so on that case we fall through to ``qmd update``
        which re-walks the source and refreshes the index.
        """
        if shutil.which(qmd_bin) is None:
            raise QmdNotInstalled(f"`{qmd_bin}` not found on PATH")
        # Check existence first via `qmd ls <name>` — exit codes aren't
        # reliable but the stderr marker is.
        ls = subprocess.run(
            [qmd_bin, "ls", collection],
            capture_output=True, text=True,
        )
        exists = "Collection not found" not in (ls.stdout + ls.stderr)

        if not exists:
            proc = subprocess.run(
                [qmd_bin, "collection", "add",
                 str(Path(source_path).resolve()),
                 "--name", collection],
                capture_output=True, text=True,
            )
            if "Indexed:" not in (proc.stdout + proc.stderr):
                raise RuntimeError(
                    f"qmd collection add failed: {proc.stdout}\n{proc.stderr}"
                )
        else:
            proc = subprocess.run(
                [qmd_bin, "update", collection],
                capture_output=True, text=True,
            )
            # qmd update reports per-collection lines; we don't strictly
            # need to validate output here — failures surface on the next
            # ls / get call.
            if proc.returncode != 0:
                raise RuntimeError(
                    f"qmd update {collection} failed: {proc.stderr}"
                )

    def list_uris(self) -> list[str]:
        """Return all qmd:// URIs in the collection."""
        proc = subprocess.run(
            [self.qmd_bin, "ls", self.collection],
            capture_output=True, text=True,
        )
        uris: list[str] = []
        for line in proc.stdout.splitlines():
            m = _QMD_URI_RE.search(line)
            if m:
                uris.append(m.group(0))
        return uris

    def get_content(self, uri: str) -> str:
        """Fetch a document's text content via ``qmd get``."""
        proc = subprocess.run(
            [self.qmd_bin, "get", uri],
            capture_output=True, text=True,
        )
        if proc.returncode != 0 or "not found" in proc.stderr.lower():
            raise RuntimeError(f"qmd get {uri} failed: {proc.stderr.strip()}")
        return proc.stdout

    # ------------------------------------------------------------------
    # Ingestion pipeline
    # ------------------------------------------------------------------

    @staticmethod
    def _hash_content(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def pending(self) -> list[tuple[str, str]]:
        """``(uri, content)`` pairs for docs whose content is new or changed."""
        result = []
        for uri in self.list_uris():
            content = self.get_content(uri)
            cur = self._hash_content(content)
            if self.state.files.get(uri) != cur:
                result.append((uri, content))
        return result

    def ingest_once(
        self,
        n_steps_per_chunk: int = 1,
        max_chunks: int | None = None,
    ) -> dict:
        """Ingest all new/changed docs. Returns aggregate metrics."""
        pending = self.pending()
        if not pending:
            return {
                "docs": 0, "chunks": 0, "loss_first": 0.0, "loss_last": 0.0,
            }

        total_chunks = 0
        first_loss: float | None = None
        last_loss: float = 0.0
        budget_exhausted = False

        for uri, content in pending:
            chunks = self.chunker.chunk(uri, content)
            if not chunks:
                # Record hash so an unchunkable doc isn't retried forever.
                self.state.files[uri] = self._hash_content(content)
                self.state.save(self.state_path)
                continue

            for c in chunks:
                if max_chunks is not None and total_chunks >= max_chunks:
                    budget_exhausted = True
                    break
                metrics = self.tuner.train_on_text(c.text, n_steps=n_steps_per_chunk)
                last_loss = metrics["loss"]
                if first_loss is None:
                    first_loss = last_loss
                total_chunks += 1

            if budget_exhausted:
                # Don't mark this doc complete — next call will retry from
                # the top. We could be smarter (resume mid-doc) but this
                # is a v1 tradeoff for simplicity.
                self.state.save(self.state_path)
                break

            self.state.files[uri] = self._hash_content(content)
            self.state.save(self.state_path)

        return {
            "docs": len([u for u, _ in pending if u in self.state.files]),
            "chunks": total_chunks,
            "loss_first": first_loss if first_loss is not None else 0.0,
            "loss_last": last_loss,
        }

    def status(self) -> dict:
        """Snapshot of current ingestion state."""
        all_uris = self.list_uris()
        pending_count = sum(
            1 for u in all_uris
            if self.state.files.get(u) != self._hash_content(self.get_content(u))
        )
        return {
            "collection": self.collection,
            "indexed_docs": len(all_uris),
            "ingested_docs": len(self.state.files),
            "pending_docs": pending_count,
        }

    def reset(self) -> None:
        """Forget all ingested-doc records — next call re-ingests everything."""
        self.state = IngestState()
        if self.state_path.exists():
            self.state_path.unlink()
