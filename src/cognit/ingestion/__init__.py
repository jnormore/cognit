"""Ingestion: gather data for cognit's online learning loop.

Two sources, both feeding ``cognit.training.OnlineFineTuner``:

- ``conversation``: capture turns from interactive sessions, mark
  training-worthy ones, train between sessions.
- ``corpus``: pull documents from a qmd-managed collection (notes,
  docs, wiki) and train on each chunk. Hash-tracked so unchanged
  documents don't re-ingest.

Both ingestion paths converge on the same LoRA-based learning mechanism.
"""
from cognit.ingestion.conversation import ConversationCapture, Turn
from cognit.ingestion.corpus import (
    Chunk,
    Chunker,
    QmdCollectionMissing,
    QmdCorpusIngester,
    QmdNotInstalled,
    SimpleChunker,
)

__all__ = [
    "Chunk",
    "Chunker",
    "ConversationCapture",
    "QmdCollectionMissing",
    "QmdCorpusIngester",
    "QmdNotInstalled",
    "SimpleChunker",
    "Turn",
]
