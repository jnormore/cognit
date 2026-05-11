"""Tests for TinyStories dataloader.

Packer logic is tested in isolation (no network). The integration test that
hits HuggingFace is opt-in via RUN_INTEGRATION_TESTS=1.
"""
import os

import pytest
import torch

from cognit.data.tinystories import FixedLengthPacker


def test_packer_yields_fixed_length_chunks():
    packer = FixedLengthPacker(seq_len=4, sep_token_id=99)
    source = [[1, 2, 3], [4, 5, 6, 7], [8, 9]]
    chunks = list(packer.pack(iter(source)))
    # Concatenated with sep: [1,2,3,99, 4,5,6,7,99, 8,9,99]  -> 12 tokens
    # chunk_len = 5; non-overlapping -> [1,2,3,99,4], [5,6,7,99,8]; remaining [9,99]
    assert chunks == [[1, 2, 3, 99, 4], [5, 6, 7, 99, 8]]


def test_packer_no_partial_chunk():
    packer = FixedLengthPacker(seq_len=4, sep_token_id=99)
    source = [[1, 2]]  # 2 + sep = 3 tokens; not enough for one 5-token chunk
    chunks = list(packer.pack(iter(source)))
    assert chunks == []


def test_packer_exact_boundary():
    packer = FixedLengthPacker(seq_len=2, sep_token_id=0)
    source = [[1, 2, 3, 4, 5]]
    chunks = list(packer.pack(iter(source)))
    # Stream + sep: [1,2,3,4,5,0]; chunk_len=3 -> [1,2,3], [4,5,0]
    assert chunks == [[1, 2, 3], [4, 5, 0]]


@pytest.mark.skipif(
    os.environ.get("RUN_INTEGRATION_TESTS") != "1",
    reason="downloads from HuggingFace; opt in with RUN_INTEGRATION_TESTS=1",
)
def test_tinystories_dataset_streams_chunks():
    from cognit.data.tinystories import TinyStoriesConfig, TinyStoriesDataset

    cfg = TinyStoriesConfig(seq_len=64, split="validation", streaming=True)
    dataset = TinyStoriesDataset(cfg)

    chunks = []
    for i, chunk in enumerate(dataset):
        chunks.append(chunk)
        if i >= 2:
            break

    assert len(chunks) == 3
    for chunk in chunks:
        assert chunk.shape == (cfg.seq_len + 1,)
        assert chunk.dtype == torch.long
        assert (chunk >= 0).all() and (chunk < dataset.vocab_size).all()


@pytest.mark.skipif(
    os.environ.get("RUN_INTEGRATION_TESTS") != "1",
    reason="downloads from HuggingFace; opt in with RUN_INTEGRATION_TESTS=1",
)
def test_tinystories_dataloader_batches():
    from cognit.data.tinystories import TinyStoriesConfig, make_dataloader

    cfg = TinyStoriesConfig(seq_len=64, split="validation", streaming=True)
    loader = make_dataloader(cfg, batch_size=4, num_workers=0)

    for batch in loader:
        assert batch.shape == (4, cfg.seq_len + 1)
        assert batch.dtype == torch.long
        break
