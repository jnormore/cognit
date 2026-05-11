import torch

from cognit import Cognit, CognitConfig
from cognit.data.copy_task import (
    CopyTaskConfig,
    CopyTaskDataset,
    evaluate_copy_accuracy,
)


def test_sequence_layout():
    cfg = CopyTaskConfig(n_markers=4, n_fillers=8, lag=10, seed=0)
    dataset = CopyTaskDataset(cfg)
    seq = next(iter(dataset))
    assert seq.shape == (cfg.seq_len,)
    assert seq.shape == (14,)  # 4 + lag

    # BOS at position 0
    assert seq[0].item() == cfg.bos_id
    # Marker (in [1, 1+n_markers))
    marker_lo, marker_hi = cfg.marker_id_range
    assert marker_lo <= seq[1].item() < marker_hi
    # Fillers in correct range
    filler_lo, filler_hi = cfg.filler_id_range
    for i in range(2, 2 + cfg.lag):
        assert filler_lo <= seq[i].item() < filler_hi
    # RECALL signal
    assert seq[2 + cfg.lag].item() == cfg.recall_id
    # Target == marker
    assert seq[3 + cfg.lag].item() == seq[1].item()


def test_vocab_size_consistency():
    cfg = CopyTaskConfig(n_markers=4, n_fillers=8)
    assert cfg.vocab_size == 1 + 4 + 1 + 8  # BOS, markers, RECALL, fillers
    seq = next(iter(CopyTaskDataset(cfg)))
    assert (seq < cfg.vocab_size).all()


def test_dataset_yields_distinct_markers_over_many_samples():
    cfg = CopyTaskConfig(n_markers=4, n_fillers=8, lag=5, seed=42)
    dataset = CopyTaskDataset(cfg)
    it = iter(dataset)
    markers = [next(it)[1].item() for _ in range(50)]
    distinct = set(markers)
    # With n_markers=4 over 50 samples, all 4 should show up
    assert len(distinct) == 4


def test_evaluate_accuracy_random_model_near_chance():
    """Untrained model should be at vocab-uniform chance level."""
    cfg = CopyTaskConfig(n_markers=4, n_fillers=8, lag=10)
    model_cfg = CognitConfig(
        vocab_size=cfg.vocab_size,
        d_model=32,
        n_layers=2,
        attn_n_heads=4,
        attn_every=2,
    )
    model = Cognit(model_cfg)

    result = evaluate_copy_accuracy(model, cfg, n_examples=128, device="cpu")
    # Untrained should be roughly uniform over vocab (~1/14 ≈ 7%) or possibly
    # collapse to a single token. Accept anything below 1/n_markers (= 25%)
    # plus generous slack.
    assert result["accuracy"] < 0.5, f"untrained accuracy {result['accuracy']} too high"


def test_evaluate_accuracy_perfect_model():
    """A model that always predicts the input at position 1 should hit 100%.

    Verify the eval harness scores correctly by hand-crafting a model that
    cheats: it predicts the token at position 1 of its input as the next token
    (which is exactly the marker we expect).
    """
    cfg = CopyTaskConfig(n_markers=4, n_fillers=8, lag=10)

    class CheatModel(torch.nn.Module):
        def forward(self, tokens):
            # tokens: (B, L). For every position, output logits that argmax to
            # the token at position 1 (the marker).
            b, l = tokens.shape
            # vocab size from outer context
            v = cfg.vocab_size
            logits = torch.zeros(b, l, v)
            target = tokens[:, 1].unsqueeze(-1).unsqueeze(-1)  # (B, 1, 1)
            logits.scatter_(2, target.expand(b, l, 1), 100.0)
            return logits

    model = CheatModel()
    result = evaluate_copy_accuracy(model, cfg, n_examples=64, device="cpu")
    assert result["accuracy"] == 1.0
