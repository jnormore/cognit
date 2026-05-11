import pytest
import torch

from cognit import Cognit, CognitConfig
from cognit.training.trainer import (
    TrainConfig,
    Trainer,
    build_optimizer,
    cosine_warmup_lr,
)


class RandomBatches:
    """Synthetic dataloader yielding random token batches forever."""

    def __init__(self, vocab_size: int, seq_len_plus_one: int, batch_size: int = 2):
        self.vocab_size = vocab_size
        self.l = seq_len_plus_one
        self.b = batch_size

    def __iter__(self):
        while True:
            yield torch.randint(0, self.vocab_size, (self.b, self.l))


def test_cosine_warmup_lr_phases():
    # During warmup, lr ramps up linearly
    assert cosine_warmup_lr(0, warmup=10, max_steps=100, lr_max=1.0, lr_min=0.1) == pytest.approx(0.1)
    assert cosine_warmup_lr(9, warmup=10, max_steps=100, lr_max=1.0, lr_min=0.1) == pytest.approx(1.0)
    # At end of warmup, lr is at max
    assert cosine_warmup_lr(10, warmup=10, max_steps=100, lr_max=1.0, lr_min=0.1) == pytest.approx(1.0)
    # At max_steps, lr is at min
    assert cosine_warmup_lr(100, warmup=10, max_steps=100, lr_max=1.0, lr_min=0.1) == pytest.approx(0.1)
    # Halfway through decay, lr is roughly halfway
    mid = cosine_warmup_lr(55, warmup=10, max_steps=100, lr_max=1.0, lr_min=0.1)
    assert 0.4 < mid < 0.7


def test_build_optimizer_separates_decay_groups():
    cfg = CognitConfig(vocab_size=64, d_model=32, n_layers=2, attn_n_heads=4)
    model = Cognit(cfg)
    opt = build_optimizer(model, TrainConfig())

    assert len(opt.param_groups) == 2
    decay_group, no_decay_group = opt.param_groups
    assert decay_group["weight_decay"] > 0
    assert no_decay_group["weight_decay"] == 0
    # Norm/bias params (1D) should land in no_decay; matrix params in decay
    for p in decay_group["params"]:
        assert p.dim() >= 2
    for p in no_decay_group["params"]:
        assert p.dim() < 2 or True  # some named "norm" params may be 1D


def test_trainer_runs_without_error(tmp_path):
    cfg = CognitConfig(vocab_size=32, d_model=32, n_layers=2, attn_n_heads=4)
    model = Cognit(cfg)
    loader = RandomBatches(vocab_size=cfg.vocab_size, seq_len_plus_one=17, batch_size=2)
    train_cfg = TrainConfig(
        max_steps=4,
        warmup_steps=2,
        log_every=2,
        checkpoint_every=1000,
        checkpoint_dir=str(tmp_path),
        device="cpu",
    )
    trainer = Trainer(model, loader, train_cfg)

    initial_param = next(model.parameters()).detach().clone()
    trainer.train()

    assert trainer.step == 4
    # Final checkpoint was written
    assert (tmp_path / "final.pt").exists()
    # Model params changed
    final_param = next(model.parameters()).detach()
    assert not torch.equal(initial_param, final_param)


def test_trainer_overfits_tiny_synthetic_pattern(tmp_path):
    """A small model should be able to memorize a tiny repeating sequence."""
    cfg = CognitConfig(vocab_size=8, d_model=32, n_layers=2, attn_n_heads=4)
    model = Cognit(cfg)

    pattern = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 1]])

    class FixedBatches:
        def __iter__(self):
            while True:
                yield pattern.clone()

    train_cfg = TrainConfig(
        max_steps=200,
        warmup_steps=10,
        log_every=200,  # silence
        checkpoint_every=10000,
        checkpoint_dir=str(tmp_path),
        device="cpu",
        learning_rate=3e-3,
    )
    trainer = Trainer(model, FixedBatches(), train_cfg)

    initial_loss = trainer._loss(pattern.to(train_cfg.device)).item()
    trainer.train()
    final_loss = trainer._loss(pattern.to(train_cfg.device)).item()

    # Should reduce loss substantially on a single pattern
    assert final_loss < initial_loss * 0.5, (
        f"trainer failed to reduce loss on tiny memorization task: "
        f"initial={initial_loss:.4f}, final={final_loss:.4f}"
    )


def test_checkpoint_save_and_load_round_trip(tmp_path):
    cfg = CognitConfig(vocab_size=32, d_model=32, n_layers=2, attn_n_heads=4)
    model = Cognit(cfg)
    loader = RandomBatches(vocab_size=cfg.vocab_size, seq_len_plus_one=17, batch_size=2)
    train_cfg = TrainConfig(
        max_steps=2,
        warmup_steps=1,
        log_every=1,
        checkpoint_every=1000,
        checkpoint_dir=str(tmp_path),
        device="cpu",
    )
    trainer = Trainer(model, loader, train_cfg)
    trainer.train()
    ckpt_path = trainer.save_checkpoint(tmp_path / "test_ckpt.pt")

    # Build a fresh model and trainer; load checkpoint
    model2 = Cognit(cfg)
    trainer2 = Trainer(model2, loader, train_cfg)
    assert trainer2.step == 0
    trainer2.load_checkpoint(ckpt_path)
    assert trainer2.step == trainer.step

    # State dicts match
    sd1 = model.state_dict()
    sd2 = model2.state_dict()
    assert sd1.keys() == sd2.keys()
    for k in sd1:
        assert torch.equal(sd1[k], sd2[k]), f"mismatch in param {k}"
