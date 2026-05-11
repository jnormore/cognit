import math

import pytest
import torch

from cognit import Cognit, CognitConfig
from cognit.training.evaluate import evaluate_perplexity
from cognit.training.generate import generate_ids


def _tiny_model() -> Cognit:
    cfg = CognitConfig(vocab_size=32, d_model=32, n_layers=2, attn_n_heads=4)
    return Cognit(cfg)


def test_generate_ids_returns_prompt_plus_new_tokens():
    model = _tiny_model()
    prompt = [1, 2, 3]
    out = generate_ids(model, prompt_ids=prompt, max_new_tokens=5, temperature=1.0)
    assert out[: len(prompt)] == prompt
    assert len(out) == len(prompt) + 5
    for tok in out:
        assert 0 <= tok < 32


def test_generate_ids_greedy_is_deterministic():
    """Temperature=0 should produce deterministic output."""
    model = _tiny_model()
    out1 = generate_ids(model, prompt_ids=[1, 2], max_new_tokens=4, temperature=0.0)
    out2 = generate_ids(model, prompt_ids=[1, 2], max_new_tokens=4, temperature=0.0)
    assert out1 == out2


def test_generate_ids_eos_stops_early():
    """If sampler hits eos_token_id, generation stops at that point."""
    cfg = CognitConfig(vocab_size=2, d_model=16, n_layers=1, attn_n_heads=4, attn_every=2)
    tiny = Cognit(cfg)
    out = generate_ids(tiny, prompt_ids=[0], max_new_tokens=20, temperature=0.0, eos_token_id=1)
    # At minimum, prompt is preserved
    assert out[0] == 0
    # If eos was generated, sequence ends there
    if 1 in out[1:]:
        assert out[-1] == 1


def test_generate_ids_empty_prompt_raises():
    model = _tiny_model()
    with pytest.raises(ValueError):
        generate_ids(model, prompt_ids=[], max_new_tokens=1)


def test_evaluate_perplexity_on_random_model_is_near_uniform():
    """Untrained model should give perplexity near vocab_size."""
    cfg = CognitConfig(vocab_size=128, d_model=32, n_layers=2, attn_n_heads=4)
    model = Cognit(cfg)

    def random_loader():
        for _ in range(5):
            yield torch.randint(0, cfg.vocab_size, (2, 17))

    result = evaluate_perplexity(model, random_loader(), device="cpu")
    # Random model perplexity should be roughly vocab_size
    assert 0.5 * cfg.vocab_size < result["ppl"] < 2.0 * cfg.vocab_size, (
        f"perplexity {result['ppl']:.2f} far from expected ~{cfg.vocab_size}"
    )
    assert result["tokens"] == 5 * 2 * 16
    assert math.isclose(math.exp(result["loss"]), result["ppl"], rel_tol=1e-6)


def test_evaluate_perplexity_respects_max_batches():
    cfg = CognitConfig(vocab_size=32, d_model=32, n_layers=2, attn_n_heads=4)
    model = Cognit(cfg)

    def loader():
        while True:
            yield torch.randint(0, cfg.vocab_size, (2, 9))

    result = evaluate_perplexity(model, loader(), max_batches=3, device="cpu")
    assert result["tokens"] == 3 * 2 * 8


def test_evaluate_perplexity_empty_loader_raises():
    cfg = CognitConfig(vocab_size=32, d_model=32, n_layers=2, attn_n_heads=4)
    model = Cognit(cfg)
    with pytest.raises(ValueError):
        evaluate_perplexity(model, iter([]), device="cpu")
