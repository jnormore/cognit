import pytest
import torch

from cognit.inference.state import Cache, KVCache, MambaCache


# ---------------------------------------------------------------------------
# KVCache
# ---------------------------------------------------------------------------


def test_kvcache_append_records_correct_values():
    cache = KVCache(n_heads=4, d_head=16, max_len=64)
    assert cache.length == 0

    k = torch.randn(1, 4, 8, 16)
    v = torch.randn(1, 4, 8, 16)
    cache.append(k, v)
    assert cache.length == 8

    cached_k, cached_v = cache.get()
    assert cached_k.shape == (1, 4, 8, 16)
    assert torch.equal(cached_k, k)
    assert torch.equal(cached_v, v)


def test_kvcache_multiple_appends_extend_length():
    cache = KVCache(n_heads=4, d_head=16, max_len=32)
    for _ in range(4):
        cache.append(torch.randn(1, 4, 4, 16), torch.randn(1, 4, 4, 16))
    assert cache.length == 16
    cached_k, _ = cache.get()
    assert cached_k.shape == (1, 4, 16, 16)


def test_kvcache_overflow_raises():
    cache = KVCache(n_heads=4, d_head=16, max_len=10)
    cache.append(torch.zeros(1, 4, 8, 16), torch.zeros(1, 4, 8, 16))
    with pytest.raises(ValueError, match="exceed max_len"):
        cache.append(torch.zeros(1, 4, 4, 16), torch.zeros(1, 4, 4, 16))


def test_kvcache_reset_resets_length_only():
    cache = KVCache(n_heads=4, d_head=16, max_len=32)
    cache.append(torch.randn(1, 4, 8, 16), torch.randn(1, 4, 8, 16))
    assert cache.length == 8
    cache.reset()
    assert cache.length == 0
    # After reset, can append again
    cache.append(torch.randn(1, 4, 4, 16), torch.randn(1, 4, 4, 16))
    assert cache.length == 4


def test_kvcache_memory_bytes_matches_formula():
    cache = KVCache(n_heads=4, d_head=16, max_len=1024, dtype=torch.float32)
    # 2 (K,V) * 4 heads * 1024 max_len * 16 d_head * 4 bytes
    expected = 2 * 4 * 1024 * 16 * 4
    assert cache.memory_bytes() == expected


def test_kvcache_memory_bytes_fp16_halved():
    cache = KVCache(n_heads=4, d_head=16, max_len=1024, dtype=torch.float16)
    expected = 2 * 4 * 1024 * 16 * 2
    assert cache.memory_bytes() == expected


# ---------------------------------------------------------------------------
# MambaCache
# ---------------------------------------------------------------------------


def test_mambacache_initial_state_is_zeros():
    cache = MambaCache(d_inner=128, d_state=16, d_conv=4)
    assert cache.ssm_state.eq(0).all()
    assert cache.conv_buf.eq(0).all()
    assert cache.ssm_state.shape == (1, 128, 16)
    assert cache.conv_buf.shape == (1, 128, 3)


def test_mambacache_update_sets_values():
    cache = MambaCache(d_inner=128, d_state=16, d_conv=4)
    new_ssm = torch.randn(1, 128, 16)
    new_conv = torch.randn(1, 128, 3)
    cache.update(new_ssm, new_conv)
    assert torch.equal(cache.ssm_state, new_ssm)
    assert torch.equal(cache.conv_buf, new_conv)


def test_mambacache_update_shape_mismatch_raises():
    cache = MambaCache(d_inner=128, d_state=16, d_conv=4)
    with pytest.raises(ValueError, match="ssm_state shape"):
        cache.update(torch.randn(1, 64, 16), torch.zeros(1, 128, 3))
    with pytest.raises(ValueError, match="conv_buf shape"):
        cache.update(torch.zeros(1, 128, 16), torch.randn(1, 128, 5))


def test_mambacache_reset_zeros():
    cache = MambaCache(d_inner=64, d_state=8, d_conv=4)
    cache.update(torch.ones(1, 64, 8), torch.ones(1, 64, 3))
    cache.reset()
    assert cache.ssm_state.eq(0).all()
    assert cache.conv_buf.eq(0).all()


def test_mambacache_memory_bytes():
    cache = MambaCache(d_inner=128, d_state=16, d_conv=4, dtype=torch.float32)
    expected = (128 * 16 * 4) + (128 * 3 * 4)
    assert cache.memory_bytes() == expected


# ---------------------------------------------------------------------------
# Cache (composition)
# ---------------------------------------------------------------------------


def test_cache_memory_bytes_sums_layer_caches():
    layers = [
        KVCache(n_heads=4, d_head=16, max_len=1024),
        MambaCache(d_inner=128, d_state=16, d_conv=4),
        MambaCache(d_inner=128, d_state=16, d_conv=4),
    ]
    cache = Cache(layers)
    assert cache.memory_bytes() == sum(lc.memory_bytes() for lc in layers)


def test_cache_reset_propagates_to_all_layers():
    kv = KVCache(n_heads=4, d_head=16, max_len=32)
    mb = MambaCache(d_inner=64, d_state=8, d_conv=4)
    kv.append(torch.zeros(1, 4, 8, 16), torch.zeros(1, 4, 8, 16))
    mb.update(torch.ones(1, 64, 8), torch.ones(1, 64, 3))

    Cache([kv, mb]).reset()
    assert kv.length == 0
    assert mb.ssm_state.eq(0).all()
    assert mb.conv_buf.eq(0).all()


def test_cache_memory_mb_matches_bytes():
    layers = [KVCache(n_heads=4, d_head=16, max_len=1024)]
    cache = Cache(layers)
    assert cache.memory_mb() == cache.memory_bytes() / 1e6
