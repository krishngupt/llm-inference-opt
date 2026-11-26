"""Correctness tests. Fast ones use a tiny random model; HF parity runs when the weights are available.

    pytest -q                       # tiny-model tests
    RUN_HF=1 pytest -q -k hf        # also compare against transformers (downloads Qwen2.5-0.5B)
"""
import os

import pytest
import torch

from infopt.generate import Generator
from infopt.kernels import HAS_TRITON, fused_add_rmsnorm_ref, rmsnorm_ref
from infopt.model import DynamicKVCache, ModelConfig, StaticKVCache, Transformer

torch.manual_seed(0)


@pytest.fixture(scope="module")
def tiny():
    m = Transformer(ModelConfig.tiny()).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return m


def test_static_cache_matches_no_cache(tiny):
    """Prefill+decode through a static cache must equal one full forward pass."""
    ids = torch.randint(0, 512, (2, 12))
    full = tiny(ids)
    cache = StaticKVCache(tiny.cfg, 2, 64, torch.float32, "cpu")
    out_prefill = tiny(ids[:, :8], torch.arange(8), cache)
    steps = [tiny(ids[:, i:i + 1], torch.tensor([i]), cache) for i in range(8, 12)]
    inc = torch.cat([out_prefill] + steps, dim=1)
    torch.testing.assert_close(inc, full, atol=1e-5, rtol=1e-4)


def test_dynamic_cache_matches_no_cache(tiny):
    ids = torch.randint(0, 512, (2, 10))
    full = tiny(ids)
    cache = DynamicKVCache(tiny.cfg.num_hidden_layers)
    parts = [tiny(ids[:, :6], torch.arange(6), cache)]
    parts += [tiny(ids[:, i:i + 1], torch.tensor([i]), cache) for i in range(6, 10)]
    torch.testing.assert_close(torch.cat(parts, 1), full, atol=1e-5, rtol=1e-4)


def test_math_attention_matches_sdpa(tiny):
    ids = torch.randint(0, 512, (1, 16))
    ref = tiny(ids)
    tiny.attn_impl = "math"
    try:
        torch.testing.assert_close(tiny(ids), ref, atol=1e-5, rtol=1e-4)
    finally:
        tiny.attn_impl = "sdpa"


@pytest.mark.parametrize("mode", ["eager-static", "compile-static"])
def test_generation_modes_agree(tiny, mode):
    ids = torch.randint(0, 512, (2, 5))
    base = Generator(tiny, "eager-dynamic", max_seq_len=64).generate(ids, 10).tokens
    got = Generator(tiny, mode, max_seq_len=64).generate(ids, 10).tokens
    assert torch.equal(base, got)


@pytest.mark.skipif(not HAS_TRITON, reason="needs Triton + CUDA GPU")
@pytest.mark.parametrize("n", [896, 1536, 4096, 5000])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_triton_fused_add_rmsnorm(n, dtype):
    from infopt.kernels import triton_fused_add_rmsnorm

    if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("bf16 needs Ampere or newer (T4 is sm75)")
    x = torch.randn(4, 37, n, device="cuda", dtype=dtype)
    r = torch.randn_like(x)
    w = torch.randn(n, device="cuda", dtype=dtype)
    h_ref, y_ref = fused_add_rmsnorm_ref(x, r, w, 1e-6)
    h, y = triton_fused_add_rmsnorm(x, r, w, 1e-6)
    torch.testing.assert_close(h, h_ref)
    torch.testing.assert_close(y, y_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not os.environ.get("RUN_HF"), reason="set RUN_HF=1 to download weights")
def test_hf_logit_parity():
    from transformers import AutoModelForCausalLM

    name = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B")
    ours = Transformer.from_pretrained(name, dtype=torch.float32)
    hf = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
    ids = torch.randint(0, 1000, (2, 24))
    with torch.inference_mode():
        a = ours(ids)
        b = hf(ids).logits
    torch.testing.assert_close(a, b, atol=2e-3, rtol=2e-3)
    assert torch.equal(a.argmax(-1), b.argmax(-1))


# --------------------------------------------------------------------------- INT4

from infopt.kernels.triton_int4 import HAS_TRITON as HAS_TRITON_INT4  # noqa: E402
from infopt.quant import dequantize_int4, quantize_int4, quantize_model_int4  # noqa: E402


def test_int4_roundtrip_error_bounded():
    w = torch.randn(96, 256) * 0.05
    w[3, 7] = 2.0  # an outlier only affects its own group
    packed, scales = quantize_int4(w, group=64)
    assert packed.shape == (128, 96) and packed.dtype == torch.uint8
    assert scales.shape == (4, 96)
    deq = dequantize_int4(packed, scales, 64)
    step = scales.t().float().repeat_interleave(64, 1)
    assert ((deq - w).abs() <= step / 2 + 1e-6).all()


def test_int4_model_close_to_fp(tiny):
    import copy
    q = quantize_model_int4(copy.deepcopy(tiny), group=64)
    ids = torch.randint(0, 512, (2, 16))
    a, b = tiny(ids), q(ids)
    assert (a - b).abs().mean() / a.abs().mean() < 0.15
    Generator(q, "eager-static", max_seq_len=64).generate(ids[:, :4], 8)  # runs end to end


@pytest.mark.skipif(not HAS_TRITON_INT4, reason="needs Triton + CUDA GPU")
@pytest.mark.parametrize("group", [32, 64])
@pytest.mark.parametrize("M", [1, 3, 16, 17, 64])
@pytest.mark.parametrize("K,N", [(896, 896), (896, 128), (896, 4864), (4864, 896), (4096, 11008)])
def test_triton_int4_matches_reference(M, K, N, group):
    from infopt.kernels.triton_int4 import int4_matmul

    w = torch.randn(N, K, device="cuda") * 0.02
    packed, scales = quantize_int4(w, group=group)
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    ref = x.float() @ dequantize_int4(packed, scales, group).t()
    got = int4_matmul(x, packed, scales, group).float()
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not HAS_TRITON_INT4, reason="needs Triton + CUDA GPU")
def test_triton_int4_under_compile():
    m = Transformer(ModelConfig.tiny()).cuda().half().eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    quantize_model_int4(m, group=64)
    ids = torch.randint(0, 512, (2, 5), device="cuda")
    base = Generator(m, "eager-static", max_seq_len=64).generate(ids, 10).tokens
    got = Generator(m, "compile-static", max_seq_len=64).generate(ids, 10).tokens
    assert torch.equal(base, got)
