"""A from-scratch Llama/Qwen2-style decoder written for inference experiments.

Module names mirror Hugging Face so a HF state_dict loads directly, which lets
tests check logits against `transformers` as the reference implementation.

Two KV-cache modes:
  * "dynamic": the cache grows with torch.cat on every step (HF-style). Shapes
    change every token, so torch.compile would recompile and CUDA graphs are impossible.
  * "static": the cache is preallocated to max_seq_len and written in place with
    index_copy_. Shapes are fixed for decode, so the step can be compiled once
    and captured as a CUDA graph (torch.compile mode="reduce-overhead").
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from infopt.kernels import fused_add_rmsnorm, rmsnorm


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    attention_bias: bool = False
    tie_word_embeddings: bool = False

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_hf(cls, hf_cfg) -> "ModelConfig":
        if getattr(hf_cfg, "rope_scaling", None):
            raise NotImplementedError(
                "rope_scaling (e.g. Llama-3.1/3.2) is not implemented; use Qwen2.5 or Llama-2-style models."
            )
        return cls(
            vocab_size=hf_cfg.vocab_size,
            hidden_size=hf_cfg.hidden_size,
            intermediate_size=hf_cfg.intermediate_size,
            num_hidden_layers=hf_cfg.num_hidden_layers,
            num_attention_heads=hf_cfg.num_attention_heads,
            num_key_value_heads=hf_cfg.num_key_value_heads,
            max_position_embeddings=hf_cfg.max_position_embeddings,
            rms_norm_eps=hf_cfg.rms_norm_eps,
            rope_theta=getattr(hf_cfg, "rope_theta", 10000.0),
            # Qwen2 has q/k/v biases; Llama does not.
            attention_bias=getattr(hf_cfg, "attention_bias", hf_cfg.model_type == "qwen2"),
            tie_word_embeddings=getattr(hf_cfg, "tie_word_embeddings", False),
        )

    @classmethod
    def tiny(cls) -> "ModelConfig":
        """Small random model for fast tests without downloading weights."""
        return cls(vocab_size=512, hidden_size=128, intermediate_size=384, num_hidden_layers=2,
                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                   attention_bias=True, tie_word_embeddings=True)


# --------------------------------------------------------------------------- KV cache

class StaticKVCache(nn.Module):
    """Preallocated per-layer K/V buffers of shape [B, n_kv_heads, max_seq_len, head_dim]."""

    def __init__(self, cfg: ModelConfig, batch_size: int, max_seq_len: int, dtype, device):
        super().__init__()
        shape = (batch_size, cfg.num_key_value_heads, max_seq_len, cfg.head_dim)
        self.max_seq_len = max_seq_len
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_hidden_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_hidden_layers)]
        # Tell dynamo the buffers keep a fixed address, so CUDA graphs can capture in-place writes.
        mark = getattr(torch._dynamo, "mark_static_address", None)
        if mark is not None:
            for t in self.k + self.v:
                mark(t)

    def update(self, layer: int, cache_position: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        self.k[layer].index_copy_(2, cache_position, k)
        self.v[layer].index_copy_(2, cache_position, v)
        return self.k[layer], self.v[layer]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)


class DynamicKVCache:
    """Grow-by-concatenation cache (the naive baseline)."""

    def __init__(self, num_layers: int):
        self.k: list[torch.Tensor | None] = [None] * num_layers
        self.v: list[torch.Tensor | None] = [None] * num_layers

    def update(self, layer: int, cache_position, k, v):
        if self.k[layer] is None:
            self.k[layer], self.v[layer] = k, v
        else:
            self.k[layer] = torch.cat([self.k[layer], k], dim=2)
            self.v[layer] = torch.cat([self.v[layer], v], dim=2)
        return self.k[layer], self.v[layer]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v if t is not None)


# --------------------------------------------------------------------------- layers

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return rmsnorm(x, self.weight, self.eps)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_pos: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, positions: torch.Tensor, dtype):
        # positions: [T] -> cos/sin: [1, 1, T, head_dim]
        return self.cos[positions][None, None].to(dtype), self.sin[positions][None, None].to(dtype)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        h, b = cfg.hidden_size, cfg.attention_bias
        self.q_proj = nn.Linear(h, self.n_heads * self.head_dim, bias=b)
        self.k_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=b)
        self.v_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=b)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, h, bias=False)

    def forward(self, x, cos, sin, cache, cache_position, attn_mask, attn_impl: str):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        if cache is not None:
            k, v = cache.update(self.layer_idx, cache_position, k, v)

        # Grouped-query attention: each KV head serves n_heads / n_kv query heads.
        rep = self.n_heads // self.n_kv
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if attn_impl == "sdpa":
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:  # "math": explicit ops, ONNX-export friendly
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~attn_mask, torch.finfo(scores.dtype).min)
            out = scores.softmax(dim=-1) @ v
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(cfg, layer_idx)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, cache, cache_position, attn_mask, attn_impl, use_triton):
        attn_out = self.self_attn(self.input_layernorm(x), cos, sin, cache, cache_position, attn_mask, attn_impl)
        # Residual add + RMSNorm in one pass: one read of x and attn_out, one write of each output.
        h, normed = fused_add_rmsnorm(x, attn_out, self.post_attention_layernorm.weight,
                                      self.post_attention_layernorm.eps, use_triton=use_triton)
        return h + self.mlp(normed)


class Inner(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.model = Inner(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)
        self.attn_impl = "sdpa"
        self.use_triton = False

    def forward(self, input_ids: torch.Tensor, cache_position: torch.Tensor | None = None, cache=None,
                last_token_only: bool = False):
        """input_ids: [B, T]. cache_position: [T] absolute positions of these tokens."""
        B, T = input_ids.shape
        if cache_position is None:
            cache_position = torch.arange(T, device=input_ids.device)
        x = self.model.embed_tokens(input_ids)
        cos, sin = self.rope(cache_position, x.dtype)

        # Boolean mask [T, S]: key j is visible to query i iff j <= position(i).
        if isinstance(cache, StaticKVCache):
            S = cache.max_seq_len  # attend over the whole buffer; unwritten slots are masked out
            kv_pos = torch.arange(S, device=x.device)
        elif isinstance(cache, DynamicKVCache) and cache.k[0] is not None:
            S = cache.k[0].shape[2] + T
            kv_pos = torch.arange(S, device=x.device)
        else:
            kv_pos = cache_position
        attn_mask = kv_pos[None, :] <= cache_position[:, None]

        for layer in self.model.layers:
            x = layer(x, cos, sin, cache, cache_position, attn_mask, self.attn_impl, self.use_triton)
        if last_token_only:
            x = x[:, -1:, :]
        return self.lm_head(self.model.norm(x))

    # ----------------------------------------------------------------------- loading

    @classmethod
    def from_pretrained(cls, name: str, dtype=torch.float16, device="cpu") -> "Transformer":
        from transformers import AutoConfig, AutoModelForCausalLM

        cfg = ModelConfig.from_hf(AutoConfig.from_pretrained(name))
        hf = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
        model = cls(cfg)
        missing, unexpected = model.load_state_dict(hf.state_dict(), strict=False)
        missing = [m for m in missing if not m.startswith("rope.")]
        if cfg.tie_word_embeddings:
            missing = [m for m in missing if m != "lm_head.weight"]
        if missing or unexpected:
            raise RuntimeError(f"state_dict mismatch: missing={missing} unexpected={unexpected}")
        del hf
        return model.to(device=device, dtype=dtype).eval()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
