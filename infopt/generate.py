"""Prefill + greedy decode with dynamic or static KV cache, eager or compiled."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from infopt.model import DynamicKVCache, StaticKVCache, Transformer


def sync(device) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(device).startswith("mps"):
        torch.mps.synchronize()


@dataclass
class GenResult:
    tokens: torch.Tensor                    # [B, prompt_len + new_tokens]
    prefill_s: float = 0.0
    step_s: list[float] = field(default_factory=list)  # per decode step wall time
    cache_bytes: int = 0


class Generator:
    """Wraps a model with a chosen cache mode and (optionally) a compiled decode step.

    mode:
      "eager-dynamic"  - HF-style growing cache, eager PyTorch (baseline)
      "eager-static"   - preallocated cache, eager PyTorch
      "compile-static" - preallocated cache, decode step through torch.compile
                         (mode="reduce-overhead" on CUDA -> CUDA graphs)
    """

    def __init__(self, model: Transformer, mode: str = "eager-dynamic", max_seq_len: int = 2048,
                 compile_mode: str | None = None):
        self.model, self.mode, self.max_seq_len = model, mode, max_seq_len
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self._decode = self._decode_step
        if mode == "compile-static":
            if compile_mode is None:
                compile_mode = "reduce-overhead" if self.device.type == "cuda" else "default"
            self._decode = torch.compile(self._decode_step, mode=compile_mode, fullgraph=True)
        self._cache: StaticKVCache | None = None

    def _decode_step(self, token: torch.Tensor, pos: torch.Tensor, cache):
        logits = self.model(token, cache_position=pos, cache=cache)
        return logits[:, -1].argmax(-1, keepdim=True)

    def _new_cache(self, batch_size: int):
        if self.mode == "eager-dynamic":
            return DynamicKVCache(self.model.cfg.num_hidden_layers)
        # Reuse the static buffers across calls so compiled graphs keep pointing at them.
        if self._cache is None or self._cache.k[0].shape[0] != batch_size:
            self._cache = StaticKVCache(self.model.cfg, batch_size, self.max_seq_len, self.dtype, self.device)
        else:
            for t in self._cache.k + self._cache.v:
                t.zero_()
        return self._cache

    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, timed: bool = False) -> GenResult:
        B, T = input_ids.shape
        assert T + max_new_tokens <= self.max_seq_len, "increase max_seq_len"
        cache = self._new_cache(B)
        res = GenResult(tokens=input_ids)

        if timed:
            sync(self.device)
        t0 = time.perf_counter()
        logits = self.model(input_ids, cache_position=torch.arange(T, device=self.device), cache=cache,
                            last_token_only=True)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        if timed:
            sync(self.device)
        res.prefill_s = time.perf_counter() - t0

        out = [input_ids, nxt]
        pos = torch.tensor([T], device=self.device)
        for _ in range(max_new_tokens - 1):
            t0 = time.perf_counter()
            nxt = self._decode(nxt, pos, cache)
            if self.mode == "compile-static" and self.device.type == "cuda":
                nxt = nxt.clone()  # CUDA-graph outputs are overwritten by the next replay
            pos += 1
            if timed:
                sync(self.device)
                res.step_s.append(time.perf_counter() - t0)
            out.append(nxt)
        res.tokens = torch.cat(out, dim=1)
        res.cache_bytes = cache.nbytes()
        return res
