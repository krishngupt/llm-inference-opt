#!/usr/bin/env bash
# Full GPU run: tests, decode sweep, profiling, kernel benchmark, roofline.
# Tested target: Google Colab T4 (free tier). Takes ~25-40 min.
set -euo pipefail
cd "$(dirname "$0")"

MODEL=${MODEL:-Qwen/Qwen2.5-0.5B}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)"

echo "== 1. correctness (incl. Triton parity + HF logit parity) =="
RUN_HF=1 MODEL=$MODEL python -m pytest -q tests

cd bench
echo "== 2. decode sweep: eager-dynamic vs eager-static vs compile-static (CUDA graphs) =="
python bench_decode.py --model "$MODEL" --batch-sizes 1,4,8,16,32 --prompt-lens 128,512,1024 --new-tokens 128

echo "== 3. profiles (baseline vs compiled) =="
python profile_decode.py --model "$MODEL" --mode eager-dynamic
python profile_decode.py --model "$MODEL" --mode compile-static

echo "== 4. Triton fused add+RMSNorm vs eager vs torch.compile =="
python bench_kernel.py

echo "== 5. end-to-end with the Triton kernel in the model (eager, so the kernel is not hidden by Inductor) =="
python - <<EOF | tee ../results/triton_end_to_end.txt
import torch, statistics
from common import load
from infopt.generate import Generator
import argparse
a = argparse.Namespace(model="${MODEL}", tiny=False, device="cuda", dtype="fp16")
m = load(a)
ids = torch.randint(100, 30000, (8, 512), device="cuda")
for use in (False, True):
    m.use_triton = use
    g = Generator(m, "eager-static", max_seq_len=1024)
    g.generate(ids, 16)
    r = g.generate(ids, 128, timed=True)
    print(f"use_triton={use}: decode p50 {statistics.median(r.step_s)*1e3:.2f} ms/step")
EOF

echo "== 6. INT4: fused Triton dequant+matmul kernel, end-to-end decode, perplexity =="
python bench_int4.py --model "$MODEL"

echo "== 7. roofline =="
python roofline.py --model "$MODEL" --gpu "$(python -c 'import torch;print(torch.cuda.get_device_name())')" || \
  python roofline.py --model "$MODEL"

echo "Done. Results are in results/ (markdown tables, CSVs, traces)."
