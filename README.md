# GPT-2 (124M) from scratch

I'm rebuilding GPT-2 in PyTorch by following Andrej Karpathy's [Let's reproduce GPT-2](https://www.youtube.com/watch?v=l8pRSuU81PU). I'm doing it to prepare for ML engineering interviews. Reading about transformers is one thing, but writing every layer yourself is how I actually learn them.

This repo is a work in progress. I push after every study session, so the commit history shows how far I've got.

## Implementation status

| Component | Status |
|---|---|
| Causal self-attention (multi-head, fused via `scaled_dot_product_attention`) | Done |
| MLP, pre-norm transformer block, full GPT model | Done |
| Loading Hugging Face GPT-2 weights for architecture validation | Done |
| Data loader (tiktoken BPE, Tiny Shakespeare) and training loop (AdamW) | Done |
| Top-k autoregressive sampling | Done |
| Weight tying (`wte` / `lm_head`) and GPT-2 weight initialization | Done |
| Mixed precision (TF32, bf16 autocast) and throughput benchmarking | Done |
| `torch.compile`, gradient accumulation | Done |
| Gradient clipping, cosine LR schedule with warmup | Done |
| AdamW weight decay parameter groups | Planned |
| Validation loss and HellaSwag evaluation | Planned |

## Planned extensions

Beyond the tutorial, I plan to add:

- **Architecture ablations:** RoPE, RMSNorm, SwiGLU and GQA, each trained under the same compute budget and compared on loss
- **Inference optimization:** KV cache and quantization, with tokens/sec benchmarks

## Running it

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python train_gpt2.py
```

It trains on `data/input.txt` (Tiny Shakespeare). I'm using an RTX 4080 Laptop GPU with 12 GB, so batch sizes are small.

## Project layout

```
.
├── train_gpt2.py      # model, data loader, training loop
├── data/input.txt     # Tiny Shakespeare
├── notebooks/         # scratch experiments
└── pyproject.toml     # dependencies (uv)
```

## Credit

This follows Karpathy's video and his [nanoGPT](https://github.com/karpathy/nanoGPT) repo. The ideas are his. I'm typing the code myself so I understand it.
