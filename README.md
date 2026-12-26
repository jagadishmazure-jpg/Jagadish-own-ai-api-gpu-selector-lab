# Own AI API: GPU Selector Lab

By Aventure Cloud

## What this teaches
How GPU memory drives model + context selection when you host your own AI API:
weights (parameters x bytes per parameter after quantization) + KV cache
(grows with context length and batch) + runtime overhead must fit in usable
VRAM. Profiles here are simplified: T4 (16 GB), L4 (24 GB), A100 (40 GB and
80 GB variants); models `nova-3b/7b/13b/34b` are fictional.

```
request: model + quantization + context + batch
   -> estimate weights + KV cache + overhead
   -> compare with usable VRAM (92% of card)
   -> cheapest fitting GPU, or "does not fit"
```

## Honest limits
Fictional simulation, not a sizing tool. Real sizing depends on the serving
engine, attention implementation, KV-cache dtype, fragmentation, CUDA graphs,
concurrency, and measured throughput/latency. Costs are invented for ordering
only. Nothing is deployed and no GPU is contacted.

## Run (offline, standard library only)

```bash
python3 demo.py
python3 evaluation_gate.py
python3 -m unittest discover -s tests -v
# or: ~/.local/bin/uv run --with pytest pytest -q
```

No network, no API keys, no cloud resources, and no third-party packages are used.
