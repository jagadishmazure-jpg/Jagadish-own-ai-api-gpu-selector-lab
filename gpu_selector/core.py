"""GPU/model/context selection from memory arithmetic. Fictional profiles."""
from dataclasses import dataclass

__all__ = ["Gpu","Model","GPUS","MODELS","QUANT_BYTES","estimate_memory_gb",
           "usable_memory_gb","fits","select_gpu","recommend_models",
           "max_context_tokens","explain_selection"]

@dataclass(frozen=True)
class Gpu:
    name: str; memory_gb: float; hourly_cost_usd: float  # invented ordering cost

@dataclass(frozen=True)
class Model:
    name: str; params_b: float; kv_mb_per_1k_tokens: float

GPUS = {g.name: g for g in [Gpu("T4",16,0.35), Gpu("L4",24,0.60),
                            Gpu("A100-40",40,1.80), Gpu("A100-80",80,2.90)]}
MODELS = {m.name: m for m in [Model("nova-3b",3,128), Model("nova-7b",7,256),
                              Model("nova-13b",13,512), Model("nova-34b",34,1024)]}
QUANT_BYTES = {"fp16":2.0, "int8":1.0, "int4":0.5}
RESERVE_RATIO = 0.92

def _gpu(name):
    try: return GPUS[name]
    except KeyError: raise ValueError(f"unknown GPU: {name!r} (have {sorted(GPUS)})") from None
def _model(name):
    try: return MODELS[name]
    except KeyError: raise ValueError(f"unknown model: {name!r} (have {sorted(MODELS)})") from None
def _validate(quant, context_tokens, batch):
    if quant not in QUANT_BYTES: raise ValueError(f"unknown quantization: {quant!r}")
    if context_tokens <= 0: raise ValueError("context_tokens must be positive")
    if batch <= 0: raise ValueError("batch must be positive")

def estimate_memory_gb(model_name, quant="fp16", context_tokens=4096, batch=1, overhead_ratio=0.15):
    """Weights + KV cache, scaled by runtime overhead."""
    _validate(quant, context_tokens, batch)
    if overhead_ratio < 0: raise ValueError("overhead_ratio cannot be negative")
    m = _model(model_name)
    weights = m.params_b * QUANT_BYTES[quant]
    kv = m.kv_mb_per_1k_tokens * (context_tokens/1000) * batch / 1024
    return (weights + kv) * (1 + overhead_ratio)

def usable_memory_gb(gpu_name):
    return _gpu(gpu_name).memory_gb * RESERVE_RATIO

def fits(gpu_name, model_name, quant="fp16", context_tokens=4096, batch=1):
    return estimate_memory_gb(model_name, quant, context_tokens, batch) <= usable_memory_gb(gpu_name)

def select_gpu(model_name, quant="fp16", context_tokens=4096, batch=1):
    """Cheapest fitting GPU name, or None when nothing fits."""
    _model(model_name); _validate(quant, context_tokens, batch)
    for gpu in sorted(GPUS.values(), key=lambda g: g.hourly_cost_usd):
        if fits(gpu.name, model_name, quant, context_tokens, batch):
            return gpu.name
    return None

def recommend_models(gpu_name, quant="fp16", context_tokens=4096, batch=1):
    """Fitting models on one GPU, largest first."""
    _gpu(gpu_name)
    ok = [m for m in MODELS.values() if fits(gpu_name, m.name, quant, context_tokens, batch)]
    return [m.name for m in sorted(ok, key=lambda m: -m.params_b)]

def max_context_tokens(gpu_name, model_name, quant="fp16", batch=1, overhead_ratio=0.15):
    """Largest context (rounded down to 256) that fits; 0 if weights alone do not."""
    _validate(quant, 1, batch)
    m = _model(model_name)
    budget = usable_memory_gb(gpu_name)/(1+overhead_ratio) - m.params_b*QUANT_BYTES[quant]
    if budget <= 0: return 0
    tokens = budget*1024/m.kv_mb_per_1k_tokens*1000/batch
    return int(tokens//256)*256

def explain_selection(model_name, quant="fp16", context_tokens=4096, batch=1):
    chosen = select_gpu(model_name, quant, context_tokens, batch)
    return {"model":model_name,"quant":quant,"context_tokens":context_tokens,"batch":batch,
            "estimated_gb":round(estimate_memory_gb(model_name,quant,context_tokens,batch),2),
            "selected_gpu":chosen,
            "usable_gb":{g:round(usable_memory_gb(g),2) for g in GPUS},
            "note":"fictional profiles; measure on real hardware before sizing"}
