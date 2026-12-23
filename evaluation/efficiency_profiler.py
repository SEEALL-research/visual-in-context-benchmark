# evaluation/efficiency_profiler.py
import json
import torch
from pathlib import Path


def profile_model(wrapper, runner_cfg: dict, output_dir: Path, model_key: str) -> None:
    model  = getattr(wrapper, "model", None)
    dev    = "cuda" if torch.cuda.is_available() else "cpu"
    res    = int(runner_cfg.get("image_size", 224))
    out    = Path(output_dir) / model_key
    out.mkdir(parents=True, exist_ok=True)

    summary = {
        "model_key":          model_key,
        "input_res_px":       res,
        "params_total_m":     None,
        "params_trainable_m": None,
        "flops_g":            None,
        "macs_g":             None,
        "note":               None,
    }

    if model is None:
        summary["note"] = "wrapper.model not found"
        _save(summary, out)
        return

    # Parameters — count over an nn.Module. Some backends (e.g. Analogist)
    # wrap a diffusers pipeline in a plain class with no ``.parameters()``;
    # fall back to its inner ``.model`` (the DiffusionPipeline) and sum over
    # its component sub-modules. Never let parameter counting abort profiling.
    def _count_params(m):
        if hasattr(m, "parameters"):
            total = sum(p.numel() for p in m.parameters())
            trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
            return total, trainable
        inner = getattr(m, "model", None)
        if inner is not None and hasattr(inner, "components"):
            total = trainable = 0
            for comp in inner.components.values():
                if hasattr(comp, "parameters"):
                    total += sum(p.numel() for p in comp.parameters())
                    trainable += sum(p.numel() for p in comp.parameters() if p.requires_grad)
            return total, trainable
        return None, None

    try:
        p_total, p_trainable = _count_params(model)
        if p_total is not None:
            summary["params_total_m"]     = round(p_total / 1e6, 3)
            summary["params_trainable_m"] = round(p_trainable / 1e6, 3)
    except Exception:
        pass

    # Diffusion models cannot be profiled with a single (B,C,H,W) forward
    if model_key in {"promptdiffusion", "sdvicl", "analogist"}:
        summary["note"] = "Multi-stage pipeline — fvcore/thop not applicable"
        _save(summary, out)
        return

    dummy = torch.zeros(1, 3, res, res, device=dev)

    try:
        from fvcore.nn import FlopCountAnalysis
        fa = FlopCountAnalysis(model, dummy)
        fa.unsupported_ops_warnings(False)
        summary["flops_g"] = round(fa.total() / 1e9, 3)
    except Exception:
        pass

    try:
        from thop import profile as _thop
        macs, _ = _thop(model, inputs=(dummy,), verbose=False)
        summary["macs_g"] = round(macs / 1e9, 3)
    except Exception:
        pass

    del dummy
    torch.cuda.empty_cache()
    _save(summary, out)


def _save(summary: dict, out_dir: Path) -> None:
    path = out_dir / "model_summary.json"
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[PROFILER] {path}")
