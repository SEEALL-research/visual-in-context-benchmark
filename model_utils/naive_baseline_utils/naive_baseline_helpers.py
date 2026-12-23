"""Setup helper for the Naive baselines (no in-context learning)."""
from .naive_baseline_wrapper import NaiveBaselineWrapper


def setup_naive(config_data, model_weight_downloads_dir, mode="naive_baseline_ctx_target"):
    """Build a ``NaiveBaselineWrapper`` for the requested mode.

    Generic runner settings come from ``config["models"]["NAIVE"]``;
    ``runner_cfg["model_tag"]`` is set to the mode string so output
    folders are split between the different naive variants.

    Supported modes:
      - ``naive_baseline_ctx_target``  — copy the context target
      - ``naive_baseline_query``       — copy the query image
    """
    cfg = config_data.get("models", {}).get("NAIVE", {})

    context_examples = int(cfg.get("context_examples", 1))

    runner_cfg = {
        "model_tag": mode,
        "batch_size": int(cfg.get("batch_size", 4)),
        "max_batches": cfg.get("max_batches", 10),
        "num_workers": int(cfg.get("num_workers", 4)),
        "qualitative_max": int(cfg.get("qualitative_max", 2)),
        "qualitative_prob": float(cfg.get("qualitative_prob", 0.05)),
        "qualitative_seed": cfg.get("qualitative_seed", 0),
        "max_support": context_examples,
        "image_size": int(cfg.get("image_size", 224)),
        "try_true_batch": False,
        "context_examples": context_examples,
    }

    return NaiveBaselineWrapper(mode=mode, image_size=runner_cfg["image_size"]), runner_cfg
