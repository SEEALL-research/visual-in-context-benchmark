# Extending VIBE

## Adding New Datasets

A new dataset is added by implementing a subclass of the abstract `Dataset` class in [dataset_utils/datasets/base.py](dataset_utils/datasets/base.py) and registering it through the registry in [dataset_utils/datasets/registry.py](dataset_utils/datasets/registry.py).

1. **Create a new module** `dataset_utils/datasets/<dataset_name>.py`. Pick a `<dataset_name>` that is filesystem-safe and unique — it becomes the **registry key** used in `pipeline_config.yaml` and as the folder name under `<downloads_dir>/<dataset_name>/`.

2. **Subclass `Dataset` and decorate with `@register_dataset(...)`.** Implement the four abstract methods:

   ```python
   from .base import Dataset
   from .registry import register_dataset

   @register_dataset("<dataset_name>")
   class MyDataset(Dataset):
       def download(self, dest_dir): ...
       def preprocess(self, base_dir, source_path): ...
       def write_image_meta_data_csv(self, base_dir, source_path, train_val_test_split): ...
       def write_class_names_csv(self, base_dir, source_path): ...
   ```

   - `download(dest_dir)` — fetch raw data into `dest_dir`. For datasets behind login walls, raise `FileNotFoundError` with an explicit message telling the user where to place the archive (see `dram.py`, `rord_mini.py`, and `sea_thru.py` for examples).
   - `preprocess(base_dir, source_path)` — write standardized per-task images to `base_dir/images_<dataset_counter>_<task_id>/` using the convention `image_<dataset_counter>_<task_id>_<global_index>.png`. The number of `task_id` subfolders is determined by `len(self.tasks)`; `pipeline.py` creates them via `create_project_structure(...)` before calling `preprocess`.
   - `write_image_meta_data_csv(base_dir, source_path, train_val_test_split)` — write `image_meta_data.csv` with at minimum a `split` column (`train` / `val` / `test`) and an `image_index` column. The `train_val_test_split` argument is the colon-separated string from the config (e.g. `"25:25:50"`).
   - `write_class_names_csv(base_dir, source_path)` — optional but recommended; raise / no-op if not applicable.

3. **Declare supported tasks.** The `tasks` list drives how many per-task subfolders are created. Use task strings consistent with [evaluation/tasks/dispatch.py](evaluation/tasks/dispatch.py) so Stage 2 dispatches the correct evaluator. Online tasks (`flip`, `rotation`, `denoising`, `inpainting`, `colorization`) do not need precomputed targets — they are synthesised in `VicLDatasetFromCSV`.

4. **Enable non-random context selection** (optional, recommended for class-aware tasks). Add at least one of the following columns to `image_meta_data.csv` so [dataset_utils/context_utils.py](dataset_utils/context_utils.py) can build `non_random_context_set.csv`:
   - `max_overlap` — for detection-style tasks (overlap-first context selection).
   - `present_keypoints` — for keypoint-aware contexts.
   - `present_classes` — for class-aware contexts.

   When none of these columns is present, only `random_context_set.csv` is written.

5. **Register the module for auto-loading.** Add an import line in [dataset_utils/datasets/\_\_init\_\_.py](dataset_utils/datasets/__init__.py) inside `load_all_datasets()`:

   ```python
   def load_all_datasets():
       ...
       from . import <dataset_name>
   ```

6. **Add a display name** (optional). Add an entry to `DATASET_NAME_MAPPING` at the top of [pipeline.py](pipeline.py) for nicer log prefixes.

7. **Add a config entry** in `pipeline_config.yaml`:

   ```yaml
   download_and_preprocessing:
     datasets:
       <dataset_name>:
         url: "<download URL or empty for manual>"
         tasks: [<task1>, <task2>, ...]
   ```

8. **Test** with a small run:

   ```bash
   python pipeline.py \
       --output_dir <project_root> \
       --config <your-config>.yaml \
       --download_dir <downloads_dir>
   ```

   Confirm that `<project_root>/dataset_<N>/` contains the expected `images_<N>_<task_id>/`, `image_meta_data.csv`, and `random_context_set.csv`.

---

## Adding New Models

A new model is added by implementing a wrapper under [model_utils/](model_utils/) and registering it in `MODEL_SETUP_REGISTRY` in [pipeline_2.py](pipeline_2.py).

1. **Create a new wrapper package** `model_utils/<model>_utils/` with at minimum:
   - `<model>_helpers.py` — exposes `setup_<model>(config_data, weights_dir) -> (wrapper, runner_cfg)`.
   - `<model>_wrapper.py` — implements the wrapper class.

   Use existing wrappers as templates (see [model_utils/painter_utils/](model_utils/painter_utils/), [model_utils/lvm_utils/](model_utils/lvm_utils/), [model_utils/sdvicl_utils/](model_utils/sdvicl_utils/)).

2. **`setup_<model>(config_data, weights_dir)`** must:
   - Read its config block from `config_data["models"]["<MODEL_NAME>"]`.
   - Download / load checkpoints into `weights_dir`.
   - Return `(wrapper, runner_cfg)` where `runner_cfg` is a `dict` containing at least: `image_size`, `batch_size`, `num_workers`, `max_batches`, `context_examples`, `qualitative_seed`, `qualitative_max`, `qualitative_prob`. Optional keys: `try_true_batch`, `model_tag`, `continue_inference` (SDVICL-only).

3. **Implement the wrapper class** with a `run_vicl_batched(...)` method matching the call site in [pipeline_2.py](pipeline_2.py):

   ```python
   wrapper.run_vicl_batched(
       ds=ds,                        # VicLDatasetFromCSV
       output_dir=task_out_dir,
       batch_size=runner_cfg["batch_size"],
       max_batches=runner_cfg["max_batches"],
       try_true_batch=runner_cfg.get("try_true_batch", False),
       num_workers=runner_cfg["num_workers"],
       num_support=num_support,
       use_multi_context=use_multi_context,
       qualitative_seed=runner_cfg["qualitative_seed"],
       qualitative_max=runner_cfg["qualitative_max"],
       qualitative_prob=runner_cfg["qualitative_prob"],
       logger=logger,                # SimpleLogger
       **model_specific_kwargs,
   )
   ```

   Inside the method: iterate over `ds`, map samples to your model's prompt format, run inference, decode outputs back to canonical RGB tensors, compute metrics via `evaluation.metrics.eval_fn(task)`, write rows through `SimpleLogger`, and optionally save qualitative PNGs.

4. **Register the model** in [pipeline_2.py](pipeline_2.py):

   ```python
   def _setup_<model>(*args, **kwargs):
       from model_utils.<model>_utils.<model>_helpers import setup_<model>
       return setup_<model>(*args, **kwargs)

   MODEL_SETUP_REGISTRY: Dict[str, Callable] = {
       ...,
       "<model>": _setup_<model>,
   }
   ```

   The registry key is **lowercase**; matched case-insensitively against `--model`.

5. **Forward generation knobs** (optional). If your model takes generation hyperparameters (e.g. `seed`, `temperature`, `top_p`), add a branch to the `model_specific_kwargs` block in `run_pipeline_2(...)`. Existing examples: `lvm` → `seed`/`temperature`/`top_p`/`n_candidates`; `promptdiffusion` and `delvm` → `seed`; `sdvicl` → `continue_inference`.

6. **Add a YAML config block** under `models.<MODEL_NAME>` in [configs/pipeline_2_config.yaml](configs/pipeline_2_config.yaml). Include the runner keys consumed in `runner_cfg` plus model-specific knobs (checkpoint URLs, generation params).

7. **Add an environment file** under [envs/](envs/) — a Conda env file (`envs/<model>_env.yaml`) and/or pip requirements (`envs/requirements_<model>.txt`).

8. **Test** with a small Stage-2 run:

   ```bash
   conda activate <your-model-env>
   python pipeline_2.py \
       --model <MODEL_NAME> \
       --config configs/pipeline_2_config.yaml \
       --project_root <project_root> \
       --weights_dir <weights_dir> \
       --output_dir <predictions_root>
   ```

   Verify that `<predictions_root>/<model_key>/<dataset>/<split>/<task>/<task_mode>/ctx_<N>/` contains the metrics CSV and qualitative PNGs.