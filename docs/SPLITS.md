# VIBE Splits & Evaluation Protocol

VIBE organizes data splits at three complementary levels:

1. **Per-dataset `train` / `val` / `test` splits (`25:25:50`)** — sample-level partitions inside each dataset.
2. **Context-selection splits (`random` vs. `easy`)** — how in-context support pairs are chosen for each query within its split.
3. **Cross-dataset benchmark partition (`Set A` vs. `Set B`)** — dataset-level tuning (seen) vs. hold-out (unseen) sets for methods that tune hyperparameters or adapt across tasks.

---

## 1. Per-Dataset `train` / `val` / `test` Splits

### How Splits Are Created (Stage 1)

During preprocessing (`pipeline.py`), every dataset is partitioned according to `download_and_preprocessing.train_val_test_split` in [`configs/pipeline_config.yaml`](../configs/pipeline_config.yaml), which defaults to **`25:25:50`** (25% `train`, 25% `val`, 50% `test`). Each dataset's `write_image_meta_data_csv(...)` writes the assigned `split` label (`train`, `val`, or `test`) for every sample into `dataset_<N>/image_meta_data.csv`.

Where applicable, dataset classes enforce domain-appropriate grouping or stratification when assigning splits:
- **Subject-level isolation** on medical datasets (e.g., all OCT slices from a subject stay in the same split in `dme_duke_seg` / `dme_duke_edge`; one representative slice per subject in `ixi_*`) to prevent patient/subject leakage.
- **Stratified splitting** by dominant foreground class or metadata bins where class/severity metadata is available (e.g., `dram`, `dme_duke_seg`).

### Strict Same-Split Context Isolation

Every context-set CSV produced in Stage 1 (`random_context_set.csv`, `non_random_context_set.csv`, and `easy_split[_<task>].csv`) selects support pairs **strictly from the same split as the query image** (excluding the query itself):

- Queries in `train` only draw contexts from `train`.
- Queries in `val` only draw contexts from `val`.
- Queries in `test` only draw contexts from `test`.

This guarantees zero cross-split leakage between `train`/`val` and `test`, even when CLIP-based retrieval (`easy_split`) or class/overlap-aware selection (`non_random_context_set`) is used.

### How `train`, `val`, and `test` Are Used (Stage 2)

| Split | Share | Intended Role |
| :--- | :---: | :--- |
| **`train`** | 25% | Training, fine-tuning, or test-time adaptation for methods that learn or adapt on benchmark data. |
| **`val`** | 25% | Hyperparameter tuning, prompt/template selection, and early stopping without touching `test`. |
| **`test`** | 50% | Final held-out evaluation and headline benchmark reporting. |

**Off-the-shelf (zero-shot) vs. adapted methods:**
- All evaluated baseline models in VIBE are run **training-free / zero-shot** on the benchmark datasets.
- The default configs under [`configs/01-shot/`](../configs/01-shot/) specify `splits: ["train", "val", "test"]`, so `pipeline_2.py` evaluates and logs metrics **separately per split** under:
  ```text
  <predictions_root>/<model>/<dataset>/<split>/<task>/<task_mode>/ctx_<N>/
  ```
- Standalone VLM prompt generation evaluates `splits: ["test"]` by default.
- **Protocol rule:** When comparing an adapted or tuned method against zero-shot baselines, tune/adapt only on `train` and `val` and report final numbers strictly on **`test`**. Never mix metrics across splits.

To restrict any Stage 2 config to specific splits, edit the `splits:` list under the dataset or task entry in its YAML config (passed as `split_filter` to `VicLDatasetFromCSV`):

```yaml
datasets:
  suim:
    root: "/path/to/dataset"
    splits: ["test"]   # or ["train", "val", "test"]
```

---

## 2. Context-Selection Splits (`random` vs. `easy`)

Within each `train` / `val` / `test` split, Stage 1 builds up to three context CSVs (all sharing the columns `query_image_index`, `query_split`, `context_image_indices`):

- **`random_context_set.csv` (random split):** Uniformly sampled same-split contexts (`seed: 42`). Used by default for tasks without class/keypoint/overlap alignment.
- **`non_random_context_set.csv`:** Class-, keypoint-, or overlap-aware same-split contexts used by default for `segmentation`, `keypoint-detection`, and `object-detection`.
- **`easy_split[_<task>].csv` (easy split):** CLIP-retrieved nearest-neighbor same-split contexts (top-$k$ by cosine similarity on task-appropriate input renderings, e.g., grayscale for colorization, noisy for denoising, masked for inpainting) for reproducing the context-sensitivity experiments in the appendix.

By default, Stage 2 configs under [`configs/01-shot/`](../configs/01-shot/) use the standard (`random` / `non_random`) contexts. To evaluate with the CLIP-retrieved easy split, set `use_arbitrary_context: true` in the config.

---

## 3. Cross-Dataset Tuning / Hold-Out Partition (`Set A` vs. `Set B`)

When evaluating methods that tune hyperparameters or adapt **across datasets/tasks** (such as test-time fine-tuning), evaluating on the same datasets used for tuning can overstate cross-domain generalization. VIBE therefore defines a balanced, **dataset-grouped** partition of all 14 datasets (22 merged task entries across 34 dataset–task combinations) into:

- **Set A (tuning / seen — 7 datasets, 11 task entries):** `AP_10K`, `ATLANTIS`, `DME_DUKE`, `IXI`, `LLVIP`, `NYU_DEPTH_V2`, `SEA_THRU`
- **Set B (hold-out / unseen — 7 datasets, 11 task entries):** `CALTECH_BIRDS`, `CDD`, `DEEP_CRACK`, `DRAM` (`DRAM_LABELED`), `OPEN_THERMAL_POSE`, `RORDMini`, `SUIM`

All tasks belonging to the same dataset are kept in the same set so no dataset leaks across Set A and Set B. The partition is chosen by exhaustive search over valid dataset-grouped splits to minimize the Jensen–Shannon Divergence ($\text{JSD} \approx 0.00066$) between the cross-set (Set A × Set B) CLIP ViT-B/32 task-pair similarity distribution and the full benchmark similarity distribution.

### Reproducing the Set A / Set B Split

The scripts for computing task-pair CLIP embeddings and reproducing the split search live under [`scripts/`](../scripts/):

1. Compute per-task CLIP embeddings and `similarity_matrix.csv` with [`scripts/run_clip_similarity.py`](../scripts/run_clip_similarity.py):
   ```bash
   python scripts/run_clip_similarity.py --root_dir <project_root> --embed_dir <embed_dir> --help
   ```
2. Run [`scripts/split_methodology.ipynb`](../scripts/split_methodology.ipynb) to merge multi-subtask entries (CDD, IXI), perform the exhaustive JSD search, and inspect the resulting Set A / Set B partition and per-entry difficulty diagnostics.
