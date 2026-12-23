# VIBE: Visual In-Context BEnchmark

[![arXiv](https://img.shields.io/badge/arXiv-2606.10967-EB008B.svg)](https://arxiv.org/abs/2606.10967)
[![Project Page](https://img.shields.io/badge/Project-Page-00ADEF.svg)](https://seeall-research.github.io/visual-in-context-benchmark)
[![Code](https://img.shields.io/badge/GitHub-Code-008080.svg?logo=github)](https://github.com/SEEALL-research/visual-in-context-benchmark)
[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-FF8000.svg)](https://iclr.cc/Conferences/2027)

## Overview

**VIBE** is a benchmark for **Visual In-Context Learning (VICL)** that evaluates 8 heterogeneous VICL models across 14 datasets, six visual domains and multiple task groups by reformulating every task as an **image-to-image** encoding.

<p align="center">
  <img src="./imgs/vibe.svg" width="90%">
</p>

## Problem Setting

Existing VICL evaluations are fragmented across datasets, prompt formats and metrics, making cross-model comparison unreliable. VIBE provides a unified, reproducible evaluation protocol through a **two-stage pipeline**: Stage 1 (`pipeline.py`) preprocesses datasets into a standard layout, which is needed for the following evaluation stage. Stage 2 (`pipeline_2.py`) is responsible for running model inference and evaluation.

## Task Coverage

### Task Groups

VIBE organizes its tasks into three task groups (color-coded in the figure below):

- **Perception & Localization:** semantic segmentation, edge detection, depth estimation, object detection, keypoint detection
- **Restoration & Enhancement:** inpainting, denoising, colorization, artifact removal
- **Manipulation & Transformation:** modality transfer, geometric transformation (flip, rotation), object removal

<p align="center">
  <img src="./imgs/VIBE_task_groups.svg" width="90%">
</p>

### Online & Offline Tasks in VIBE

VIBE handles both **offline tasks** (precomputed ground-truth targets) and **online tasks** (created on the fly) uniformly:

**Offline Tasks**
- Edge detection
- Keypoint detection
- Object detection
- Artifact removal
- Object removal
- Modality transfer

**Online Tasks**
- Segmentation
- Depth estimation
- Denoising
- Inpainting
- Colorization
- Flip
- Rotation

## Installation

Each stage and model requires its own environment due to incompatible dependencies.

| Environment | File in `envs/` | Setup Tool |
|---|---|---|
| Preprocessing | `preprocess.yaml` | conda |
| Painter | `painter.yaml` | conda |
| MAE-VQGAN | `maevqgan.yaml` | conda |
| LVM | `lvm.yaml` | conda |
| PromptDiffusion | `promptdiffusion.yaml` | conda |
| SDVICL | `sdvicl.yaml` | conda |
| DeLVM | `lvm.yaml` | conda |
| Analogist | `analogist.yaml` | conda |
| IMProv | `improv.yaml` | conda |
| Prompt Generation (Qwen3-VL-8B) | `qwen3vl_vllm.yaml` | conda |

## Running

<p align="center">
  <img src="./imgs/vibe_pipeline.svg" width="95%">
</p>

1. **Download manual datasets:** Place any manually-downloaded datasets under `<downloads_dir>/<dataset_name>/` (see the [Datasets](#datasets) table below; full task/knob details are in [`configs/pipeline_config.yaml`](configs/pipeline_config.yaml)).

2. **Preprocess all datasets** which are listed under [`configs/pipeline_config.yaml`](configs/pipeline_config.yaml) (in the `preprocess` environment):

```bash
python pipeline.py \
    --output_dir <project_root> \
    --config configs/pipeline_config.yaml \
    --download_dir <downloads_dir>
```

3. *(Optional)* **Precompute per-sample VLM text prompts** for Analogist / IMProv (requires `vLLM` + `Qwen/Qwen3-VL-8B-Instruct`; respects `HF_HOME`):

```bash
python prompt_generation/generate_analogist_prompts.py --config configs/01-shot/*.yaml
python prompt_generation/generate_improv_prompts.py --config configs/01-shot/*.yaml
```

4. **Run inference & evaluation** (activate the target model's environment, then run all 01-shot configs which are under [`configs/01-shot/`](configs/01-shot/*)):

```bash
for config in configs/01-shot/*.yaml; do
    python pipeline_2.py \
        --model <model_name> \
        --config "$config" \
        --project_root <project_root> \
        --weights_dir <weights_dir> \
        --output_dir <predictions_root>
done
```

### Model Weights & Cache Locations

- **Auto-download into `--weights_dir` (or `repo_root`):** `MAEVQGAN`, `Painter`, `LVM`, `PromptDiffusion`, `SDVICL`
- **Auto-download into HuggingFace cache (`~/.cache/huggingface`):** Models `IMPROV` and `ANALOGIST` are downloaded directly from Hugging Face, along with CLIP for retrieval and similarity (for reproducing context-sensitivity experiments from the appendix) and `Qwen3-VL-8B-Instruct` (used for prompt generation). You can set `export HF_HOME=/path/to/hf_cache` to redirect this cache.
- **Manual download (`DeLVM`):** Download and extract the weights under `--weights_dir`:
  - `LLaMA-1b-hf` ([OneDrive](https://unisyd-my.sharepoint.com/:u:/g/personal/han_wu_sydney_edu_au/EQx8q3DvqP1CqOddm0aYN4wBBywVAOSvyB1P12ItzuNDmw?e=uOkUnP) · [Baidu Disk](https://pan.baidu.com/s/12oI_TOVHtbhriM1Bu1TXmw?pwd=1234)) → place extracted files (`config.json`, `pytorch_model.bin`, `modeling_internlm.py` and more) in `<weights_dir>/delvm/1b/`
  - `vqgan-f16-8192-laion` ([Google Drive](https://drive.google.com/drive/folders/1CyucT_QOArUH_Au8dfzRSwseyiCGserF)) → place the zip or extracted files (`config.json`, `pytorch_model.bin`) in `<weights_dir>/vqgan-f16-8192-laion/`

Run `python pipeline.py --help` and `python pipeline_2.py --help` for the full argument reference.

### Outputs

**Stage 1 (`pipeline.py`)** — preprocessed datasets under `<project_root>/`:

```text
<project_root>/
└── dataset_<N>/
    ├── dataset_id.txt                    # dataset registry key
    ├── images_<N>_0/                     # input / query images
    ├── images_<N>_<T>/                   # offline task targets (e.g., segmentation, depth, edges)
    ├── image_meta_data.csv               # per-image splits, metadata & optional VLM prompt columns
    ├── random_context_set.csv            # randomly sampled contexts (random split)
    ├── non_random_context_set.csv        # class/keypoint/overlap-aware contexts (where applicable)
    ├── easy_split[_<task>].csv           # CLIP-retrieved contexts (easy split)
    └── class_names.csv                   # class ID mapping (segmentation datasets)
```

**Replication of context-sensitivity experiments in the appendix:** We use the term “easy split” for context–query pairs close in CLIP space and “random split” for randomly sampled contexts for the query. By default, our provided inference configs under [`configs/01-shot/`](configs/01-shot/) use the random split; to evaluate a method with the easy contexts tailored to each query, set `use_arbitrary_context: true` in the config. For full details on how `train`/`val`/`test` splits, context sets, and the Set A / Set B tuning/hold-out partition work, see [SPLITS.md](./docs/SPLITS.md).

**Optional Prompt Generation (`prompt_generation/`)**: appends per-task prompt columns directly to `dataset_<N>/image_meta_data.csv` (automatically loaded by `pipeline_2.py` for Analogist / IMProv):

```text
<project_root>/dataset_<N>/image_meta_data.csv
├── analogist_prompt_{easy|random}_ctx1_<task>
└── improv_prompt_{easy|random}_ctx1_<task>
```

**Stage 2 (`pipeline_2.py`)** — evaluation results under `<predictions_root>/`:

```text
<predictions_root>/
└── <model>/
    └── <dataset>/
        └── <split>/
            └── <task>/
                └── <task_mode>/          # such as changing color to grayscale segmentation map
                    └── ctx_<N>/
                        ├── *_metrics.csv # incremental per-sample metrics
                        └── *.png         # sampled qualitative predictions, targets
```

Because results are organized by `<task_mode>`, you can freely vary task configurations (e.g., RGB vs. grayscale segmentation targets, rotation angle, or noise level) to run experiments without overwriting previous outputs.

## Datasets

The **code identifier** is the registry key used in YAML configs and as the folder name under `<downloads_dir>/`. Datasets marked as manual must be placed there before running Stage 1.

| Display name        | Code identifier     | Domain                         | Automatic download |
| ------------------- | ------------------- | ------------------------------ | :----------------: |
| DRAM                | `dram`              | Arts, Aesthetics & Photography | :x: no — manual download required — place `DRAM_processed.zip` under `<downloads_dir>/dram` |
| CDD                 | `cdd`               | Arts, Aesthetics & Photography | :white_check_mark: yes — automatic download available |
| DUKE (segmentation) | `dme_duke_seg`      | Medical & Biomedical           | :white_check_mark: yes — automatic download available |
| DUKE (edge)         | `dme_duke_edge`     | Medical & Biomedical           | :white_check_mark: yes — automatic download available |
| IXI (axial)         | `ixi_axial`         | Medical & Biomedical           | :white_check_mark: yes — automatic download available |
| IXI (coronal)       | `ixi_coronal`       | Medical & Biomedical           | :white_check_mark: yes — automatic download available |
| IXI (sagittal)      | `ixi_sagittal`      | Medical & Biomedical           | :white_check_mark: yes — automatic download available |
| ATLANTIS            | `atlantis`          | Underwater & Aquatic           | :white_check_mark: yes — automatic download available |
| SUIM                | `suim`              | Underwater & Aquatic           | :white_check_mark: yes — automatic download available |
| Sea-thru            | `sea_thru`          | Underwater & Aquatic           | :x: no — manual download required — place `seathru-dataset.zip` under `<downloads_dir>/sea_thru` (Kaggle login required) |
| NYU Depth V2        | `nyu_depth_v2`      | Indoor & Structural            | :white_check_mark: yes — automatic download available |
| DeepCrack           | `deep_crack`        | Indoor & Structural            | :white_check_mark: yes — automatic download available |
| OpenThermalPose     | `open_thermal_pose` | Object & Human-Centric         | :white_check_mark: yes — automatic download available |
| LLVIP               | `llvip`             | Object & Human-Centric         | :white_check_mark: yes — automatic download available |
| RORD mini           | `rord_mini`         | Object & Human-Centric         | :x: no — manual download required — place zip file under `<downloads_dir>/rord_mini` |
| Caltech Birds       | `caltech_birds`     | Wildlife & Animal-Centric      | :white_check_mark: yes — automatic download available |
| AP10K               | `ap_10k`            | Wildlife & Animal-Centric      | :white_check_mark: yes — automatic download available |

Tasks per dataset and all preprocessing knobs are documented in [`configs/pipeline_config.yaml`](configs/pipeline_config.yaml).

## Evaluated Models

| Model           | `--model` value   | Paper / Code | Weights | License |
| --------------- | ----------------- | ------------ | ------- | ------- |
| MAE-VQGAN       | `MAEVQGAN`        | [Paper](https://arxiv.org/abs/2209.00647) · [Code](https://github.com/amirbar/visual_prompting) | [VQGAN_f16_1024](https://heibox.uni-heidelberg.de/d/8088892a516d4e3baf92/?p=%2F) · [MAE-VQGAN (ViT-L)](https://drive.google.com/file/d/130vNSlqg3faHzVGGh_vkeUUh-2uVX3se/view?usp=sharing) | **Code:** Unspecified (MAE components are CC-BY-NC 4.0). **Weights:** MAE-VQGAN is Unspecified; VQGAN is MIT. |
| Painter         | `Painter`         | [Paper](https://arxiv.org/abs/2212.02499) · [Code](https://github.com/baaivision/Painter) | [Painter-ViT-L](https://huggingface.co/BAAI/Painter/blob/main/painter_vit_large.pth) | **Code:** MIT. **Weights:** Painter is MIT (MAE pretraining backbone is CC-BY-NC 4.0). |
| LVM             | `LVM`             | [Paper](https://arxiv.org/abs/2312.00785) · [Code](https://github.com/ytongbai/LVM) | [LVM](https://huggingface.co/Emma02/LVM_ckpts) · [VQVAE](https://huggingface.co/Emma02/vqvae_ckpts) | **Code:** Apache 2.0. **Weights:** LVM and VQVAE are Apache 2.0 (VQVAE originates from aMUSEd, OpenRAIL++). |
| DeLVM           | `DELVM`           | [Paper](https://arxiv.org/abs/2402.04841) · [Code](https://github.com/ggjy/DeLVM) | [vqgan-f16-8192-laion](https://drive.google.com/drive/folders/1CyucT_QOArUH_Au8dfzRSwseyiCGserF) · LLaMA-1b-hf ([OneDrive](https://unisyd-my.sharepoint.com/:u:/g/personal/han_wu_sydney_edu_au/EQx8q3DvqP1CqOddm0aYN4wBBywVAOSvyB1P12ItzuNDmw?e=uOkUnP) · [Baidu Disk](https://pan.baidu.com/s/12oI_TOVHtbhriM1Bu1TXmw?pwd=1234)) | **Code:** MIT (InternLM and OpenMUSE components are Apache 2.0). **Weights:** LLaMA-1b-hf is MIT; VQGAN is Unspecified. |
| PromptDiffusion | `PromptDiffusion` | [Paper](https://arxiv.org/abs/2305.01115) · [Code](https://github.com/Zhendong-Wang/Prompt-Diffusion) | [PromptDiffusion](https://huggingface.co/zhendongw/prompt-diffusion/resolve/main/network-step%3D04999.ckpt) | **Code:** Apache 2.0. **Weights:** Apache 2.0 (inherits CreativeML Open RAIL-M from SD v1.5). |
| SDVICL          | `SDVICL`          | [Paper](https://arxiv.org/abs/2508.09949) · [Code](https://github.com/garibida/cross-image-attention/tree/main) ([Our unofficial reimplementation](models/sdvicl/sdvicl_reimplementation/) based on this codebase) | [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | **Code:** MIT. **Weights:** Stable Diffusion v1.5 is CreativeML Open RAIL-M. |
| Analogist       | `ANALOGIST`       | [Paper](https://arxiv.org/abs/2405.10316) · [Code](https://github.com/edward3862/Analogist) | [SD Inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) | **Code:** MIT. **Weights:** SD Inpainting is CreativeML Open RAIL-M. |
| IMProv          | `IMPROV`          | [Paper](https://arxiv.org/abs/2312.01771) · [Code](https://github.com/xvjiarui/IMProv) | [IMProv-v1-0](https://huggingface.co/xvjiarui/IMProv-v1-0) | **Code:** Unspecified. **Weights:** IMProv is Unspecified (VQGAN component is MIT). |
| Naive baselines | `NAIVE`           | — | — | VIBE (repository license) |

Model wrappers live under [model_utils/](model_utils/). The `--model` flag is case-insensitive.

## Extending VIBE

See [EXTENDING.md](./docs/EXTENDING.md) for instructions on adding new datasets and models.

## Original Dataset Publications

This project utilizes the following publicly available datasets. Please cite the original authors if you use these resources.

| Dataset | Citation | Link |
| :--- | :--- | :--- |
| **DUKE** | Srinivasan et al., 2014 | [Paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4206325/) |
| **IXI** | Brain Development Org | [Dataset](https://brain-development.org/ixi-dataset) |
| **ATLANTIS** | Erfani et al., 2022 | [Paper](https://doi.org/10.1016/j.envsoft.2022.105333) |
| **SUIM** | Islam et al., 2020 | [Paper](https://ieeexplore.ieee.org/abstract/document/9340821/) |
| **Sea-Thru** | Akkaynak & Treibitz, 2019 | [Paper](https://openaccess.thecvf.com/content_CVPR_2019/html/Akkaynak_Sea-Thru_A_Method_for_Removing_Water_From_Underwater_Images_CVPR_2019_paper.html) |
| **NYU Depth V2** | Silberman et al., 2012 | [Paper](https://link.springer.com/chapter/10.1007/978-3-642-33715-4_54) |
| **DeepCrack** | Liu et al., 2019 | [Paper](https://www.sciencedirect.com/science/article/pii/S0925231219300566) |
| **DRAM** | Cohen et al., 2022 | [Paper](https://arxiv.org/abs/2203.03238) |
| **CDD** | Guo et al., 2024 | [Paper](https://link.springer.com/chapter/10.1007/978-3-031-72655-2_15) |
| **OpenThermalPose** | Kuzdeuov et al., 2024 | [Paper](https://doi.org/10.1109/FG59268.2024.10581992) |
| **LLVIP** | Jia et al., 2021 | [Paper](https://arxiv.org/abs/2108.10831) |
| **RORD** | Sagong et al., 2022 | [Paper](https://pdf-files.bmvc2022.org/0542.pdf) |
| **Caltech Birds** | Wah et al., 2011 | [Dataset](https://www.vision.caltech.edu/datasets/cub_200_2011/) |
| **AP-10K** | Yu et al., 2021 | [Paper](https://arxiv.org/abs/2108.12617) |

## Acknowledgements

VIBE builds on the following open-source codebases and pretrained models, which we vendor (with light adaptation) under [models/](models/), wrap under [model_utils/](model_utils/) or use for prompt generation under [prompt_generation/](prompt_generation/). We acknowledge and thank the original authors for releasing their work.

| Codebase / Model | Source | Used for |
| :--- | :--- | :--- |
| **MAE-VQGAN** | [amirbar/visual_prompting](https://github.com/amirbar/visual_prompting) | MAE-VQGAN model, vendored under [models/mae_vqgan/](models/mae_vqgan/) |
| **Painter** | [baaivision/Painter](https://github.com/baaivision/Painter) | Painter model, vendored under [models/painter/Painter/](models/painter/Painter/) |
| **LVM** | [ytongbai/LVM](https://github.com/ytongbai/LVM) | Large Vision Model, vendored under [models/lvm/LVM/](models/lvm/LVM/) |
| **DeLVM** | [ggjy/DeLVM](https://github.com/ggjy/DeLVM) | Data-efficient LVM, vendored under [models/de_lvm/DeLVM/](models/de_lvm/DeLVM/) |
| **Prompt-Diffusion** | [Zhendong-Wang/Prompt-Diffusion](https://github.com/Zhendong-Wang/Prompt-Diffusion) | PromptDiffusion model and ControlNet annotators, vendored under [models/prompt_diffusion/Prompt-Diffusion/](models/prompt_diffusion/Prompt-Diffusion/) |
| **cross-image-attention** | [garibida/cross-image-attention](https://github.com/garibida/cross-image-attention) | Basis for our SDVICL reimplementation under [models/sdvicl/sdvicl_reimplementation/](models/sdvicl/sdvicl_reimplementation/) |
| **Analogist** | [edward3862/Analogist](https://github.com/edward3862/Analogist) | Analogist model, vendored under [models/analogist/Analogist/](models/analogist/Analogist/) |
| **IMProv** | [xvjiarui/IMProv](https://github.com/xvjiarui/IMProv) | IMProv model, vendored under [models/improv/IMProv/](models/improv/IMProv/) |
| **Qwen3-VL-8B-Instruct** | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Pretrained VLM weights used for offline text-prompt generation for Analogist and IMProv under [prompt_generation/](prompt_generation/) |

Vendored codebases retain their original `LICENSE` files inside their respective subdirectories. Their upstream dependencies (e.g., MAE, ControlNet, Stable Diffusion, OpenLLaMA, InternLM) are acknowledged transitively through those licenses.

We also would like to acknowledge the following Python packages in particular, as we make substantial use of them in our implementation of the VIBE-toolkit:

- [PyTorch](https://pytorch.org/)
- [torchvision](https://docs.pytorch.org/vision/stable/index.html)
- [Diffusers](https://github.com/huggingface/diffusers)
- [Transformers](https://github.com/huggingface/transformers)
- [Hugging Face Hub](https://github.com/huggingface/huggingface_hub)
- [vLLM](https://github.com/vllm-project/vllm)
- [OpenCLIP](https://github.com/mlfoundations/open_clip)
- [timm](https://github.com/huggingface/pytorch-image-models)
- [LPIPS](https://github.com/richzhang/PerceptualSimilarity)
- [einops](https://github.com/arogozhnikov/einops)
- [NumPy](https://numpy.org/)
- [SciPy](https://scipy.org/)
- [Pandas](https://pandas.pydata.org/)
- [scikit-learn](https://scikit-learn.org/stable/index.html)
- [scikit-image](https://scikit-image.org/)
- [Pillow](https://python-pillow.org/)
- [opencv-python](https://pypi.org/project/opencv-python/)
- [Matplotlib](https://matplotlib.org/)
- [NiBabel](https://nipy.org/nibabel/)
- [h5py](https://docs.h5py.org/en/stable/index.html)

## Citation

If you find VIBE useful in your research, please cite:

```bibtex
@inproceedings{halady2027quo,
  title     = {Quo Vadis, Visual In-Context Learning? A Unified Benchmark Across Domains and Tasks},
  author    = {Pradnya Halady and Jiale Wei and Zdravko Marinov and Alexander Jaus and Simon Rei{\ss}},
  booktitle = {The Fifteenth International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=q7xUYM0Ucb}
}
```

Please also cite the original dataset and model papers listed above.

## License

The VIBE toolkit is released under the [MIT License](LICENSE). Third-party code vendored under [`models/`](models/) and externally downloaded model weights remain governed by their respective original licenses (see [Evaluated Models](#evaluated-models)).
