"""Prompt generation for VIBE's text-conditioned baselines.

One script per text family; every family writes task-suffixed columns into the
dataset's ``image_meta_data.csv`` and ``pipeline_2.py`` reads them back by
column name, so the WRITE column and the READ column must agree exactly:

    <family>_<kind>_ctx1_<task>[_<corruption>]       kind = easy|random

    generate_analogist_prompts.py    analogist_prompt_*      (caption of B')
    generate_improv_prompts.py       improv_prompt_*         (grid-level caption, right-hand phrase only)

``kind`` comes from the run's context regime and is decided in ONE place --
``generate_analogist_prompts._prompt_kind`` -- which every family reaches
through ``specs_from_config``, and which ``pipeline_2._load_analogist_prompts``
mirrors on the read side. Keep those two in step or a run silently conditions
on another regime's text.

Run them from the repo root, e.g.

    python prompt_generation/generate_analogist_prompts.py --config configs/01-shot/SUIM_*.yaml
    python prompt_generation/generate_improv_prompts.py --config configs/01-shot/SUIM_*.yaml --kinds easy

The scripts put this folder and the repo root on sys.path themselves, so any
CWD works.
"""
