# Multimodal Social Simulation Data Pipeline

This document records the canonical pipeline and the final artifact contract.
Paths are anchored at:

- Data pipeline code and intermediate data: `../data_pipline`
- Benchmark artifacts: `dataset_root`

## Final Artifacts

The final benchmark file is:

`dataset_root/benchmark_dataset/data.json`

Each record in `benchmark_dataset/data.json` must contain all information needed by the downstream benchmark runner, including:

- Scenario ids: `id`, `source_scenario`, `dialog_type`, `conflict_risk`
- Scenario text: `background`, `description`
- Character metadata: `character`, `character_roles`, `individual_informations`
- Goals and affect: `goals`, `emotions`, `emotion_descriptions`, optional `bdi_risk`
- Image pointers: `base_json_path`, `group_image`, `group_image_labeled`, `individual_images`

Image and base JSON paths in the final bench should be relative to:

`dataset_root`

For example:

`base_scenarios/scenario_collection/scenario_001/edit/group.png`

The corresponding base scenario folders live under:

`dataset_root/base_scenarios/scenario_collection/scenario_001/`

## Canonical Flow

1. Script scenario construction
   - `src/raw_pipeline/script_alignment.py`
   - Input: source scripts
   - Output: scene JSON with `scenarios`

2. Script-subtitle alignment
   - `src/raw_pipeline/script_alignment.py`
   - `src/raw_pipeline/script_alignment.py`
   - Output: LLM-checked subtitle time ranges

3. Video segment alignment
   - `src/raw_pipeline/video_keyframes.py`
   - `src/raw_pipeline/video_keyframes.py`
   - Output: scenario-level `video_segment`

4. Keyframe extraction
   - `src/raw_pipeline/video_keyframes.py`
   - `src/raw_pipeline/video_keyframes.py`
   - Output: keyframes under `data_pipline/scenario_keyframes/scenario_collection`

5. Character/image selection and valid raw scenario construction
   - Current retained chain: `character_metadata.py`, `visual_assets.py`
   - Output: `data_pipline/valid_scenario/{episode}/sceneXX_scenarioYY/`

6. Base scenario generation
   - `src/base_scenarios/dialog_type_classification.py`
   - `src/base_scenarios/character_metadata_generation.py`
   - `src/base_scenarios/image_editing.py group`
   - `src/base_scenarios/image_editing.py postprocess`
   - `src/base_scenarios/image_editing.py individual`
   - `src/base_scenarios/base_json_builder.py`
   - Output: `dataset_root/base_scenarios/scenario_collection/.../base.json` plus edited images

7. Benchmark construction
   - `src/bench/personality_sampling.py`
   - `src/bench/goal_generation.py`
   - `src/bench/goal_quality_review.py`
   - Final output: `dataset_root/benchmark_dataset/data.json`

## Validation

Run this before and after refactors:

```bash
cd coding/data_pipline
python -m src.bench.benchmark_validation
```

The validator checks that the final JSON is a list, required fields are present, ids are unique, and every `base_json_path`, `group_image`, `group_image_labeled`, and `individual_images` path resolves under the configured dataset root.

## Cleanup Policy

Generated benchmark artifacts are not deleted by code cleanup.
Code should live under `src/`; data directories such as `valid_scenario/`,
`scenario_keyframes/`, and `compared_script_subtitle/` should not contain
pipeline scripts.
