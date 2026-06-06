# Multimodal Social Simulation Data Pipeline

This repository builds multimodal social-simulation benchmark data from scripts, subtitles, video frames, character references, and LLM/image-editing outputs.

## Final Outputs

The final benchmark artifacts are outside this `data_pipline` code directory:

- Base scenario assets: `dataset_root/base_scenarios/scenario_collection`
- Final benchmark file: `dataset_root/benchmark_dataset/data.json`

`benchmark_dataset/data.json` is the final consumable dataset. Each record contains text, characters, roles, personality/behavior settings, goals, emotions, and image paths. Image paths are relative to:

`dataset_root`

Example:

```json
{
  "base_json_path": "base_scenarios/scenario_collection/scenario_001/base.json",
  "group_image": "base_scenarios/scenario_collection/scenario_001/edit/group.png",
  "group_image_labeled": "base_scenarios/scenario_collection/scenario_001/edit/group_labeled.png"
}
```

## Pipeline Overview

1. Scenario construction
   - Split episode scripts into scene-level scenarios.
   - Main code: `src/raw_pipeline/script_alignment.py`

2. Script-subtitle alignment
   - Match scenario dialogue to subtitle windows with semantic similarity and BM25.
   - Run an LLM pass to verify and select reliable subtitle time ranges.
   - Main code: `src/raw_pipeline/script_alignment.py`

3. Video alignment and keyframes
   - Segment full videos.
   - Merge subtitle-aligned ranges with video segments.
   - Clip scenario videos and extract keyframes with TransNetV2.
   - Main code: `src/raw_pipeline/video_keyframes.py`

4. Character and image selection
   - Use character references, InsightFace, YOLO, and matching rules to select group frames and individual images.
   - Merge scenario-level character summaries into aligned scenario records.
   - Compute high-quality raw scenario indices.
   - Output valid raw scenarios under `valid_scenario/`.
   - Main code: `src/raw_pipeline/character_metadata.py`, `src/raw_pipeline/visual_assets.py`

5. Base scenario generation
   - Classify dialogue type and roles.
   - Generate edited character identities and appearances.
   - Edit group and individual images.
   - Build final `base.json` records and image assets under `dataset_root/base_scenarios/scenario_collection`.
   - Main code: `src/base_scenarios/dialog_type_classification.py`, `src/base_scenarios/character_metadata_generation.py`, `src/base_scenarios/image_editing.py group`, `src/base_scenarios/image_editing.py postprocess`, `src/base_scenarios/image_editing.py individual`, `src/base_scenarios/base_json_builder.py`

6. Benchmark construction
   - Allocate personality/conflict-risk profiles.
   - Generate character goals and emotions.
   - Optionally run goal quality-control.
   - Final data is assembled into `dataset_root/benchmark_dataset/data.json`.
   - Main code: `src/bench/personality_sampling.py`, `src/bench/goal_generation.py`, `src/bench/goal_quality_review.py`

## Important Commands

Validate the final benchmark:

```bash
cd coding/data_pipline
python -m src.bench.benchmark_validation
```

Compile-check the source tree:

```bash
python -m compileall src
```

## Configuration

Common paths are centralized in:

`src/config/paths.py`

API configuration is read from environment variables in:

`src/config/api.py`

Expected variables:

- `OPENAI_API_KEY` or `GPT_IMAGE_API_KEY`
- `OPENAI_BASE_URL` or `GPT_IMAGE_BASE_URL`
- `DEEPSEEK_API_KEY` for `src/base_scenarios/dialog_type_classification.py`
- `DEEPSEEK_BASE_URL` when a non-default provider endpoint is needed

Do not commit API keys into source files.

## Current Cleanup Policy

The codebase has been reduced to the active pipeline and validation utilities. Generated final benchmark artifacts are intentionally kept outside this code directory.

Before any further cleanup, run:

```bash
python -m src.bench.benchmark_validation
```

The validator must report `errors: 0`.

## Notes

- `scenario_keyframes/` and `valid_scenario/` are intermediate/generated data.
- `compared_script_subtitle/` contains script-subtitle alignment and merged character metadata.
- `docs/PIPELINE.md` gives a more detailed artifact contract.
