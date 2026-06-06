<div align="center">

# AgentViSS

### Can Agents Read the Room?

**Benchmarking Visual Social Intelligence in Multimodal Simulation**

AgentViSS is a code package for constructing, simulating, and evaluating
vision-grounded multi-agent social interactions. It asks whether agents can use
visible social cues such as facial expression, posture, gaze, and affective
change to guide what they say and how they manage an evolving interaction.

`data construction` | `BDI-Risk role goals` | `stateful simulation` | `LLM-as-judge evaluation`

</div>

---

## Overview

This repository contains the cleaned code release for the paper
**Can Agents Read the Room? Benchmarking Visual Social Intelligence in
Multimodal Simulation**.

AgentViSS evaluates more than role-play consistency. Each simulation context
combines textual scenario context, role profiles, initial affective states,
visual evidence, and role-level social goals. The simulator then rolls out a
multi-turn interaction and the evaluation code judges whether each role
completed its assigned social tasks.

| Component | In the paper | In this repository |
|---|---|---|
| Grounded scenario assets | Script, subtitle, video, group-image, and role-portrait alignment | `data_pipline/` |
| Structured role design | Role attributes, BDI-Risk goals, and four social task dimensions | `scenario_goal_build/` |
| Stateful simulation | Multi-agent interaction with evolving dialogue, affective states, and visual states | `simulation/` |
| Task completion scoring | LLM judge ensemble over role-level task traces | `eval/` |

## Benchmark Snapshot

| Item | Value |
|---|---|
| Scenarios | `240` |
| Conflict levels | `high`, `medium`, `low` with `80` scenarios each |
| Dialogue types | information-seeking, deliberation, persuasion, eristic |
| Role instances | `585` |
| Role-task instances | `2,340` |
| Main simulation length | `15` turns |
| Evaluation labels | `Achieved`, `Partially Achieved`, `Not Achieved` |

The four role-level task dimensions are:

- **Expression**: whether the role follows the assigned information-expression strategy.
- **Characteristic**: whether the role follows the assigned conflict-handling stance.
- **Interaction Regulation**: whether the role adapts to other participants' verbal and non-verbal states.
- **Interaction Outcome**: whether the role helps produce the intended social result involving other participants.

## Repository Layout

```text
.
+-- README.md
+-- data_pipline/
|   +-- README.md
|   +-- docs/
|   +-- src/
+-- scenario_goal_build/
|   +-- config/
|   +-- goal_build/
|   +-- llm/
|   +-- prompt_templates/
|   +-- scenario_build/
|   +-- utils/
+-- simulation/
|   +-- README.md
|   +-- editor_server.py
|   +-- main.py
|   +-- prompt_templates/
|   +-- run_simulation.py
|   +-- src/
+-- eval/
    +-- config/
    +-- eval_goals_update/
    +-- llm/
    +-- process_profile/
    +-- prompt_templates/
    +-- utils/
```

Generated datasets, raw media, model weights, API keys, service endpoints,
simulation traces, judge outputs, and machine-specific caches are intentionally
not included.

## Pipeline

```mermaid
flowchart LR
    A[Scripts / subtitles / videos] --> B[data_pipline]
    B --> C[Grounded scenario assets]
    C --> D[scenario_goal_build]
    D --> E[BDI-Risk role tasks]
    E --> F[simulation]
    F --> G[Multi-turn traces]
    G --> H[eval]
    H --> I[Task completion scores]
```

### 1. Data Pipeline

`data_pipline/` constructs benchmark-ready scenario assets from source scripts,
subtitles, video segments, character references, and edited images.

Main stages:

1. Split scripts into scenario-level units.
2. Align script segments to subtitle timestamps and video clips.
3. Select keyframes, group images, and individual role portraits.
4. Generate edited visual assets and `base.json` scenario records.
5. Build final benchmark records with role attributes, goals, emotions, and image paths.

Useful entry point:

```bash
cd data_pipline
python -m src.bench.benchmark_validation
```

More details are in [`data_pipline/README.md`](data_pipline/README.md) and
[`data_pipline/docs/PIPELINE.md`](data_pipline/docs/PIPELINE.md).

### 2. Scenario and Goal Construction

`scenario_goal_build/` turns grounded scenarios into role-conditioned social
simulation instances. It builds scenario descriptions, BDI-Risk specifications,
expression-style assignments, and four role-level social task dimensions.

Typical run order:

```bash
python scenario_goal_build/scenario_build/scenario_build.py
python scenario_goal_build/utils/correspond.py
python scenario_goal_build/utils/distribute_expression.py
python scenario_goal_build/goal_build/rebuild_description_BDI.py
python scenario_goal_build/goal_build/build_three_tasks.py
python scenario_goal_build/goal_build/build_interaction_outcome.py
```

Important configs:

- [`scenario_goal_build/config/SCENRIO_config.py`](scenario_goal_build/config/SCENRIO_config.py)
- [`scenario_goal_build/config/dir_config.py`](scenario_goal_build/config/dir_config.py)
- [`scenario_goal_build/llm/config.json`](scenario_goal_build/llm/config.json)

### 3. Simulation

`simulation/` runs stateful multi-agent social simulations. At every turn, the
engine chooses a speaker, builds the role-conditioned prompt, optionally
provides visual context, parses the agent's structured output, and updates the
dialogue and affective state.

| Paper mode | Code mode | Visual input to acting agent |
|---|---|---|
| Text-only | `text_only` | no visual input |
| Verbalized-vision | `text_with_emotion` | textual descriptions of group and portrait images |
| Direct-vision | `multimode` | raw group image and role portrait collage |

Example:

```bash
python simulation/run_simulation.py \
  --scenario_json examples/benchmark_dataset/high/data.json \
  --completed_log simulation/records/completed_ids.jsonl \
  --key -1 \
  --local_model Qwen3.5-9B \
  --mode text_only
```

More details are in [`simulation/README.md`](simulation/README.md).

### 4. Evaluation

`eval/` prepares simulation logs and evaluates role-level task completion. Each
task instance receives one of three labels: `Achieved`, `Partially Achieved`, or
`Not Achieved`. The final label is produced by majority vote across judge
models.

Preprocess simulation traces:

```bash
python eval/process_profile/process_history_batch.py
```

Run role-enactment judges:

```bash
python eval/eval_goals_update/judge_task_expression_characteristic.py
```

Run interaction-management judges:

```bash
python eval/eval_goals_update/judge_task_regulation_outcome.py
```

Retry missing or failed records:

```bash
python eval/eval_goals_update/judge_task_expression_characteristic_retry.py
python eval/eval_goals_update/judge_task_regulation_outcome_retry.py
```

## Expected Local Artifacts

The code uses relative paths from the repository root. Place local artifacts
under directories like these, or override paths in the relevant config files or
environment variables.

```text
.
+-- benchmarks/   # optional benchmark JSON and image assets
+-- examples/     # optional example inputs for construction/evaluation
+-- models/       # optional local model weights
+-- output/       # simulation outputs
+-- outputs/      # data-pipeline and evaluation outputs
```

Example dataset paths should remain package-relative, such as:

```text
images/scenario_001/group_labeled.png
images/scenario_001/individual/character_01.jpg
```

## Configuration

The release contains no concrete credentials or endpoint URLs. Provide runtime
values through environment variables or through local, uncommitted config files.

Common variables:

| Area | Variables |
|---|---|
| OpenAI-compatible calls | `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `GPT_API_KEY`, `GPT_BASE_URL` |
| Gemini judges | `GEMINI_API_KEY`, `GEMINI_BASE_URL` |
| Data-pipeline LLM calls | `GPT_IMAGE_API_KEY`, `GPT_IMAGE_BASE_URL`, `DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL` |
| Scenario-goal construction | `SCENARIO_LLM_API_KEY`, `SCENARIO_LLM_BASE_URL` |
| Simulation API calls | `SIM_API_KEY`, `SIM_API_BASE_URL`, `SIM_API_KEY_ALT`, `SIM_API_BASE_URL_ALT` |
| Local models | `SIM_MODEL_ROOT`, `QWEN35_27B_MODEL_PATH` |
| Optional image editing | `SIM_IMAGE_EDIT_MODEL`, `SIM_EDITOR_URL`, `EDITOR_HOST`, `EDITOR_PORT` |

Credential fields in JSON config files are left blank by default.

## Main Hyperparameters

<details>
<summary>Simulation</summary>

| Parameter | Value |
|---|---|
| Default inspected mode | `text_only` |
| Rounds per scenario | `15` |
| Agent temperature | `0.8` |
| Agent max tokens | `30000` |
| Local vLLM top-p | `0.9` |
| Local vLLM max model length | `10000` |
| Local vLLM max number of sequences | `1` |
| Local vLLM GPU memory utilization | `0.95` |
| Speaker-selection recent window | `4` |

</details>

<details>
<summary>Evaluation</summary>

| Parameter | Value |
|---|---|
| Judge models | `gpt-5.4`, `gemini-3.1-pro-preview`, `qwen3.5-27b` |
| Judge temperature | `0.0` in shared configs |
| GPT judge max output tokens | `16384` |
| GPT judge reasoning effort | `medium` |
| Gemini judge max output tokens | `16384` |
| Gemini thinking level | `high` |
| Qwen judge max tokens | `15000` |
| Qwen judge top-p | `0.9` |
| Qwen judge seed | `42` |
| Qwen judge tensor parallel size | `8` |
| Qwen judge max model length | `30000` |
| Judge retry count | `3` |

</details>

## Main Third-Party Packages

The package relies on standard open-source tools for preprocessing, visual
feature extraction, local model serving, and judge/evaluation calls.

| Area | Packages |
|---|---|
| Script-subtitle matching | `sentence-transformers` with BGE-M3, `rank_bm25` |
| Visual asset selection | `transformers` with CLIP ViT-L/14, `ruptures`, InsightFace `buffalo_l`, Ultralytics YOLO |
| Frame and image processing | OpenCV, Pillow, `moviepy` |
| Local model serving | `vllm`, `transformers`, `qwen_vl_utils` |
| Prompting and API calls | `jinja2`, OpenAI Python SDK, Google GenAI SDK |

AgentViSS does not use NLTK, SpaCy, ROUGE, BLEU, METEOR, or CIDEr for the main
evaluation. Task completion is evaluated by LLM judges with structured prompts
and JSON parsing.

## Release Notes

This repository is prepared as a clean code release:

- All paths are relative to the repository root where possible.
- API keys, provider endpoint URLs, server names, and local user paths are not included.
- Raw videos, raw frames, generated outputs, model weights, and cache files are not included.
- If model weights or benchmark artifacts are needed at runtime, place them under local artifact roots such as `models/`, `benchmarks/`, or `examples/`.

## Citation

If you use this code, please cite the AgentViSS paper:

```bibtex
@misc{agentviss2026,
  title = {Can Agents Read the Room? Benchmarking Visual Social Intelligence in Multimodal Simulation},
  author = {Anonymous Authors},
  year = {2026}
}
```
