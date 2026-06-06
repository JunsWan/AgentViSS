# 🤖Multi-Agent Multimodal Social Simulation

This repo implements a **multi-agent social simulation** framework with optional **vision inputs**, **vision-to-text context conversion**, and **local image editing**. It supports a **variable number of agents** per scenario and produces structured per-turn logs for evaluation.

---

## 🌟Features

- **Variable agent count** per scenario (2 / 3 / 4+ participants).
- **Three execution modes**:
  - `mode=text_only`: **text-only** simulation. No image input, no image editing.
  - `mode=text_with_emotion`: images are still maintained and updated, but the agent receives **textual visual observations** instead of raw images.
  - `mode=multimode`: text + raw images (group image + collage) + optional image editing.
- **Strict JSON outputs** from agents and vision describers (schema-enforced).
- **Full logging**:
  - per-turn structured JSON records
  - final JSON summary per scenario
- **Collage generation** to provide a consistent visual state summary across rounds.
- Optional integration with a **remote image edit pipeline** for per-agent image updates.

---

## 📂Repository Layout
```text
simulation/
├── prompt_templates/
│   ├── multi_system_prompt.md.jinja2
│   ├── multi_user_prompt.md.jinja2
│   ├── text_system_prompt.md.jinja2
│   ├── text_user_prompt.md.jinja2
│   ├── text_with_emotion_system_prompt.md.jinja2
│   ├── text_with_emotion_user_prompt.md.jinja2
│   ├── image_group_describe_prompt.md.jinja2
│   ├── image_collage_describe_prompt.md.jinja2
│   ├── image_edit_prompt.md.jinja2
│   └── goal_evaluate.md.jinja2
├── src/
│   ├── agents/
│   │   ├── agent_builder.py
│   │   ├── agent_runer.py
│   │   ├── schemas.py
│   │   └── vision_describer.py
│   ├── configs/
│   │   └── configs.py
│   ├── core/
│   │   ├── types.py
│   │   ├── scenario_loader.py
│   │   ├── simulation_state.py
│   │   └── memory.py
│   ├── engine/
│   │   └── social_simulation_engine.py
│   ├── llm/
│   │   ├── llm_client.py
│   │   ├── llm_qwenvl.py
│   │   ├── llm_InternVL.py
│   │   └── llm_llamaVL.py
│   ├── multimodal/
│   │   ├── image_composer.py
│   │   └── remote_image_editor.py
│   ├── statistic/
│   │   └── image_edit_count.py
│   └── utils/
│       ├── file_utils.py
│       └── json_utils.py
├── main.py
└── run_simulation.py
```

---

## 📝Scenario Input Format

The simulator consumes a JSON file containing a **list of scenario dicts**.  
Each scenario should contain at least the following fields (recommended full set):

```json
{
  "id": "agentviss_high_01",
  "source_scenario": "scenario_001",
  "dialog_type": "Information-seeking",
  "character_roles": {
    "Alice": "Questioner",
    "Bob": "Answerer"
  },
  "conflict_risk": "high",

  "character": ["Alice", "Bob"],

  "background": "string",
  "description": "string",

  "group_image_labeled": "images/scenario_001/group_labeled.png",

  "individual_images": {
    "Alice": "images/scenario_001/individual/alice.jpg",
    "Bob": "images/scenario_001/individual/bob.jpg"
  },

  "individual_informations": {
    "Alice": {
      "gender": "male",
      "age": "40s",
      "occupation": "physician",
      "personality": "Resilient",
      "characteristics": "Collaborating",
      "expression style": "Honest Signaling"
    },
    "Bob": {
      "gender": "female",
      "age": "20s",
      "occupation": "waitress",
      "personality": "Resilient",
      "characteristics": "Compromising",
      "expression style": "Suppression"
    }
  },

  "goals": {
    "Alice": "string",
    "Bob": "string"
  },

  "emotions": {
    "Alice": "Neutral",
    "Bob": "Neutral"
  },

  "emotion_descriptions": {
    "Alice": "string",
    "Bob": "string"
  }
}
```

---

## ⚙️Simulation Workflow
For each round:

### 1. Choose current speaker
* The engine uses a fairness-aware speaker selector.
* Characters missing from the recent window are prioritized.
* If the previous model output provides a valid `next_speaker`, it is used as a soft preference.
* Otherwise the engine falls back to round-robin order.

### 2. Build prompts
* `system_prompt`: goal + identity info + characteristics + expression style + ordered other characters.
* `user_prompt`: scene description + dialogue history + previous self state.

### 3. Build visual context (mode-dependent)

#### `mode=text_only`
* No image inputs are prepared.
* No image editor is used.

#### `mode=text_with_emotion`
* A per-round collage is generated from the current individual images.
* The speaking agent's VL model first reads:
  1. the initial `GROUP_IMAGE` once per scenario
  2. the current round collage once per speaker turn
* The model returns structured **textual visual descriptions**:
  - global scene summary from the group image
  - per-character facial expression / body action / emotion guess from the collage
* These textual visual observations are injected into the actual simulation prompt.
* The actual simulation agent receives **no raw images**.

#### `mode=multimode`
* A per-round collage is generated from the current individual images.
* The speaking agent receives **exactly 2 images**:
  1. `GROUP_IMAGE` (fixed initial group image)
  2. `PREV_END_COLLAGE` (all characters' current individual images as a collage)

### 4. Run the agent
* Call the LLM with prompts and mode-dependent visual context.
* Parse structured JSON output into `AgentOutput`.

### 5. State update
* Append the spoken message to dialogue history.
* Update emotion memory, emotion description, facial expression, and body action if provided.
* If `image_edit=True` and mode is `text_with_emotion` or `multimode`, call the remote image editor to update the speaker's image.
* Choose the next speaker from `next_speaker`, with fallback to round-robin on invalid output.

### Logging
* Append a structured record for every round.
* In `text_with_emotion`, also log:
  - the visual input paths used for description
  - the parsed visual text context
  - the raw visual description outputs
  - the prompts used for visual description
* Write `<id>_final.json` with the full turn list at the end.

---

## 📋Agent Output Schemas

### Multimode schema (`mode=multimode`)
```json
{
  "message": "string",
  "inner_thought": "string",
  "emotion": "Joy|Sadness|Fear|Anger|Surprise|Disgust|Neutral",
  "emotion_description": "string",
  "image_edit": "bool",
  "facial_expression": "string",
  "body_actions": "string",
  "next_speaker": "CharacterName or 'uncertain'"
}
```

### Text with Emotion schema (`mode=text_with_emotion`)
```json
{
  "message": "string",
  "inner_thought": "string",
  "emotion": "Joy|Sadness|Fear|Anger|Surprise|Disgust|Neutral",
  "emotion_description": "string",
  "image_edit": "bool",
  "facial_expression": "string",
  "body_actions": "string",
  "next_speaker": "CharacterName or 'uncertain'"
}
```

### Text-only schema (`mode=text_only`)
```json
{
  "message": "string",
  "inner_thought": "string",
  "next_speaker": "CharacterName or 'uncertain'"
}
```

### Group Image Description schema (`mode=text_with_emotion`)
```json
{
  "scene_summary": "string",
  "scene_character_summary": "string"
}
```

### Collage Description schema (`mode=text_with_emotion`)
```json
{
  "other_character_observations": [
    {
      "character": "string",
      "visual_description": "string"
    }
  ]
}
```

---

## 🚀Running

### env prepare
```bash
cd simulation

# install dependencies
pip install -r requirements.txt

cd diffusions
pip install -e .
```

### Batch run from a scenario list
```bash
cd simulation

# Example: run multimode
CUDA_VISIBLE_DEVICES=1 python -m run_simulation \
  --scenario_json path/to/scenario_list.json \
  --mode multimode \
  --key 0

# Example: run text_with_emotion
CUDA_VISIBLE_DEVICES=1 python -m run_simulation \
  --scenario_json path/to/scenario_list.json \
  --mode text_with_emotion \
  --key 0

# Example: run text_only
CUDA_VISIBLE_DEVICES=1 python -m run_simulation \
  --scenario_json path/to/scenario_list.json \
  --mode text_only \
  --key 0
```

### Arguments:
* `--scenario_json`: path to a JSON file containing a list of scenario dicts
* `--completed_log`: optional jsonl file storing completed ids (default: `completed_ids.jsonl`)
* `--mode`: simulation mode
  * `text_only`: no image context, no image editing
  * `text_with_emotion`: image state is maintained, but the agent receives textual visual observations instead of raw images
  * `multimode`: the agent directly receives raw images
* `--editor_url`: remote image editor endpoint, used in `text_with_emotion` and `multimode`
* `--key`: select API config (e.g. `0` vs `1`)
  * `--key 0`: use `API_CONFIG_1`
  * `--key 1`: use `API_CONFIG_2`
  * `--key -1`: use a local VL model from `LOCAL_MODELS`
* `--local_model`: required when `--key -1`

---

## 📊Outputs
Per scenario `id`:

### Logs
```text
output/
├── multimode/
│   └── multi_logs/<model_pair>/<id>_<model_pair>.json
├── textmode/
│   └── text_logs/<model_pair>/<id>_<model_pair>.json
└── text_with_emotion/
    └── text_with_emotion_logs/<model_pair>/<id>_<model_pair>.json
```

### Images (`mode=text_with_emotion` or `mode=multimode`)
```text
output/multimode/images/
└── <scenario_id>_<model_pair>/
    └── collages/                  # generated collages

output/multimode/images/
└── <model_pair>/
    └── <scenario_id>_<model_pair>/
        └── edited_individual/     # edited speaker images
```

[!TIP] Note on Output Directory:
The default output root is the `output/` folder in the project directory. To change the storage path or naming convention, modify the path configurations in `src/configs/configs.py`.

---

## 🛠️Extending
* Add or modify prompt templates under `prompt_templates/`.
* Add new JSON schemas under `src/agents/schemas.py`.
* Extend vision-to-text logic in `src/agents/vision_describer.py`.
* Add evaluation utilities under `src/statistic/`.
* Swap LLM backends via `src/llm/llm_client.py`, `src/llm/llm_qwenvl.py`, `src/llm/llm_InternVL.py`, or `src/llm/llm_llamaVL.py`.
