import sys
from pathlib import Path

current_file_path = Path(__file__).resolve()
current_dir = current_file_path.parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import json
from typing import Dict
from jinja2 import Environment, FileSystemLoader

from llm.llm_multimodal import LLM
from utils.scenario_find import ScenarioProcessor
from config.dir_config import DIALOGUE_PROMPT_CONFIGS, scenario_build_output_dir
from config.SCENRIO_config import SCENRIO


class ScenarioGenerator:
    def __init__(self, template_dir: Path, llm: LLM):
        self.llm = llm

        self.env = Environment(loader=FileSystemLoader(template_dir))

        self.gen_template = self.env.get_template("scenario_build_system_prompt.jinja2")
        self.user_template = self.env.get_template("scenario_build_user_prompt.jinja2")

    def build_system_prompt(self, dialogue_type: str) -> str:
        config = DIALOGUE_PROMPT_CONFIGS.get(dialogue_type)
        if config is None:
            raise ValueError(f"Unsupported dialogue_type: {dialogue_type}")

        return self.gen_template.render(
            dialogue_type=dialogue_type,
            conflict_consistency=config["conflict_consistency"],
            role_necessity=config["role_necessity"]
        )

    def build_user_prompt(self, data: Dict) -> str:
        return self.user_template.render(
            character="\n".join(data["character"]),
            individual_information=json.dumps(data["individual_informations"], ensure_ascii=False),
            dialog=json.dumps(data["dialog"], ensure_ascii=False),
            dialogue_type=data["dialog_type"],
            character_roles=json.dumps(data["character_roles"], ensure_ascii=False)
        )

    def generate_one(self, scenario_id: str, output_dir: Path):
        try:

            data = ScenarioProcessor.process(scenario_id)
            system_prompt = self.build_system_prompt(data["dialog_type"])
            user_prompt = self.build_user_prompt(data)

            output = self.llm(
                system_prompt=system_prompt,
                text=user_prompt,
                images=[data["image"]]
            )

            parsed = json.loads(output)

            result = {
                "scenario_id": scenario_id,
                "image": data["image"],
                "character": data["character"],
                "dialog_type": data["dialog_type"],
                "character_roles": data["character_roles"],
                "individual_informations": data["individual_informations"],
                "dialog": data["dialog"],
                "background": parsed.get("background", ""),
                "description": parsed.get("description", "")
            }

            output_path = output_dir / f"{scenario_id}.json"
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            print(f"Done: {scenario_id}")

        except Exception as e:
            print(f"Error processing {scenario_id}: {e}")

    def run_batch(self, scenario_list, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)

        for scenario_id in scenario_list:
            self.generate_one(scenario_id, output_dir)

        print("All scenarios processed.")

if __name__ == "__main__":
    base_dir = Path(__file__).parent.parent

    llm = LLM(config_file=base_dir / "llm" / "config.json")

    generator = ScenarioGenerator(
        template_dir=base_dir / "prompt_templates",
        llm=llm
    )

    generator.run_batch(SCENRIO, scenario_build_output_dir)