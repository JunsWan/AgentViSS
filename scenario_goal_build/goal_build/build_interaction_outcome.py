import sys
from pathlib import Path


current_file_path = Path(__file__).resolve()
current_dir = current_file_path.parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from pathlib import Path
import json
from llm.llm_multimodal import LLM


from config.dir_config import (
    build_interaction_outcome_input_file,
    build_interaction_outcome_output_file,
    build_interaction_outcome_raw
)
from jinja2 import Environment, FileSystemLoader
from typing import Dict, Tuple, List


class Stage3OutcomeGenerator:
    def __init__(self, template_dir: Path, llm: LLM):
        self.llm = llm
        self.env = Environment(loader=FileSystemLoader(template_dir))



        self.system_template = self.env.get_template("build_interaction_outcome_system_prompt.jinja2")
        self.user_template = self.env.get_template("build_interaction_outcome_user_prompt.jinja2")


    @staticmethod
    def read_json(path: Path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def write_json(data, path: Path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


    def build_structured_input(self, record: Dict) -> Dict:
        characters = record.get("individual_informations", {})
        bdi_data = record.get("bdi_risk", {})
        existing_goals = record.get("goals", {})

        structured = {
            "description": record.get("description", ""),
            "character": record.get("character", []),
            "characters": {},
            "previously_goals": {}
        }

        for name, info in characters.items():

            clean_info = {
                k: v for k, v in info.items()
                if k.lower() != "personality"
            }

            structured["characters"][name] = {
                "individual_information": clean_info,
                "bdi_risk": bdi_data.get(name, {})
            }


            if name in existing_goals:
                structured["previously_goals"][name] = existing_goals[name]

        return structured


    def build_system_prompt(self) -> str:
        return self.system_template.render()

    def build_user_prompt(self, structured: Dict) -> str:
        return self.user_template.render(
            description=structured["description"],
            character="\n".join(structured["character"]),
            individual_information=json.dumps(
                {k: v["individual_information"] for k, v in structured["characters"].items()},
                ensure_ascii=False,
                indent=2
            ),
            bdi_risk=json.dumps(
                {k: v["bdi_risk"] for k, v in structured["characters"].items()},
                ensure_ascii=False,
                indent=2
            ),

            previously_goals=json.dumps(
                structured["previously_goals"],
                ensure_ascii=False,
                indent=2
            )
        )


    def process_one(self, record: Dict) -> Tuple[Dict, Dict]:
        structured = self.build_structured_input(record)

        system_prompt = self.build_system_prompt()
        user_prompt = self.build_user_prompt(structured)

        try:
            output = self.llm(
                system_prompt=system_prompt,
                text=user_prompt
            )

            parsed = json.loads(output)



            new_goals_data = parsed.get("goals", {})


            new_record = record.copy()


            if "goals" not in new_record:
                new_record["goals"] = {}


            for char_name, char_new_tasks in new_goals_data.items():
                if char_name in new_record["goals"]:

                    new_record["goals"][char_name].update(char_new_tasks)
                else:

                    new_record["goals"][char_name] = char_new_tasks

            return new_record, {
                "id": record.get("id"),
                "error": None,
                "model_output": output
            }

        except Exception as e:
            print(f"Error processing {record.get('id')}: {str(e)}")
            return None, {
                "id": record.get("id"),
                "error": str(e),
                "model_output": None
            }


    def run(self, input_path, output_path, raw_path):
        input_path = Path(input_path)
        output_path = Path(output_path)
        raw_path = Path(raw_path)


        if output_path.exists():
            with open(output_path, "r", encoding="utf-8") as f:
                processed = json.load(f)
        else:
            processed = []

        if raw_path.exists():
            with open(raw_path, "r", encoding="utf-8") as f:
                raw_outputs = json.load(f)
        else:
            raw_outputs = []

        processed_ids = {item["id"] for item in processed}
        data = self.read_json(input_path)

        print(f"Total records: {len(data)}, Already processed: {len(processed_ids)}")

        for i, record in enumerate(data):
            if record["id"] in processed_ids:
                continue

            result, raw = self.process_one(record)

            if result:
                processed.append(result)
            raw_outputs.append(raw)


            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(processed, f, ensure_ascii=False, indent=2)

            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(raw_outputs, f, ensure_ascii=False, indent=2)

            print(f"[{len(processed)}/{len(data)}] Done: {record['id']}")

if __name__ == "__main__":
    base_dir = Path(__file__).parent.parent
    llm = LLM(config_file=base_dir / "llm" / "config.json")
    generator = Stage3OutcomeGenerator(
        template_dir=base_dir / "prompt_templates",
        llm=llm
    )

    generator.run(
        build_interaction_outcome_input_file,
        build_interaction_outcome_output_file,
        build_interaction_outcome_raw
    )