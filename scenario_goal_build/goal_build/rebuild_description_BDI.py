import sys
from pathlib import Path

current_file_path = Path(__file__).resolve()
current_dir = current_file_path.parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import json
from llm.llm_multimodal import LLM
from typing import Dict, List
from jinja2 import Environment, FileSystemLoader
from config.dir_config import (
    rebuild_description_BDI_input_file,
    rebuild_description_BDI_output_file,
    rebuild_description_BDI_output_raw
)

class BDIGenerator:
    def __init__(self, template_dir: Path, llm: LLM):
        self.llm = llm
        self.env = Environment(loader=FileSystemLoader(template_dir))


        self.system_template = self.env.get_template("rebuild_description_BDI_system_prompt.jinja2")
        self.user_template = self.env.get_template("rebuild_description_BDI_user_prompt.jinja2")


    @staticmethod
    def read_json(path: Path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def write_json(data, path: Path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def remove_personality(individual_info: Dict) -> Dict:
        cleaned = {}
        for name, info in individual_info.items():
            cleaned[name] = {
                k: v for k, v in info.items()
                if k.lower() != "personality"
            }
        return cleaned


    def build_system_prompt(self) -> str:
        return self.system_template.render()

    def build_user_prompt(self, record: Dict) -> str:
        cleaned_info = self.remove_personality(
            record.get("individual_informations", {})
        )

        return self.user_template.render(
            background=record.get("background", ""),
            description=record.get("description", ""),
            individual_information=json.dumps(
                cleaned_info,
                ensure_ascii=False,
                indent=2
            )
        )


    def process_one(self, record: Dict):
        user_prompt = self.build_user_prompt(record)
        system_prompt = self.build_system_prompt()

        try:
            output = self.llm(
                system_prompt=system_prompt,
                text=user_prompt
            )

            parsed = json.loads(output)

            new_record = record.copy()
            new_record["bdi_risk"] = parsed.get("characters")
            new_record["description"] = parsed.get("revised_description")

            return new_record, {
                "id": record.get("id"),
                "error": None,
                "model_output": output
            }

        except Exception as e:
            return None, {
                "id": record.get("id"),
                "error": str(e),
                "model_output": None
            }


    def run(self, input_path: Path, output_path: Path, raw_path: Path):
        input_path = Path(input_path)
        output_path = Path(output_path)
        raw_path = Path(raw_path)

        if output_path.exists():
            with open(output_path, "r", encoding="utf-8") as f:
                processed_data = json.load(f)
        else:
            processed_data = []

        if raw_path.exists():
            with open(raw_path, "r", encoding="utf-8") as f:
                raw_outputs = json.load(f)
        else:
           raw_outputs = []

        processed_ids = {item["id"] for item in processed_data}

        data = self.read_json(input_path)

        for i, record in enumerate(data):
            if record["id"] in processed_ids:
                continue

            result, raw = self.process_one(record)

            if result:
                processed_data.append(result)

            raw_outputs.append(raw)


            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(processed_data, f, ensure_ascii=False, indent=2)

            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(raw_outputs, f, ensure_ascii=False, indent=2)

            print(f"[{i+1}/{len(data)}] done, processed id: {record['id']}")

if __name__ == "__main__":
    current_dir = Path(__file__).parent.parent

    llm = LLM(config_file=current_dir / "llm" / "config.json")

    generator = BDIGenerator(
        template_dir=current_dir / "prompt_templates",
        llm=llm
    )

    generator.run(
        rebuild_description_BDI_input_file,
        rebuild_description_BDI_output_file,
        rebuild_description_BDI_output_raw
    )