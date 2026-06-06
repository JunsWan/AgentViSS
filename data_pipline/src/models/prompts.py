from pathlib import Path
from jinja2 import Environment, FileSystemLoader

class PromptGenerator:
    def __init__(self,templates_dir:str="../prompt_templates"):
        self.env = Environment(
            loader=FileSystemLoader(Path(__file__).parent / templates_dir),
            trim_blocks=True,
            lstrip_blocks=True
        )

    def generate_prompt(self,task,data):
        template = self.env.get_template(f"{task}.md.jinja2")
        render_data = {
            **data,
        }
        return template.render(**render_data)