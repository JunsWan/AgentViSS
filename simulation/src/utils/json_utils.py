import json
from pathlib import Path
from typing import Any

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path: Path, obj: Any, indent: int = 2) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=indent), encoding="utf-8")

def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def safe_parse_json(text: str):
    if not text:
        return None

    think_end = text.rfind("</think>")
    if think_end == -1:
        start = text.find("{")
    else:
        start = text.find("{", think_end)

    if start == -1:
        print("[ERROR] JSON start not found")
        return None

    end = text.rfind("}")
    if end == -1 or end < start:
        print("[ERROR] JSON end not found")
        return None

    json_str = text[start:end + 1].strip()
    return json_str
