from pathlib import Path

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def abs_path(p: str | Path) -> Path:
    return Path(p).expanduser().resolve()
