from pathlib import Path

import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]


def project_path(*parts: str) -> Path:
    return ROOT_DIR.joinpath(*parts)


def load_yaml(path: Path | str) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
