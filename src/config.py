from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

from .utils import load_yaml, project_path


DEFAULT_CONFIG_PATH = project_path("configs", "culture.yaml")
DEFAULT_ENV_PATH = project_path(".env")


def load_config(config_path: str | Path | None = None) -> dict:
    if load_dotenv:
        load_dotenv(DEFAULT_ENV_PATH, override=False)
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    return load_yaml(path)
