from __future__ import annotations
from pathlib import Path
import os
import yaml

CODE_ROOT = Path(__file__).resolve().parents[2]


def get_project_root() -> Path:
    """Return the writable analysis root, overridable by H3N2_RSV_ROOT.

    CODE_ROOT contains the installed source tree; project data/results may live in a
    separate Nextflow task workspace. Keeping these paths separate avoids staging
    the entire source repository between pipeline processes.
    """
    return Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()


ROOT = get_project_root()


def load_config(path: str | Path | None = None) -> dict:
    project_root = get_project_root()
    cfg_path = Path(path) if path else project_root / "config.yaml"
    if not cfg_path.is_absolute():
        cfg_path = project_root / cfg_path
    with cfg_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["_root"] = str(project_root)
    cfg["_config_path"] = str(cfg_path)
    return cfg


def project_path(cfg: dict, key: str) -> Path:
    return Path(cfg.get("_root", get_project_root())) / key


def env_value(cfg: dict, env_key_name: str, default: str | None = None) -> str | None:
    key = cfg.get("data_sources", {}).get(env_key_name)
    return os.getenv(key, default) if key else default
