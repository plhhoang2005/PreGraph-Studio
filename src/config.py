"""Shared configuration and dataset registry helpers for PreGraph Studio."""

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_CONFIG_PATH = ROOT_DIR / "data" / "datasets.json"
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SEED = 42
MODEL_NAMES = ("GCN", "GAT", "GATv2", "GraphSAGE")


def load_datasets_registry(config_path: Path = DATASETS_CONFIG_PATH) -> dict[str, Any]:
    """Load the multi-organization dataset registry JSON."""
    if not config_path.exists():
        raise FileNotFoundError(f"Dataset registry not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def list_dataset_ids(config_path: Path = DATASETS_CONFIG_PATH) -> list[str]:
    """Return available dataset IDs in configured order."""
    registry = load_datasets_registry(config_path)
    return [entry["id"] for entry in registry.get("datasets", [])]


def get_dataset_config(
    dataset_id: str, config_path: Path = DATASETS_CONFIG_PATH
) -> dict[str, Any]:
    """Return resolved paths and metadata for a configured dataset ID."""
    registry = load_datasets_registry(config_path)
    for entry in registry.get("datasets", []):
        if entry["id"] == dataset_id:
            resolved = dict(entry)
            resolved["nodes_abs"] = ROOT_DIR / entry["nodes_path"]
            resolved["edges_abs"] = ROOT_DIR / entry["edges_path"]
            resolved["artifacts_abs"] = ROOT_DIR / entry["artifacts_dir"]
            return resolved
    available = [entry["id"] for entry in registry.get("datasets", [])]
    raise KeyError(f"Unknown dataset_id '{dataset_id}'. Available: {available}")


def slugify_dataset_id(name: str) -> str:
    """Convert an arbitrary Vietnamese or English organization name into a clean folder ID."""
    normalized = unicodedata.normalize("NFKD", name.strip().lower())
    ascii_str = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    ascii_str = ascii_str.replace("đ", "d")
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_str).strip("_")
    return slug or "custom_org"


def register_dataset(
    entry: dict[str, Any], config_path: Path = DATASETS_CONFIG_PATH
) -> dict[str, Any]:
    """Insert or update a dataset entry in data/datasets.json."""
    registry = load_datasets_registry(config_path)
    datasets = registry.get("datasets", [])
    updated = False
    for idx, existing in enumerate(datasets):
        if existing["id"] == entry["id"]:
            datasets[idx] = entry
            updated = True
            break
    if not updated:
        datasets.append(entry)
    registry["datasets"] = datasets
    config_path.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return entry
