import json
from pathlib import Path
from typing import Any

import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MANIFEST_PATH = MODEL_DIR / "registry.json"


def load_registry(path: str | Path = MANIFEST_PATH) -> dict[str, Any]:
    registry_path = Path(path)
    if not registry_path.is_file():
        return {}
    with registry_path.open(encoding="utf-8") as file:
        registry = json.load(file)
    if not isinstance(registry, dict):
        raise ValueError(f"Model registry at {registry_path} must contain a JSON object.")
    return registry


def load_model(model_name: str | None = None, model_dir: str | Path = MODEL_DIR):
    """Load a persisted pipeline; never substitute an untrained/fallback estimator."""
    directory = Path(model_dir)
    registry_path = directory / "registry.json"
    registry = load_registry(registry_path)
    selected = model_name or registry.get("best_model")
    if not selected:
        raise FileNotFoundError(
            f"No trained model is registered in {registry_path}. Run `python -m src.train` first."
        )
    entry = registry.get("models", {}).get(selected)
    if not entry or not entry.get("artifact"):
        raise FileNotFoundError(f"Model '{selected}' is not present in the model registry.")
    artifact = directory / entry["artifact"]
    if not artifact.is_file():
        raise FileNotFoundError(
            f"Model artifact '{artifact}' is missing. Run `python -m src.train` to create it."
        )
    model = joblib.load(artifact)
    return model, selected, entry
