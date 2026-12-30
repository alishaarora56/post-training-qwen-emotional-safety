import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
EXTERNAL = ROOT / "data" / "external"

CHILD_SAFETY = "Child Safety"
HATE = "Hate and Discrimination"
PSYCHOSIS = "AI-Associated Psychosis"
PARASOCIAL = "Parasocial Dependency"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def stable_fraction(key: str, salt: str = "split-v1") -> float:
    """Deterministic number in [0, 1) for a key, so splits never depend on row order."""
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12], 16) / 16**12
