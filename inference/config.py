from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Any, Dict

import yaml


@dataclass
class ModelConfig:
    name: str
    local_name: str
    type: str
    task: str
    backend: str
    provider: str
    optimization_level: int
    quantized: bool

    @property
    def safe_name(self) -> str:
        return self.local_name or self.name.replace("/", "_")


@dataclass
class GlobalConfig:
    models: List[ModelConfig]
    models_dir: Path

    @classmethod
    def from_file(cls, path: str | Path) -> "GlobalConfig":
        path = Path(path)
        with path.open("r") as f:
            raw = yaml.safe_load(f)

        models_cfg: List[ModelConfig] = []
        for m in raw.get("models", []):
            models_cfg.append(
                ModelConfig(
                    name=m["name"],
                    local_name=m.get("local_name", m["name"]),
                    type=m["type"],
                    task=m["task"],
                    backend=m.get("backend", "onnx"),
                    provider=m.get("provider", "CPUExecutionProvider"),
                    optimization_level=int(m.get("optimization_level", 99)),
                    quantized=bool(m.get("quantized", False)),
                )
            )

        models_dir = path.parent.parent / "models"
        models_dir.mkdir(parents=True, exist_ok=True)

        return cls(models=models_cfg, models_dir=models_dir)
