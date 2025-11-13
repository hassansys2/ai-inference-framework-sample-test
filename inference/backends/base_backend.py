from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseBackend(ABC):

    @abstractmethod
    def load_model(self, model_path: str, provider: str, optimization_level: int) -> None:
        ...

    @abstractmethod
    def infer(self, inputs: Dict[str, Any]) -> List[Any]:
        ...
