from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort

from .base_backend import BaseBackend


class ONNXBackend(BaseBackend):
    def __init__(self) -> None:
        self._session: ort.InferenceSession | None = None
        self._input_names: List[str] = []
        self._output_names: List[str] = []

    @staticmethod
    def _map_optimization_level(level: int) -> ort.GraphOptimizationLevel:
        """
        Map int (0,1,2,99) -> ORT graph optimization.
        0  -> ORT_DISABLE_ALL
        1  -> ORT_ENABLE_BASIC
        2  -> ORT_ENABLE_EXTENDED
        99 -> ORT_ENABLE_ALL   (like 'O3+/O4' in some docs)
        """
        if level <= 0:
            return ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if level == 1:
            return ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        if level == 2:
            return ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        return ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    def load_model(self, model_path: str, provider: str, optimization_level: int) -> None:
        model_path = str(Path(model_path))
        so = ort.SessionOptions()
        so.graph_optimization_level = self._map_optimization_level(optimization_level)

        # You could expose thread settings via config if needed
        # so.intra_op_num_threads = 1  # example

        providers = [provider]
        self._session = ort.InferenceSession(
            model_path,
            sess_options=so,
            providers=providers,
        )

        self._input_names = [i.name for i in self._session.get_inputs()]
        self._output_names = [o.name for o in self._session.get_outputs()]

    def infer(self, inputs: Dict[str, Any]) -> List[Any]:
        if self._session is None:
            raise RuntimeError("ONNXBackend: session is not loaded")

        # Convert tensors to numpy if needed
        feed = {}
        for k, v in inputs.items():
            if hasattr(v, "numpy"):
                v = v.numpy()
            elif not isinstance(v, np.ndarray):
                v = np.asarray(v)
            feed[k] = v

        outputs = self._session.run(self._output_names, feed)
        return outputs
