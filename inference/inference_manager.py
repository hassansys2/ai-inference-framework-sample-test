from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Callable

import numpy as np
from transformers import AutoTokenizer, AutoImageProcessor

from .config import GlobalConfig, ModelConfig
from .utils.logger import get_logger
from .utils.profiler import profile
from .backends.onnx_backend import ONNXBackend
from .backends.base_backend import BaseBackend

logger = get_logger(__name__)


@dataclass
class ModelRuntime:
    config: ModelConfig
    backend: BaseBackend
    preprocess_fn: Callable[[Any], Dict[str, Any]]
    postprocess_fn: Callable[[List[Any]], Any]


class InferenceManager:
    def __init__(self, config_path: str | Path):
        self._cfg = GlobalConfig.from_file(config_path)
        self._models: Dict[str, ModelRuntime] = {}
        self._init_models()

    # --- Public API ---------------------------------------------------------

    def run_inference(self, model_name: str, input_data: Any) -> Any:
        """
        Uniform API:
            result = manager.run_inference("distilbert-base-uncased", input_data)
        """
        if model_name not in self._models:
            raise KeyError(f"Model {model_name} not found in config")

        runtime = self._models[model_name]
        logger.info(f"[inference] Start: {model_name}")

        inputs = runtime.preprocess_fn(input_data)

        with profile(f"inference:{model_name}") as pinfo:
            outputs = runtime.backend.infer(inputs)
        logger.info(
            f"[inference] End: {model_name} | latency={pinfo['latency_ms']:.2f} ms "
            f"| mem_delta={pinfo.get('mem_delta_bytes', 0)} bytes"
        )

        return runtime.postprocess_fn(outputs)

    # --- Initialization -----------------------------------------------------

    def _init_models(self) -> None:
        for m in self._cfg.models:
            if m.backend == "onnx":
                backend = ONNXBackend()
                model_path = self._select_model_path(m)
                logger.info(
                    f"[manager] Loading backend for {m.name} from {model_path} using {m.provider}"
                )
                backend.load_model(str(model_path), m.provider, m.optimization_level)

                preprocess, postprocess = self._build_io_pipelines(m)
                runtime = ModelRuntime(
                    config=m,
                    backend=backend,
                    preprocess_fn=preprocess,
                    postprocess_fn=postprocess,
                )
                self._models[m.name] = runtime
            else:
                raise ValueError(f"Unknown backend: {m.backend}")

    def _select_model_path(self, m: ModelConfig) -> Path:
        """
        If quantized=True in config and quantized model exists, we prefer it.
        Otherwise we use the FP32 ONNX model.
        """
        from .model_converter import ModelConverter  # avoid circular at module import

        # Reuse path helper from converter via a throwaway instance
        converter = ModelConverter.__new__(ModelConverter)  # type: ignore
        converter._cfg = self._cfg  # type: ignore

        fp32 = converter._onnx_path(m, quantized=False)
        qpath = converter._onnx_path(m, quantized=True)

        if m.quantized and qpath.exists():
            return qpath
        if fp32.exists():
            return fp32
        raise FileNotFoundError(f"No ONNX model found for {m.name}. Did you run ModelConverter?")

    # --- IO Pipelines -------------------------------------------------------

    def _build_io_pipelines(
        self, m: ModelConfig
    ) -> tuple[Callable[[Any], Dict[str, Any]], Callable[[List[Any]], Any]]:
        if m.type == "text":
            return self._build_text_pipelines(m)
        elif m.type == "image":
            return self._build_image_pipelines(m)
        else:
            raise ValueError(f"Unsupported model type: {m.type}")

    def _build_text_pipelines(
        self, m: ModelConfig
    ) -> tuple[Callable[[Any], Dict[str, Any]], Callable[[List[Any]], Any]]:
        tokenizer = AutoTokenizer.from_pretrained(m.name)

        def preprocess(inputs: Any) -> Dict[str, Any]:
            if isinstance(inputs, str):
                texts = [inputs]
            else:
                texts = list(inputs)
            encoded = tokenizer(texts, return_tensors="np", padding=True, truncation=True)
            # ONNX input names we used in export: input_ids, attention_mask, (token_type_ids optional)
            feed: Dict[str, Any] = {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
            if "token_type_ids" in encoded:
                feed["token_type_ids"] = encoded["token_type_ids"]
            return feed

        def postprocess(outputs: List[Any]) -> Dict[str, Any]:
            # outputs[0] = logits
            logits = outputs[0]
            probs = self._softmax(logits, axis=-1)
            labels = np.argmax(probs, axis=-1).tolist()
            return {"logits": logits, "probs": probs, "labels": labels}

        return preprocess, postprocess

    def _build_image_pipelines(
        self, m: ModelConfig
    ) -> tuple[Callable[[Any], Dict[str, Any]], Callable[[List[Any]], Any]]:
        processor = AutoImageProcessor.from_pretrained(m.name)

        def preprocess(images: Any) -> Dict[str, Any]:
            # images: list of PIL.Image / numpy / paths — keep simple for now:
            # assume it's a list of PIL.Images or numpy arrays already in [H,W,3].
            if not isinstance(images, (list, tuple)):
                images = [images]
            encoded = processor(images=images, return_tensors="np")
            return {"pixel_values": encoded["pixel_values"]}

        def postprocess(outputs: List[Any]) -> Dict[str, Any]:
            logits = outputs[0]
            probs = self._softmax(logits, axis=-1)
            labels = np.argmax(probs, axis=-1).tolist()
            return {"logits": logits, "probs": probs, "labels": labels}

        return preprocess, postprocess

    @staticmethod
    def _softmax(x: Any, axis: int = -1):
        x = np.asarray(x)
        e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return e_x / np.sum(e_x, axis=axis, keepdims=True)
