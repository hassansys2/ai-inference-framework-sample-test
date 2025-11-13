from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoImageProcessor,
    AutoModelForImageClassification,
)
from onnxruntime.quantization import quantize_dynamic, QuantType

from .config import GlobalConfig, ModelConfig
from .utils.logger import get_logger

logger = get_logger(__name__)


class ModelConverter:
    """
    Responsible for exporting HF models to ONNX and (optionally) quantizing them.
    This is deliberately backend-agnostic so we can later attach TensorRT, etc.
    """

    def __init__(self, config_path: str | Path):
        self._cfg = GlobalConfig.from_file(config_path)

    def convert_all_models(self) -> None:
        for m in self._cfg.models:
            logger.info(f"[converter] Processing model: {m.name} ({m.type})")
            self._convert_single_model(m)

    def _model_dir(self, m: ModelConfig) -> Path:
        backend_dir = self._cfg.models_dir / m.safe_name / m.backend
        backend_dir.mkdir(parents=True, exist_ok=True)
        return backend_dir

    def _onnx_path(self, m: ModelConfig, quantized: bool) -> Path:
        model_dir = self._model_dir(m)
        suffix = "_quant" if quantized else ""
        return model_dir / f"model{suffix}.onnx"

    def _convert_single_model(self, m: ModelConfig) -> None:
        # ONNX path (non-quantized)
        onnx_fp32 = self._onnx_path(m, quantized=False)

        if onnx_fp32.exists():
            logger.info(f"[converter] Skipping export, ONNX exists: {onnx_fp32}")
        else:
            logger.info(f"[converter] Exporting {m.name} to ONNX -> {onnx_fp32}")
            self._export_to_onnx(m, onnx_fp32)

        if m.quantized:
            onnx_int8 = self._onnx_path(m, quantized=True)
            if onnx_int8.exists():
                logger.info(f"[converter] Skipping quantization; quantized model already exists: {onnx_int8}")
            else:
                logger.info(f"[converter] Applying dynamic quantization -> {onnx_int8}")
                self._quantize_model(onnx_fp32, onnx_int8)

    # --- Export helpers -----------------------------------------------------

    def _export_to_onnx(self, m: ModelConfig, out_path: Path) -> None:
        if m.type == "text":
            self._export_text_model(m, out_path)
        elif m.type == "image":
            self._export_image_model(m, out_path)
        else:
            raise ValueError(f"Unsupported model type: {m.type}")

    def _export_text_model(self, m: ModelConfig, out_path: Path) -> None:
        tokenizer = AutoTokenizer.from_pretrained(m.name)
        model = AutoModelForSequenceClassification.from_pretrained(m.name)
        model.eval()

        # Dummy input for export
        dummy_inputs = tokenizer(
            ["Hello world!"],
            return_tensors="pt",
        )

        input_names = list(dummy_inputs.keys())
        output_names = ["logits"]
        dynamic_axes = {
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        }

        with torch.no_grad():
            torch.onnx.export(
                model,
                args=tuple(dummy_inputs.values()),
                f=str(out_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=14,
            )

    def _export_image_model(self, m: ModelConfig, out_path: Path) -> None:
        processor = AutoImageProcessor.from_pretrained(m.name)
        model = AutoModelForImageClassification.from_pretrained(m.name)
        model.eval()

        # Dummy input: 1x3x224x224
        import numpy as np

        dummy_image = np.random.rand(1, 3, 224, 224).astype("float32")
        inputs = {"pixel_values": torch.from_numpy(dummy_image)}

        input_names = ["pixel_values"]
        output_names = ["logits"]
        dynamic_axes = {
            "pixel_values": {0: "batch_size"},
            "logits": {0: "batch_size"},
        }

        with torch.no_grad():
            torch.onnx.export(
                model,
                args=(inputs["pixel_values"],),
                f=str(out_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=14,
            )

    # --- Quantization -------------------------------------------------------

    def _quantize_model(self, src: Path, dst: Path) -> None:
        # Dynamic quantization: no calibration data needed; safe-ish for many transformer models.
        quantize_dynamic(
            model_input=str(src),
            model_output=str(dst),
            optimize_model=True,
            per_channel=False,
            reduce_range=False,
            weight_type=QuantType.QInt8,
        )
