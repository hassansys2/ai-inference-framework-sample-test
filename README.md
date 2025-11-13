# AI Model Inference Framework (ONNX Runtime Backend)

## Overview

This project implements a framework-agnostic model inference system with an initial backend based on ONNX Runtime. The design focuses on:

- Modular, backend-agnostic architecture (Strategy + Factory patterns).
- Config-driven setup (`configs/config.yaml`).
- Support for multiple model types (text + image).
- Optional dynamic quantization and ONNX Runtime graph optimizations.
- Logging, profiling, and basic resource tracking.

## Architecture

- `ModelConverter`
  - Loads pre-trained Hugging Face models.
  - Exports them to ONNX using PyTorch's `torch.onnx.export`.
  - Applies optional dynamic quantization (`onnxruntime.quantization.quantize_dynamic`).
  - Idempotent: skips export/quantization if target files already exist.

- `InferenceManager`
  - Reads the same config and loads exported ONNX models.
  - Instantiates the appropriate backend (currently `ONNXBackend`).
  - Sets up preprocessing / postprocessing pipelines per model type.
  - Exposes a uniform API:

    ```python
    result = manager.run_inference(model_name, input_data)
    ```

  - Logs inference start/end and per-request latency.
  - Uses a profile context to measure latency and optional memory usage.

- Backends (`inference/backends`)
  - `BaseBackend`: Strategy interface.
  - `ONNXBackend`: ONNX Runtime implementation using `InferenceSession`.
  - Graph optimization level is mapped from the config's `optimization_level`
    field to `GraphOptimizationLevel` in `SessionOptions`.

## Thread Safety

- ONNX Runtime inference sessions are thread-safe for concurrent inference.  
- Each `ModelRuntime` holds its own backend instance; input data and outputs are local per call.  
- If stricter isolation is required, a pool of sessions per model can be added
  later without changing the public API.

## Optimization & Quantization

- **Export → Optimize → Quantize sequence**

  1. **Export**: HF → PyTorch → ONNX using `torch.onnx.export`.
  2. **Optimize (graph level)**: ONNX Runtime applies graph optimizations when the
     model is loaded, controlled via `SessionOptions.graph_optimization_level`.
  3. **Quantize (optional)**: `quantize_dynamic` is applied to the exported ONNX
     model to produce an INT8-weight version.

- **Dynamic vs static quantization**

  - Dynamic quantization does not require calibration data and is applied only on
    weights. It is safe and easy to apply to many transformer architectures.
  - Static quantization would require a calibration dataset and a more complex
    pipeline; for this assignment, I chose dynamic quantization to keep the
    framework simple and robust.

## Setup & Usage

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

pip install -r requirements.txt

python main.py
