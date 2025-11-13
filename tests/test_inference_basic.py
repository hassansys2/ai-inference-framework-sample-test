from pathlib import Path

import numpy as np

from inference.model_converter import ModelConverter
from inference.inference_manager import InferenceManager


CONFIG = "configs/config.yaml"


def test_conversion_and_inference_smoke():
    # This is a simple “does not crash” test.
    # In CI you might want a tiny HF model instead of DistilBERT.
    converter = ModelConverter(CONFIG)
    converter.convert_all_models()

    manager = InferenceManager(CONFIG)

    text_result = manager.run_inference("distilbert-base-uncased", ["hello"])
    assert "logits" in text_result
    assert "labels" in text_result

    img = (np.random.rand(224, 224, 3) * 255).astype("uint8")
    img_result = manager.run_inference("google/vit-base-patch16-224", img)
    assert "logits" in img_result
    assert "labels" in img_result
