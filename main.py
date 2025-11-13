from inference.model_converter import ModelConverter
from inference.inference_manager import InferenceManager


def main() -> None:
    config_path = "configs/config.yaml"

    # Step 1: export to ONNX (+ optional quantization)
    converter = ModelConverter(config_path)
    converter.convert_all_models()

    # Step 2: run inference
    manager = InferenceManager(config_path)

    # Text example
    text_input = ["Hello world!", "Testing ONNX Runtime inference."]
    text_result = manager.run_inference("distilbert-base-uncased", text_input)
    print("Text logits shape:", text_result["logits"].shape)
    print("Text labels:", text_result["labels"])

    # Image example – for demo, we just reuse a random image via numpy
    import numpy as np

    dummy_image = (np.random.rand(224, 224, 3) * 255).astype("uint8")
    img_result = manager.run_inference("google/vit-base-patch16-224", dummy_image)
    print("Image logits shape:", img_result["logits"].shape)
    print("Image labels:", img_result["labels"])


if __name__ == "__main__":
    main()
