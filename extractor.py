import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText


class OCRExtractor:
    def __init__(self, model_name="PaddlePaddle/PaddleOCR-VL-1.6"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.processor = AutoProcessor.from_pretrained(model_name)

        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device).eval()

    def extract(self, image_path):
        image = Image.open(image_path).convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {
                        "type": "text",
                        "text": "OCR: Extract all visible text from this receipt. Preserve reading order, include every monetary amount, and pay special attention to the final total. and give it in josn format"
                    }
                ]
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False
            )

        result = self.processor.decode(
            outputs[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True
        )

        return result