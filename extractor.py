# import torch
# from PIL import Image
# from transformers import AutoProcessor, AutoModelForImageTextToText
# import time

# class OCRExtractor:
#     def __init__(self, model_name="PaddlePaddle/PaddleOCR-VL-1.6"):
#         self.device = "cuda" if torch.cuda.is_available() else "cpu"

#         self.processor = AutoProcessor.from_pretrained(model_name)
#         print("Image processor configuration:")
#         print(self.processor.image_processor)
#         self.model = AutoModelForImageTextToText.from_pretrained(
#             model_name,
#             dtype=torch.float16 if self.device == "cuda" else torch.float32
#         ).to(self.device).eval()

    
#     def extract(self, image_path):


#      image = Image.open(image_path).convert("RGB")
#      print("Original image:", image.size)

#      image.thumbnail((1000, 1300), Image.Resampling.LANCZOS)
#      print("Resized image:", image.size)
     
#      messages = [
#         {
#             "role": "user",
#             "content": [
#                 {"type": "image", "image": image},
#                 {
#                     "type": "text",
#                     "text": "OCR: Extract all visible text from this receipt. Preserve reading order, include every monetary amount, and pay special attention to the final total. Return the result in JSON format."
#                 }
#             ]
#         }
#     ]

#      start = time.perf_counter()

#      inputs = self.processor.apply_chat_template(
#         messages,
#         add_generation_prompt=True,
#         tokenize=True,
#         return_dict=True,
#         return_tensors="pt"
#     ).to(self.device)

#      print(f"Preprocessing: {time.perf_counter() - start:.2f}s", flush=True)

#      print("Input shape:", inputs["input_ids"].shape)
#      print("Device:", self.device)

#      if self.device == "cuda":
#         print("GPU memory allocated:",
#               round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")
#         torch.cuda.synchronize()

#      start = time.perf_counter()
#      print("Model device:", next(self.model.parameters()).device)
#      print("Model dtype:", next(self.model.parameters()).dtype)
#      print("Attention implementation:",
#       getattr(self.model.config, "_attn_implementation", "unknown"))

#      for key, value in inputs.items():
#       if isinstance(value, torch.Tensor):
#         print(key, value.shape, value.dtype)

#      for key, value in inputs.items():
#       if isinstance(value, torch.Tensor):
#         print(key, value.shape, value.dtype, value.device)
#      with torch.inference_mode():
#         outputs = self.model.generate(
#             **inputs,
#             max_new_tokens=256,
#             do_sample=False
#         )

#      if self.device == "cuda":
#         torch.cuda.synchronize()

#      print(f"Generation: {time.perf_counter() - start:.2f}s", flush=True)

#      result = self.processor.decode(
#         outputs[0][inputs["input_ids"].shape[-1]:],
#         skip_special_tokens=True
#     )

#      return result


from rapidocr import RapidOCR
from PIL import Image
import time


class OCRExtractor:
    def __init__(self):
        print("Loading RapidOCR (CPU)...")
        self.engine = RapidOCR()
        print("RapidOCR initialized.")

    def extract(self, image_path):
        start = time.time()

        image = Image.open(image_path).convert("RGB")
        result = self.engine(image)

        if result is None or not result.txts:
            return ""

        text = "\n".join(result.txts)

        print(f"OCR time: {result.elapse:.2f}s")
        print(f"Total time: {time.time() - start:.2f}s")

        return text

