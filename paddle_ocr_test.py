import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
image=Image.open(r"test_data\e1581d93572064ac05b0a4c5cb9bf78e.jpg").convert("RGB")
print("Image size:", image.size)
print("Image pixels:", image.width * image.height)
model_name = "PaddlePaddle/PaddleOCR-VL-1.6"
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForImageTextToText.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    
).to(device).eval()
processor=AutoProcessor.from_pretrained(model_name)
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "OCR:"}
        ]
    }
]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    images_kwargs={
        "size": {
            "shortest_edge": processor.image_processor.size["shortest_edge"],
            "longest_edge": processor.image_processor.size["longest_edge"]
        }
    }
).to(device)

print("Running OCR...")

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False
    )

result = processor.decode(
    outputs[0][inputs["input_ids"].shape[-1]:-1]
)

print("\n========== OCR RESULT ==========\n")
print(result)

print("\nGPU memory:", round(
    torch.cuda.memory_allocated() / 1024**3, 2
), "GB")

