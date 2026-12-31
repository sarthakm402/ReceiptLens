from rapidocr import RapidOCR
from PIL import Image

engine = RapidOCR()

image = Image.open(r"test_data\e1581d93572064ac05b0a4c5cb9bf78e.jpg").convert("RGB")
result = engine(image)

print("Result type:", type(result))
print("Available attributes:", dir(result))

print("\nTEXT:")
print(getattr(result, "txts", None))

print("\nBOXES:")
print(getattr(result, "boxes", None))

print("\nSCORES:")
print(getattr(result, "scores", None))