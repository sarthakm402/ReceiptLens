
from PIL import Image
import os

IMAGE_PATH = r"test_data\e1581d93572064ac05b0a4c5cb9bf78e.jpg"

OUTPUT_DIR = "temp_crops"
os.makedirs(OUTPUT_DIR, exist_ok=True)

image = Image.open(IMAGE_PATH).convert("RGB")

width, height = image.size

# Keep the full width so product names and prices
# remain horizontally aligned.

crops = {
    "items_top.jpg": (0.08, 0.47),
    "items_bottom.jpg": (0.41, 1.0)
}
for filename, (start, end) in crops.items():

    y1 = int(height * start)
    y2 = int(height * end)

    crop = image.crop((0, y1, width, y2))

    output_path = os.path.join(OUTPUT_DIR, filename)
    crop.save(output_path, quality=95)

    print(f"Saved: {output_path}")
    print(f"Dimensions: {crop.size}")

print("\nCropping complete.")
