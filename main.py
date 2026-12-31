
from validator import validate_receipt
from semantic_model import Extractor
import json
import gc
import torch
extractor = Extractor()
def release_gpu():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
img_path = r"test_data\e1581d93572064ac05b0a4c5cb9bf78e.jpg"
receipt = extractor.extract(img_path)
print("\n========== RECEIPT DATA ==========\n")
print(json.dumps(receipt, indent=4))
del extractor
release_gpu()
validation = validate_receipt(receipt)
print("\n========== VALIDATION ==========\n")
print(json.dumps(validation, indent=4))
