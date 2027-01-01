
from semantic_model import Extractor
from validator import validate_receipt

import json


IMAGE_PATH = (
    r"test_data\e1581d93572064ac05b0a4c5cb9bf78e.jpg"
)


def main():
    extractor = Extractor(
        model_name="qwen2.5vl:3b"
    )

    try:
        receipt = extractor.extract(IMAGE_PATH)

        print("\n========== RECEIPT DATA ==========\n")

        print(
            json.dumps(
                receipt,
                indent=4,
                ensure_ascii=False
            )
        )

        print("\n========== VALIDATION ==========\n")

        validation = validate_receipt(receipt)

        print(
            json.dumps(
                validation,
                indent=4,
                ensure_ascii=False
            )
        )

    finally:
        del extractor


if __name__ == "__main__":
    main()
