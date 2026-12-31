
import json
import os
import time
from ollama import Client


class Extractor:

    def __init__(self, model_name="qwen2.5vl:3b"):

        print("Connecting to Ollama...")

        self.client = Client(host="http://localhost:11434")
        self.model_name = model_name

        models = self.client.list()
        available = [model.model for model in models.models]

        if not any(
            name == model_name or name.startswith(model_name + ":")
            for name in available
        ):
            raise RuntimeError(
                f"Model {model_name} not found. Run: ollama pull {model_name}"
            )

        print(f"Connected to {model_name}.")

    def extract(self, image_path):

        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        prompt = """
You are a document information extraction system.

Analyze the supplied receipt or invoice image directly.

Return exactly this JSON structure:

{
    "merchant": null,
    "evidence": null,
    "items": [
        {
            "name": "Product or service name",
            "quantity": 1,
            "amount": 0.00
        }
    ],
    "monetary_amounts": [
        {
            "label": "Subtotal",
            "amount": 0.00
        }
    ]
}


MERCHANT:
- Merchant means the actual business or store name.
- An address, phone number, store number, or transaction
  description is NOT a merchant name.
- Do not combine address and contact details into merchant.
- Evidence must contain the actual visible business name.
- If the business name cannot be identified, return null.

ITEMS:
- Treat every visually distinct purchased product line
  as a separate item.
- Do not merge identical product names appearing on
  separate receipt lines.
- Quantity is the quantity explicitly associated with
  that particular product line.
- Do not infer quantity from repeated product names.
- Amount is the line total, not the unit price.
- Associate each price with the product using its
  horizontal and vertical alignment.
- Never assign a nearby price merely because it is
  the next number in the document.
- If the price association is uncertain, return null.
- Never guess or correct a price using other receipt data.


MONETARY AMOUNTS:

- Extract amounts according to their printed labels.
- Subtotal means the amount before tax and additional charges.
- Total means the final transaction amount.
- Balance to pay means the remaining amount due.
- Amount paid means the payment amount.
- Never classify an amount as Subtotal merely because
  it is the largest monetary value.
- Never classify Total or Balance to pay as Subtotal.
- If the receipt does not explicitly show a subtotal,
  omit the Subtotal entry.
- Do not calculate subtotal from item amounts.
- Do not substitute the total for a missing subtotal.
- Preserve the exact printed monetary label.


ACCURACY:
- Uncertainty must be represented as null or omission.
- Never fabricate information to complete the JSON.
- Do not infer missing values through arithmetic.

Return valid JSON only.
No markdown or explanations.
"""

        start = time.time()

        response = self.client.chat(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_path]
                }
            ],
            format="json",
            options={
                "temperature": 0,
                "num_predict": 1800
            }
        )

        raw_output = response.message.content

        print("\n========== RAW MODEL RESPONSE ==========\n")
        print(raw_output)

        try:
            result = json.loads(raw_output)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON returned by model: {error}")
        return result
