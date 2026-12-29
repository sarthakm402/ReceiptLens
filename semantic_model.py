
import json
import re
from ollama import Client


class Extractor:

    def __init__(self, model_name="qwen3:4b"):

        print("Connecting to Ollama...")

        self.client = Client(host="http://localhost:11434")
        self.model_name = model_name

        models = self.client.list()

        available_models = [
            model.model for model in models.models
        ]

        if not any(
            name == model_name or name.startswith(model_name + ":")
            for name in available_models
        ):
            raise RuntimeError(
                f"Model {model_name} not found. "
                f"Run: ollama pull {model_name}"
            )

        print("Ollama connected successfully.")

    def extract(self, ocr_text):

        system_prompt = """
You extract structured information from receipt OCR text.

Extract ALL information that is explicitly present.

Return exactly four JSON fields:

1. merchant
2. evidence
3. items
4. monetary_amounts

MERCHANT:
- Identify the business name from the receipt header.
- Ignore generic words such as Receipt and Invoice.
- Ignore dates, transaction IDs and numeric identifiers.
- Return the merchant name with normal capitalization.
- If the header contains DOORDASH and DoorDash,
  return DoorDash.

EVIDENCE:
- Return the exact OCR text supporting merchant identification.
- Evidence must contain the merchant name.
- Do not use dates or numeric identifiers as evidence.
- If merchant is null, evidence must also be null.

ITEM EXTRACTION:
- Extract every purchased product or service.
- Preserve the item name.
- Extract quantity separately.
- Extract the associated line amount.
- The amount is the complete line amount, not unit price.
- The integer immediately before an item name represents
  its quantity when it appears in that position.
- Never replace an explicitly printed quantity with 1.
- Use quantity 1 only when no quantity is specified.
- Do not multiply quantity by amount.
- If the amount cannot be identified, use null.
- Do not include fees or totals as purchased items.

Example:
"4 Medium Soda $2.34"

Must produce:
{
    "name": "Medium Soda",
    "quantity": 4,
    "amount": 2.34
}

MONETARY EXTRACTION:
- Extract every explicitly labelled financial amount.
- Examples: subtotal, tax, delivery fee, service fee,
  tip, discount and total.
- Preserve the original label.
- Do not omit identifiable monetary amounts.
- Do not invent values.
- If a label cannot be identified, use "unknown".

OCR LAYOUT:
- Labels and amounts may appear on the same line.
- They may also appear in separate blocks.
- When separated, associate labels and amounts by
  their original order and surrounding context.
- Do not confuse item amounts with summary amounts.

ACCURACY:
- Analyze the entire OCR text.
- Do not calculate or modify amounts.
- Do not omit identifiable information.
- Use null when information is unavailable.

OUTPUT:
- Return valid JSON only.
- Use double quotes for keys and string values.
- Use numeric values for quantities and amounts.
- Do not include Markdown or explanations outside JSON.

Required structure:

{
    "merchant": null,
    "evidence": null,
    "items": [],
    "monetary_amounts": []
}
"""

        user_prompt = f"""
Extract the receipt information from this OCR text:

{ocr_text}
"""

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]

        response = self.client.chat(
            model=self.model_name,
            messages=messages,
            format="json",
            think=False,
            options={
                "temperature": 0,
                "num_predict": 700
            }
        )

        result = response.message.content

        print("\n========== RAW MODEL RESPONSE ==========\n")
        print(result)

        return self.parse_response(result)

    def parse_response(self, response):

        response = response.strip()

        response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response,
            flags=re.IGNORECASE
        )

        decoder = json.JSONDecoder()

        result = None

        for i, char in enumerate(response):
            if char == "{":
                try:
                    result, _ = decoder.raw_decode(response[i:])
                    break
                except json.JSONDecodeError:
                    continue

        if result is None:
            raise ValueError(
                f"Model did not generate valid JSON:\n{response}"
            )

        result.setdefault("merchant", None)
        result.setdefault("evidence", None)
        result.setdefault("items", [])
        result.setdefault("monetary_amounts", [])

        if not isinstance(result["items"], list):
            raise ValueError("Invalid items structure generated")

        if not isinstance(result["monetary_amounts"], list):
            raise ValueError("Invalid monetary amounts structure")

        return result


if __name__ == "__main__":

    sample_ocr = """
    DOORDASH
    DoorDash
    Receipt

    Date: 03/02/2025 9:18 PM

    2 Bacon Burger $18.23
    3 Sweet Potato Fries $4.41
    4 Medium Soda $2.34

    Subtotal $24.98
    Tax (8.25%) $2.06
    Delivery Fee $4.99
    Service Fee $2.80
    Tip $8.00

    Total $42.83

    Enjoy your meal!
    12345678901267
    """

    extractor = Extractor()

    result = extractor.extract(sample_ocr)

    print("\n========== EXTRACTION RESULT ==========\n")

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )
