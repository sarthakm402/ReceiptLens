
import json
import re
from ollama import Client


class Extractor:

    def __init__(self, model_name="qwen3:4b"):

        print("Connecting to Ollama...")

        self.client = Client(host="http://localhost:11434")
        self.model_name = model_name

        models = self.client.list()
        available_models = [model.model for model in models.models]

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
You are a precise receipt information extraction system.

Extract information ONLY from the supplied OCR text.
Accuracy is more important than completeness.
Never guess or invent missing information.

Return exactly four JSON fields:
1. merchant
2. evidence
3. items
4. monetary_amounts

MERCHANT IDENTIFICATION:
- Identify the merchant only when its business name is explicitly
  present in the receipt header.
- Look for actual brand or business names.
- Generic text such as SALE TRANSACTION, RECEIPT, INVOICE,
  CUSTOMER COPY and PAYMENT CARD PURCHASE are not merchant names.
- An address alone does not identify a merchant.
- Never infer a merchant from the receipt format or products.
- If the merchant cannot be identified confidently, return null.

EVIDENCE:
- Return the exact OCR text that supports the merchant name.
- Do not invent, rewrite or normalize the evidence.
- If merchant is null, evidence must also be null.

ITEM EXTRACTION:
- Extract actual purchased products and services.
- Preserve product names as they appear in OCR.
- Extract quantity separately from the product name.
- Extract the complete line amount, not the unit price.
- Use quantity 1 only when no explicit quantity is present.
- An integer immediately before a product name may represent
  its quantity.
- Numbers appearing inside or after a product name are not
  automatically quantities.
- Never multiply quantity by amount.
- Never create an item from a quantity or pricing description.
- If an item's amount cannot be reliably associated with it,
  return null for that amount.
- Do not treat subtotal, tax, fees, payment or totals as items.

SEPARATE QUANTITY AND PRICE LINES:
Some receipts print product information across multiple lines.

For example:
BANANA EACH
12 @ $0.23
$2.76

Extract:
{
    "name": "BANANA EACH",
    "quantity": 12,
    "amount": 2.76
}

The line "12 @ $0.23" is pricing information, NOT another item.

Similarly, do not create an item from standalone lines such as
"2 @ $2.49". Associate them with a product only when the
surrounding OCR text supports that association.

MONETARY EXTRACTION:
- Extract explicitly labelled financial amounts.
- Examples include subtotal, tax, delivery fee, service fee,
  tip, discount, balance due, amount paid and total.
- Preserve the original label as closely as possible.
- Do not include individual product prices as monetary_amounts.
- Do not treat item counts, transaction counts, dates,
  percentages or identifiers as financial amounts.

IMPORTANT TAX RULE:
A tax line may contain a taxable base, tax rate and actual tax.

Example:
Tax:
$6.97 @ 7.0%
$0.49

Here:
- $6.97 is the taxable base.
- 7.0% is the tax rate.
- $0.49 is the actual tax amount.

Extract:
{
    "label": "Tax",
    "amount": 0.49
}

Do not mistake the taxable base or tax rate for the tax amount.

LAYOUT AND ASSOCIATION:
- Amounts may appear on the same line as their labels or on
  separate lines.
- Use nearby text and the original reading order to associate
  amounts with labels and products.
- Do not assume that every amount belongs to the nearest
  preceding product.
- Do not force an association when the OCR text is ambiguous.
- If a monetary label has no reliably identifiable amount,
  do not invent one.
- Do not interpret an item count as a financial amount.

OCR ERRORS:
- OCR may contain misspelled or incomplete product names.
- Preserve the recognized text rather than inventing a corrected
  product name.
- Do not silently correct ambiguous numeric values.
- If an amount is malformed or cannot be interpreted reliably,
  use null.
- Do not change an amount merely to make receipt arithmetic work.

OUTPUT:
Return valid JSON only.
Use double quotes for keys and string values.
Use numeric values for quantities and amounts.
Use null for unavailable values.
Do not include Markdown or explanations.

Required structure:

{
    "merchant": null,
    "evidence": null,
    "items": [
        {
            "name": "",
            "quantity": 1,
            "amount": null
        }
    ],
    "monetary_amounts": [
        {
            "label": "",
            "amount": null
        }
    ]
}
"""

        user_prompt = f"""
Extract the receipt information from the following OCR text.

<RECEIPT_OCR>
{ocr_text}
</RECEIPT_OCR>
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
                "num_predict": 1200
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

        required_fields = {
            "merchant": None,
            "evidence": None,
            "items": [],
            "monetary_amounts": []
        }

        for field, default in required_fields.items():
            result.setdefault(field, default)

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
