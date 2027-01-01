
import json
import os
import re
from ollama import Client


class Extractor:
    def __init__(
        self,
        model_name="qwen2.5vl:3b",
        host="http://localhost:11434"
    ):
        self.model_name = model_name
        self.client = Client(host=host)

        print(f"Connecting to Ollama: {model_name}")

        models = self.client.list()
        available_models = [
            model.model for model in models.models
        ]

        if not any(model_name in model for model in available_models):
            raise RuntimeError(
                f"Model {model_name} is not available in Ollama."
            )

        print("Ollama connected successfully.")

    def _parse_json(self, content):
        content = content.strip()

        content = re.sub(
            r"^```(?:json)?\s*",
            "",
            content,
            flags=re.IGNORECASE
        )

        content = re.sub(r"\s*```$", "", content)

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        start = content.find("{")
        end = content.rfind("}")

        if start == -1 or end == -1 or end <= start:
            raise ValueError(
                "Model did not return a valid JSON object."
            )

        return json.loads(content[start:end + 1])

    def _ask(self, image_path, prompt):
        response = self.client.chat(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_path]
                }
            ],
            options={
                "temperature": 0,
                "num_predict": 1600,
                "repeat_penalty": 1.05,
                "num_ctx": 8192
            }
        )

        content = response.message.content

        if not content:
            raise ValueError("Model returned an empty response.")

        return self._parse_json(content)

    def _extract_items(self, image_path):
        prompt = """
You are an expert receipt data extraction system.

Examine the ENTIRE receipt image carefully.

Extract ONLY purchased product lines.

Return this exact JSON structure:

{
    "items": [
        {
            "name": "Product name",
            "quantity": 1,
            "amount": 3.29
        }
    ]
}

IMPORTANT RULES:

1. Read product names and prices from their visual positions
   on the receipt, not from assumed text order.

2. Associate each product with its own printed price.
   Prices may be aligned on the far right of the receipt.

3. Preserve duplicate products. If the same product appears
   twice as separate receipt entries, keep both entries.

4. Do not combine separate product entries.

5. Quantity:
   - Use the explicitly printed quantity when available.
   - If no quantity is printed, use 1.
   - A line such as "12 @ $0.23" is a quantity/price
     continuation, not a separate product.
   - Associate such a continuation with its product only
     when the visual relationship is clear.

6. Amount:
   - Return the extended amount charged for that product line.
   - Do not confuse unit price with the extended amount.
   - If the price is unreadable or ambiguous, return null.
   - Never guess a price.

7. Exclude:
   - Tax
   - Subtotal
   - Total
   - Discounts that are not product lines
   - Payment information
   - Card details
   - Store information
   - Transaction metadata

8. Do not invent missing products or quantities.

9. Preserve the original order of product entries.

10. Return JSON only. No markdown or explanation.

If there are no identifiable product lines, return:
{"items": []}
"""
        result = self._ask(image_path, prompt)

        items = result.get("items", [])

        if not isinstance(items, list):
            raise ValueError("Invalid items structure from model.")

        cleaned_items = []

        for item in items:
            if not isinstance(item, dict):
                continue

            name = item.get("name")

            if not name or not str(name).strip():
                continue

            cleaned_items.append({
                "name": str(name).strip(),
                "quantity": item.get("quantity", 1),
                "amount": item.get("amount")
            })

        return cleaned_items

    def _extract_details(self, image_path):
        prompt = """
You are an expert receipt financial information extraction system.

Examine the ENTIRE receipt image.

Extract merchant information and financial amounts.

Return this exact JSON structure:

{
    "merchant": null,
    "evidence": null,
    "monetary_amounts": [
        {
            "label": "subtotal",
            "amount": 25.50
        }
    ]
}

RULES:

MERCHANT:
- Extract the merchant/store name only if visibly printed.
- Do not mistake an address, product name or payment
  provider for the merchant.
- If uncertain, return null.

EVIDENCE:
- Briefly describe the visible evidence supporting
  the merchant identification.
- If merchant is null, return null.

MONETARY AMOUNTS:
Extract all clearly identifiable financial totals, including:
- Subtotal
- Tax
- Taxable base
- Discounts
- Fees
- Tip
- Total
- Grand total
- Balance to pay
- Amount paid

CRITICAL DISTINCTIONS:

1. A taxable base is NOT the tax amount.
   For example:
   "Tax: $6.97 @ 7.0%"
   "$6.97" is the taxable base.
   It is NOT the tax charged.

2. The actual tax charged may appear separately,
   for example "$0.49".

3. Do not mistake product prices for subtotal or total.

4. If balance to pay and total purchase show the same
   amount, preserve both labels.

5. Preserve separate financial entries even when
   their amounts are identical.

6. Do not invent values.

7. Use null when an amount cannot be read reliably.

8. Return numeric amounts without currency symbols.

9. Return JSON only. No markdown or explanation.

If no financial amounts are identifiable, return:
{
    "merchant": null,
    "evidence": null,
    "monetary_amounts": []
}
"""
        result = self._ask(image_path, prompt)

        amounts = result.get("monetary_amounts", [])

        if not isinstance(amounts, list):
            raise ValueError(
                "Invalid monetary_amounts structure from model."
            )

        cleaned_amounts = []

        for entry in amounts:
            if not isinstance(entry, dict):
                continue

            label = entry.get("label")

            if not label:
                continue

            cleaned_amounts.append({
                "label": str(label).strip(),
                "amount": entry.get("amount")
            })

        return {
            "merchant": result.get("merchant"),
            "evidence": result.get("evidence"),
            "monetary_amounts": cleaned_amounts
        }

    def extract(self, image_path):
        if not os.path.isfile(image_path):
            raise FileNotFoundError(
                f"Receipt image not found: {image_path}"
            )

        print("\n========== PASS 1: ITEM EXTRACTION ==========")

        items = self._extract_items(image_path)

        print(f"Extracted {len(items)} product entries.")

        print("\n========== PASS 2: FINANCIAL EXTRACTION ==========")

        details = self._extract_details(image_path)

        receipt = {
            "merchant": details["merchant"],
            "evidence": details["evidence"],
            "items": items,
            "monetary_amounts": details["monetary_amounts"]
        }

        return receipt
