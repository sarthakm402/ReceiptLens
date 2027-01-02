
import json
import os
import re
from ollama import Client


class Extractor:

    def __init__(
        self,
        model_name,
        host="http://localhost:11434"
    ):
        self.model_name = model_name
        self.client = Client(host=host)

        print(f"Connecting to Ollama: {model_name}")

        models = self.client.list()

        available_models = [
            model.model for model in models.models
        ]

        if not any(
            model_name == model or model_name in model
            for model in available_models
        ):
            raise RuntimeError(
                f"Model {model_name} is not available in Ollama.\n"
                f"Available models: {available_models}"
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

        content = re.sub(
            r"\s*```$",
            "",
            content
        )

        try:
            return json.loads(content)

        except json.JSONDecodeError:
            pass

        start = content.find("{")
        end = content.rfind("}")

        if start == -1 or end == -1 or end <= start:
            raise ValueError(
                f"Model did not return valid JSON.\n"
                f"Response: {content[:1500]}"
            )

        try:
            return json.loads(content[start:end + 1])

        except json.JSONDecodeError as e:
            raise ValueError(
                f"JSON parsing failed: {e}\n"
                f"Response: {content[:1500]}"
            )

 
    def _ask(self, image_path, prompt):

     if not os.path.isfile(image_path):
        raise FileNotFoundError(image_path)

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
        think=False,
        stream=False,

        options={
            "temperature": 0,
            "num_predict": 4096,
            "num_ctx": 8192,
            "repeat_penalty": 1.05
        }
    )

     message = response.message

     content = message.content or ""
     thinking = getattr(message, "thinking", "") or ""

     print("\n========== MODEL RESPONSE ==========")
     print("Model:", self.model_name)
     print("Thinking characters:", len(thinking))
     print("Content length:", len(content))
     print("Content:", repr(content[:1500]))
     print("Done:", response.done)
     print("Done reason:", response.done_reason)
     print("====================================\n")

     if not content.strip():
        raise ValueError(
            "Model exhausted its generation budget.\n"
            f"Thinking characters: {len(thinking)}\n"
            f"Done reason: {response.done_reason}"
        )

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
0. Remember these should be actual products not things like grocery taxable or things of that manner.
1. Read product names and prices from their visual positions
   on the receipt, not from assumed text order.

2. Associate each product with its own printed price.

3. Preserve duplicate products.

4. Do not combine separate product entries.

 
5. Quantity:
   - Use explicitly printed quantity.
   - If absent, use 1.
   - A line such as "12 @ $0.23" is a continuation.
   - Do not treat it as a separate product.

6. Amount:
   - Return the extended amount charged.
   - Do not confuse unit price with extended price.
   - If unreadable, return null.
   - Never guess.

7. Exclude tax, subtotal, total, discounts,
   payment information and store information.

8. Preserve original entry order.

9. Return JSON only.

11. IMPORTANT: Some products have continuation lines.

Example:
BANANA EACH                  $3.49
12 @ $0.23                   $2.76

Interpretation:
- Product: BANANA EACH
- Quantity: 12 as it is explicitly printed on the continuation line.
- Unit price: $0.23
- Extended amount: $2.76


12. The amount field MUST always contain the final
    extended line amount, not the unit price.

13. Return all monetary amounts as JSON numbers.
    Never include currency symbols or quotes.

If no products are identifiable:

{"items": []}
"""

        result = self._ask(image_path, prompt)

        items = result.get("items", [])

        if not isinstance(items, list):
            raise ValueError("Invalid items structure.")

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
You are an expert receipt financial extraction system.

Examine the ENTIRE receipt image.

Return:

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

MERCHANT IDENTIFICATION:

The merchant means the actual business or store name.

Never use:
- Street addresses
- City or state names
- ZIP codes
- Store numbers
- Phone numbers
- Payment providers
-Customer names

If the business name is not explicitly visible,
return null.

Do not infer the merchant from its address.

EVIDENCE:

- Briefly explain visible evidence for merchant identification.
- Return null if merchant is null.

MONETARY AMOUNTS:

Extract all clearly identifiable:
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

CRITICAL:

1. Taxable base is NOT tax charged.

2. If a receipt shows:
   Taxable base: $6.97
   Tax: $0.49

   Extract them separately.

3. Do not mistake product prices for totals.

4. Preserve different financial labels even if amounts match.

5. Do not invent values.

6. Use null for unreadable amounts.

7. Return numbers without currency symbols.

8. Return JSON only.

If no financial amounts are identifiable:

{
    "merchant": null,
    "evidence": null,
    "monetary_amounts": []
}
"""

        result = self._ask(image_path, prompt)

        amounts = result.get("monetary_amounts", [])

        if not isinstance(amounts, list):
            raise ValueError("Invalid monetary amounts structure.")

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
