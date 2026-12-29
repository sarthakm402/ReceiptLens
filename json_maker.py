
import re
from datetime import datetime


def extract_receipt_data(ocr_text):

    lines = [
        line.strip()
        for line in ocr_text.splitlines()
        if line.strip()
    ]

    result = {
        "merchant": None,
        "date": None,
        "items": [],
        "subtotal": None,
        "tax": None,
        "delivery_fee": None,
        "service_fee": None,
        "tip": None,
        "printed_total": None
    }

    # 1. Extract merchant
    for line in lines:
        if "doordash" in line.lower():
            result["merchant"] = "DoorDash"
            break

    # 2. Extract date
    date_match = re.search(
        r"Date:\s*(\d{2}/\d{2}/\d{4}\s+\d{1,2}:\d{2}\s*[AP]M)",
        ocr_text,
        re.IGNORECASE
    )

    if date_match:
        result["date"] = datetime.strptime(
            date_match.group(1),
            "%m/%d/%Y %I:%M %p"
        ).isoformat()

    # 3. Extract items
    item_pattern = re.compile(r"^(\d+)\s+(.+?)\s+\$?\d+\.\d{2}$")

    for line in lines:
        match = item_pattern.match(line)

        if match:
            result["items"].append({
                "quantity": int(match.group(1)),
                "name": match.group(2).strip(),
                "amount": None
            })

    amounts=re.findall(r"\$\s*([\d,]+\.\d{2})", ocr_text)
    item_list=len(result["items"]) 
    if len(amounts) >= item_list+5:
        for amount, item in zip(amounts[:item_list], result["items"]):
            item["amount"] = float(amount.replace(",", ""))
    amount_labels = ["subtotal", "tax", "delivery_fee", "service_fee", "tip", "printed_total"]
    for label, amount in zip(amount_labels, amounts[item_list:]):
        result[label] = float(amount.replace(",", ""))
    
    return result