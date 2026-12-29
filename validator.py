
def validate_receipt(receipt):

    errors = []
    warnings = []
    total_matches = None

    items = receipt.get("items", [])
    monetary_amounts = receipt.get("monetary_amounts", [])

    def normalize(label):
        return label.strip().lower()

    def find_amount(keywords):
     for entry in monetary_amounts:
        label = normalize(entry["label"])

        if label in keywords:
            return entry["amount"]

     return None

    if not items:
        errors.append("No items extracted")

    if any(item.get("amount") is None for item in items):
        warnings.append("Some item amounts are missing")

    calculated_subtotal = sum(
        item["amount"]
        for item in items
        if item.get("amount") is not None
    )

    subtotal = find_amount(["subtotal", "sub total"])

    if subtotal is None:
        warnings.append("Subtotal could not be extracted")

    elif round(calculated_subtotal, 2) != round(subtotal, 2):
        errors.append("Subtotal does not match item amounts")

    total = find_amount(["total", "grand total", "amount paid"])

    if total is None:
        errors.append("Total could not be extracted")

    elif subtotal is not None and all(
        item.get("amount") is not None for item in items
    ) and items:

        adjustments = [
    entry["amount"]
    for entry in monetary_amounts
    if entry.get("amount") is not None
    and entry["label"].strip().lower() not in ("subtotal", "sub total", "total", "grand total")
]

        calculated_total = round(subtotal + sum(adjustments), 2)

        total_matches = calculated_total == round(total, 2)

        if not total_matches:
            errors.append("Total does not match calculated amount")

    else:
        warnings.append("Total could not be fully verified")

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "total_matches": total_matches
    }
