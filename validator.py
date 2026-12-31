
def validate_receipt(receipt):

    errors = []
    warnings = []
    total_matches = None

    items = receipt.get("items", [])
    monetary_amounts = receipt.get("monetary_amounts", [])

    def normalize(label):
        return label.strip().lower()

    def find_amount(keywords):
        for keyword in keywords:
            for entry in monetary_amounts:
                label = normalize(entry.get("label", ""))

                if label == keyword and entry.get("amount") is not None:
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

    subtotal = find_amount([
        "subtotal",
        "sub total"
    ])

    if subtotal is None:
        warnings.append("Subtotal could not be extracted")

    elif all(item.get("amount") is not None for item in items):
        if round(calculated_subtotal, 2) != round(subtotal, 2):
            errors.append("Subtotal does not match item amounts")

    total = find_amount([
        "total",
        "grand total",
        "total purchase",
        "amount paid",
        "balance to pay"
    ])

    if total is None:
        errors.append("Total could not be extracted")

    elif subtotal is not None and all(
        item.get("amount") is not None for item in items
    ):

        adjustments = []
        recognized_adjustments = {
            "tax",
            "delivery fee",
            "service fee",
            "tip",
            "shipping fee",
            "surcharge",
            "discount"
        }

        for entry in monetary_amounts:

            label = normalize(entry.get("label", ""))
            amount = entry.get("amount")

            if amount is None:
                continue

            if label in ["subtotal", "sub total", "total",
                         "grand total", "total purchase",
                         "amount paid", "balance to pay"]:
                continue

            if label.startswith("tax"):
                adjustments.append(amount)

            elif label in recognized_adjustments:
                if label == "discount":
                    adjustments.append(-amount)
                else:
                    adjustments.append(amount)

        calculated_total = round(
            subtotal + sum(adjustments), 2
        )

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
