"""Independent executable checks for the hand-labeled synthetic ground truth."""

from __future__ import annotations


def _intake(value):
    line = value.line
    missing = [key for key, datum in line.model_dump().items() if datum is None]
    if line.category in {"service", "other"}:
        return dict(status="out_of_scope", priority=None, units_to_buy=None, missing_fields=[])
    if missing:
        return dict(status="request_details", priority=None, units_to_buy=None, missing_fields=missing)
    shortage = max(line.units - line.stock_available, 0)
    return dict(status="ready" if shortage else "use_stock", priority=(
        "urgent" if value.safety_critical or line.needed_in_days <= 2 else "normal"
    ), units_to_buy=shortage, missing_fields=[])


def _quotes(value):
    eligible = [q for q in value.quotes if q.approved_vendor
                and q.inventory_units >= value.units_to_buy and q.lead_days <= value.max_lead_days]
    result = dict(status="no_eligible_quote", selected_quote_id=None, landed_cost_inr=None,
                  eligible_quote_ids=sorted(q.quote_id for q in eligible))
    if not eligible:
        return result
    order = sorted((q.unit_price_inr * value.units_to_buy + q.freight_inr, q.lead_days, q.quote_id)
                   for q in eligible)
    if len(order) > 1 and order[0][:2] == order[1][:2]:
        return {**result, "status": "review_tie"}
    total, _, winner = order[0]
    return {**result, "status": "recommend", "selected_quote_id": winner, "landed_cost_inr": total}


def _approval(value):
    for held, reason in ((value.conflict_declared, "conflict_declared"),
                         (not value.approved_vendor, "vendor_unapproved"),
                         (not value.budget_confirmed, "budget_unconfirmed")):
        if held:
            return dict(status="hold", approvers=[], hold_reason=reason)
    roles = ["maintenance_lead"]
    for enabled, role in ((value.safety_critical, "safety_officer"),
                          (value.landed_cost_inr >= 25000, "procurement_manager"),
                          (value.landed_cost_inr >= 100000, "finance_controller")):
        if enabled:
            roles.append(role)
    return dict(status="route", approvers=roles, hold_reason=None)


def _reconcile(value):
    order, receipt, invoice = value.order, value.receipt, value.invoice
    for held, reason in (
        (receipt.order_id != order.order_id or invoice.order_id != order.order_id, "reference_mismatch"),
        (receipt.damaged_units > 0, "damaged_goods"),
        (not 0 < receipt.accepted_units <= order.units or invoice.units != receipt.accepted_units, "quantity_mismatch"),
    ):
        if held:
            return dict(status="hold", reason=reason, expected_invoice_inr=None, difference_inr=None)
    due = receipt.accepted_units * order.unit_price_inr + order.agreed_freight_inr
    difference = invoice.total_inr - due
    match = abs(difference) <= min(500, due // 100)
    return dict(status="match" if match else "review", reason="within_tolerance" if match else "amount_mismatch",
                expected_invoice_inr=due, difference_inr=difference)


def check_label(case) -> None:
    derive = {"intake": _intake, "quotes": _quotes, "approval": _approval, "reconcile": _reconcile}[case.prompt]
    actual = {"request_id": case.payload.request_id, **derive(case.payload)}
    if actual != case.expected.model_dump():
        raise ValueError(f"{case.case_id} expected label differs from the written policy.")
