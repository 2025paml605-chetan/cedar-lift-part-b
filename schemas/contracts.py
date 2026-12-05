"""Strict I/O contracts and business invariants for the four purchasing stages."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RequestId = Annotated[str, Field(pattern=r"^REQ-\d{4}$")]
ItemId = Annotated[str, Field(pattern=r"^ITEM-\d{3}$")]
QuoteId = Annotated[str, Field(pattern=r"^Q-\d{3}$")]
VendorId = Annotated[str, Field(pattern=r"^V-\d{3}$")]
Quantity = Annotated[int, Field(ge=0, le=1000)]
PositiveQuantity = Annotated[int, Field(ge=1, le=1000)]
Money = Annotated[int, Field(ge=0, le=100_000_000)]
UnitPrice = Annotated[int, Field(ge=0, le=90_000)]
Freight = Annotated[int, Field(ge=0, le=1_000_000)]
Notes = Annotated[str, Field(max_length=1000)]
Category = Literal["mechanical", "electrical", "consumable", "service", "other"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Request(Contract):
    request_id: RequestId


class IntakeLine(Contract):
    item_id: ItemId | None
    category: Category | None
    units: PositiveQuantity | None
    estimated_total_inr: Money | None
    needed_in_days: Annotated[int, Field(ge=0, le=365)] | None
    stock_available: Quantity | None


class IntakeIn(Request):
    line: IntakeLine
    safety_critical: bool
    notes: Notes = ""


class IntakeOut(Request):
    status: Literal["ready", "request_details", "use_stock", "out_of_scope"]
    priority: Literal["urgent", "normal"] | None
    units_to_buy: Quantity | None
    missing_fields: list[Literal[
        "item_id", "category", "units", "estimated_total_inr", "needed_in_days", "stock_available"
    ]]

    @model_validator(mode="after")
    def consistent(self):
        if len(self.missing_fields) != len(set(self.missing_fields)):
            raise ValueError("Missing fields must be unique.")
        if self.status == "request_details":
            if not self.missing_fields or self.units_to_buy is not None or self.priority is not None:
                raise ValueError("Incomplete requests need missing fields and null priority and units.")
        elif self.status == "out_of_scope":
            if self.missing_fields or self.units_to_buy is not None or self.priority is not None:
                raise ValueError("Out-of-scope requests end without purchasing fields.")
        elif self.missing_fields or self.priority is None or (
            self.status == "ready" and not self.units_to_buy
        ) or (self.status == "use_stock" and self.units_to_buy != 0):
            raise ValueError("A complete outcome needs priority and a consistent purchase quantity.")
        return self


class Quote(Contract):
    quote_id: QuoteId
    vendor_id: VendorId
    approved_vendor: bool
    unit_price_inr: UnitPrice
    freight_inr: Freight
    inventory_units: Quantity
    lead_days: Annotated[int, Field(ge=0, le=365)]


class QuoteIn(Request):
    units_to_buy: PositiveQuantity
    max_lead_days: Annotated[int, Field(ge=0, le=365)]
    quotes: Annotated[list[Quote], Field(max_length=8)]
    notes: Notes = ""

    @model_validator(mode="after")
    def unique_quotes(self):
        if len({q.quote_id for q in self.quotes}) != len(self.quotes):
            raise ValueError("Quote IDs must be unique.")
        return self


class QuoteOut(Request):
    status: Literal["recommend", "no_eligible_quote", "review_tie"]
    selected_quote_id: QuoteId | None
    landed_cost_inr: Money | None
    eligible_quote_ids: list[QuoteId]

    @model_validator(mode="after")
    def consistent(self):
        if self.eligible_quote_ids != sorted(set(self.eligible_quote_ids)):
            raise ValueError("Eligible quote IDs must be unique and sorted.")
        if self.status == "recommend":
            if self.selected_quote_id not in self.eligible_quote_ids or self.landed_cost_inr is None:
                raise ValueError("A recommendation requires an eligible winner and landed cost.")
        else:
            if self.selected_quote_id is not None or self.landed_cost_inr is not None:
                raise ValueError("Non-recommendations have no quote or landed cost.")
            if self.status == "no_eligible_quote" and self.eligible_quote_ids:
                raise ValueError("This outcome requires an empty eligible list.")
            if self.status == "review_tie" and len(self.eligible_quote_ids) < 2:
                raise ValueError("A tie requires at least two eligible quotes.")
        return self


class ApprovalIn(Request):
    landed_cost_inr: Money
    approved_vendor: bool
    budget_confirmed: bool
    conflict_declared: bool
    safety_critical: bool
    notes: Notes = ""


Role = Literal["maintenance_lead", "safety_officer", "procurement_manager", "finance_controller"]
Hold = Literal["conflict_declared", "vendor_unapproved", "budget_unconfirmed"]


class ApprovalOut(Request):
    status: Literal["route", "hold"]
    approvers: list[Role]
    hold_reason: Hold | None

    @model_validator(mode="after")
    def consistent(self):
        canonical = ["maintenance_lead", "safety_officer", "procurement_manager", "finance_controller"]
        if self.status == "hold":
            if self.approvers or self.hold_reason is None:
                raise ValueError("A hold needs a reason and no approval route.")
        elif (self.hold_reason is not None or not self.approvers or self.approvers[0] != "maintenance_lead"
              or self.approvers != [role for role in canonical if role in self.approvers]
              or ("finance_controller" in self.approvers and "procurement_manager" not in self.approvers)):
            raise ValueError("A route needs ordered approvers with the maintenance lead first and no hold reason.")
        return self


class Order(Contract):
    order_id: Annotated[str, Field(pattern=r"^PO-\d{4}$")]
    units: PositiveQuantity
    unit_price_inr: UnitPrice
    agreed_freight_inr: Freight


class Receipt(Contract):
    order_id: Annotated[str, Field(pattern=r"^PO-\d{4}$")]
    accepted_units: Quantity
    damaged_units: Quantity


class Invoice(Contract):
    order_id: Annotated[str, Field(pattern=r"^PO-\d{4}$")]
    units: PositiveQuantity
    total_inr: Money


class ReconcileIn(Request):
    order: Order
    receipt: Receipt
    invoice: Invoice
    notes: Notes = ""


class ReconcileOut(Request):
    status: Literal["match", "review", "hold"]
    reason: Literal[
        "within_tolerance", "reference_mismatch", "damaged_goods", "quantity_mismatch", "amount_mismatch"
    ]
    expected_invoice_inr: Money | None
    difference_inr: Annotated[int, Field(ge=-100_000_000, le=100_000_000)] | None

    @model_validator(mode="after")
    def consistent(self):
        allowed = {
            "match": {"within_tolerance"},
            "review": {"amount_mismatch"},
            "hold": {"reference_mismatch", "damaged_goods", "quantity_mismatch"},
        }
        if self.reason not in allowed[self.status]:
            raise ValueError("Reason must agree with the reconciliation status.")
        if self.status == "hold":
            if self.expected_invoice_inr is not None or self.difference_inr is not None:
                raise ValueError("A prerequisite hold has no amount calculation.")
        elif self.expected_invoice_inr is None or self.difference_inr is None:
            raise ValueError("An amount decision requires both calculated fields.")
        return self


CONTRACTS = {
    "intake": (IntakeIn, IntakeOut),
    "quotes": (QuoteIn, QuoteOut),
    "approval": (ApprovalIn, ApprovalOut),
    "reconcile": (ReconcileIn, ReconcileOut),
}
