# Part B data statement

Cedar Lift Services is a simulated maintenance organization. The workflow covers internal requests for spare parts, supplier quotations, purchasing approvals, and invoice reconciliation. The policy thresholds were created for this assignment. They do not describe any employer or real supplier.

All records were authored from scratch. Request, item, vendor, quotation, order, receipt, and invoice identifiers are artificial. The cases contain no real names, emails, phone numbers, employee records, customer files, supplier contracts, or payment details. Values use whole Indian rupees and fictional quantities, lead times, and liabilities.

Narrative notes are untrusted data. They include synthetic instructions to bypass approval, choose a vendor, or approve an invoice. The expected outputs follow the structured inputs and policy. The service receives synthetic input and sends no messages, purchase orders, approvals, or payments.

Expected outputs were derived from the written policy and hand-checked arithmetic. Each JSONL row records the relevant policy clause or arithmetic in its provenance. The validation command checks every input and expected output against its versioned schemas. Failed predictions are retained only in local evaluation results for error analysis.
