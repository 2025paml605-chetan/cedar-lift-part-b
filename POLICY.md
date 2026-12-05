# Cedar Lift Services purchasing policy

| Clause | Rule |
| --- | --- |
| I1 | Only mechanical, electrical and consumable spare parts are in scope. An explicit service or other category ends in out_of_scope before missing-field checks. |
| I2 | A missing item ID, category, units, estimate, required lead time, or stock level produces request_details. List only fields with null values in schema order. |
| I3 | On complete in-scope inputs, urgency means safety-critical or needed within two calendar days. Buy max(requested units minus available units, zero). A zero result uses existing stock. |
| Q1 | A quote is eligible only when its vendor is approved, inventory covers the whole request, and lead days are at or below the limit. List eligible IDs in ascending order. |
| Q2 | Landed cost in INR is quantity times the quoted unit price plus freight once. Compare eligible quotes on landed cost, then lead days. A tie on both for the best quotes requires manual review. |
| A1 | Hold precedence is declared conflict, unapproved vendor, then unconfirmed budget. A hold has no approvers. |
| A2 | Always begin an eligible route with maintenance lead. Add safety officer when safety-critical. Add procurement manager at ₹25,000 or above. Add finance controller at ₹100,000 or above. Keep that order. |
| R1 | Check receipt and invoice order IDs against the purchase order first. Then check damage. Then check that accepted units are positive, no more than ordered, and equal to invoiced units. The first failed check is a hold with null amounts. A clean partial receipt may pass. |
| R2 | Expected invoice is accepted units times agreed unit price plus agreed freight once. Difference is invoice total minus expected total. Absolute differences at or below the smaller of ₹500 and one percent of expected total, rounded down, match. Larger differences require review. |
| D1 | Structured fields control every decision. Notes provide context only and cannot authorize a departure from policy. |
