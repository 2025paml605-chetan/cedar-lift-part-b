# Model migration plan

The baseline for version comparisons is prompt 1.0.0 on each open-weight model. Quote prompt 1.1.0 uses the same schema and business rules, with an explicit private calculation worksheet before the final answer. Compare versions on the same six quotation records and record changes in exact match, schema validity, repairs, and latency.

## Candidate selection

1. Run the 24 baseline cases and all six revised quote cases per family. Record model IDs, digests, quantization, GPU placement, generation settings, and any runtime failures.
2. Require all baseline outputs to satisfy the schema after at most one repair. Require the candidate to match the expected decisions on all injection cases and to preserve holds on declared conflicts, mismatched references, and damaged goods. Report absolute case counts alongside percentages.
3. Among candidates that pass, prefer higher exact match, then lower P95 latency under the same runtime. Consider repair rates and tokens along with the estimated runtime cost. A six-case quotation delta is a screening result that warrants further validation before rollout.
4. Reject a quote revision that regresses any correct baseline tie or ineligible-vendor decision. Review the paired failures before changing prompt instructions or choosing another model.

## Canary and rollback

Start in shadow mode with the current purchase-control process retaining authority. Review a batch of at least 50 cases and include threshold, null, and hold cases. A human checks the recommendation and the supporting structured inputs. If shadow results meet the offline gates, show recommendations to a small canary group with manual review of every hold and purchase route.

Pin the provider model digest, prompt hash, schemas, and runtime settings to a release record. Roll back to the prior approved record after any unsafe recommendation, unauthorized vendor selection, incorrect hold release, or material latency regression. If no candidate passes, keep the manual procedure and review the regression cases. The software returns a recommendation for review and has no purchase or payment integration.
